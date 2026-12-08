"""Execute explicitly selected contact phases and force-off transition phases."""
from dataclasses import replace
from pathlib import Path
import time
import uuid

from .client import RobotError
from .force_calibration import sha, write
from .force_entry import position
from .program_snapshot import ValidatedEditorBundle
from .runtime_entry import audit_validated_entry


def validate_sequence(program, sequence):
    phases = (program or {}).get('phases', [])
    if not sequence or any(type(i) is not int or not 0 <= i < len(phases)
                           or role not in ('contact', 'transition') for i, role in sequence):
        raise RobotError('请选择有效的接触段与衔接段')
    indices = [i for i, _ in sequence]
    if len(indices)!=len(set(indices)):
        raise RobotError('多段执行中每个轨迹段只能选一次')
    if sequence[0][1]!='contact' or sequence[-1][1]!='contact':
        raise RobotError('多段执行的首段和末段均须为接触段')
    previous = None
    for index, role in sequence:
        points = phases[index]['waypoints_deg']
        if role == 'contact' and len(points) < 2:
            raise RobotError(f'第 {index+1} 段只有一个点，可用于衔接；擦拭段至少需要两个点')
        if role == 'contact' and previous is not None and previous[1] == 'contact':
            last = phases[previous[0]]['waypoints_deg'][-1]
            if points[0] != last:
                raise RobotError(f'第 {previous[0]+1} 段末点与第 {index+1} 段首点不同；请在之间加入已审核的衔接段')
        previous = index, role
    return tuple(sequence)


def execute_sequence(client, root, program_path, profile_path, program_digest, sequence,
                     execute_contact, settings, limits, *, entry_speed, allow_split_entry,
                     cancel, on_sample, on_feedback, on_progress, contact_options):
    """Own the already-locked client across contact, transit and the next contact."""
    bundle = ValidatedEditorBundle.load(program_path, cancel=cancel)
    bundle.verify(digest=program_digest)
    sequence = validate_sequence(bundle.program, sequence)
    phases = bundle.program['phases']
    profile_digest = sha(profile_path)
    previous_config = client.config
    report_dir = Path(root) / 'force_sequence_runs' / (time.strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
    report_dir.mkdir(parents=True, exist_ok=False)
    report_path = report_dir / 'result.json'
    report = dict(completed=False, sequence=list(sequence), stages=[], program_sha256=program_digest,
                  profile_sha256=profile_digest, report_path=str(report_path), active_step=None,
                  endpoint_position_check_enabled=contact_options.get('verify_endpoint_position', True))

    def verify():
        if cancel():raise RobotError('多段力控已取消；后续段未启动')
        bundle.verify()
        if sha(profile_path) != profile_digest:
            raise RobotError('多段执行期间力传感器配置变化；后续段未启动')

    def run_step(role, index, point, operation):
        verify()
        on_progress(f'第 {index+1} 段 · '+('真实力控擦拭' if role == 'contact' else f'无力控定位第 {point+1} 点'))
        report['active_step'] = dict(role=role, phase_index=index, waypoint_index=point)
        write(report_path, report)
        result = operation()
        if result.get('completed') is not True or result.get('stop_errors'):
            raise RobotError('上一动作未确认完成并退出；后续段未启动')
        report['stages'].append(dict(report['active_step'], report_path=result['report_path']))
        write(report_path, report)

    def locate(index, point):
        client.config = replace(previous_config, allow_motion=True)
        try:
            return position(client, root, program_path, profile_path, index, speed_percent=entry_speed,
                cancel=cancel, on_feedback=on_feedback, confirmed=True, allow_split_entry=allow_split_entry,
                waypoint_index=point, validated_bundle=bundle)
        finally:
            client.config = previous_config

    try:
        # Validate the explicit inter-phase geometry before starting the first wipe.
        on_progress('正在离线复核所选段之间的衔接点。')
        anchor = phases[sequence[0][0]]['waypoints_deg'][-1]
        for index, role in sequence[1:]:
            targets = phases[index]['waypoints_deg']
            for point, target in enumerate(targets if role == 'transition' else targets[:1]):
                verify()
                audit_validated_entry(bundle, anchor, cancel=cancel, phase_index=index,
                                      waypoint_index=point, allow_split_entry=allow_split_entry)
                anchor = target
            if role == 'contact':
                anchor = targets[-1]

        for order, (index, role) in enumerate(sequence):
            if role == 'transition':
                for point in range(len(phases[index]['waypoints_deg'])):
                    run_step(role, index, point, lambda: locate(index, point))
                continue
            if order:
                run_step('approach', index, 0, lambda: locate(index, 0))
            run_step('contact', index, 0, lambda: execute_contact(client, root, program_path, profile_path,
                settings, index, limits, cancel=cancel, on_sample=on_sample, confirmed=True, **contact_options))
        report.update(completed=True, active_step=None)
        write(report_path, report)
        return report
    except Exception as error:
        report['error'] = str(error)
        write(report_path, report)
        raise RobotError(f'{error}；多段力控报告：{report_path}') from error
    finally:
        client.config = previous_config
