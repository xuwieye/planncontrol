"""Manual registered-cloud audit of frozen offline IK targets; no IK or device I/O."""
import json
import math
from pathlib import Path
import time

import numpy as np

from calib import ik_constraints as ik
from calib.trajectory_document import flange_payload, load_geometry_document
from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE, REPORT_SCHEMA, model_hashes
from cleanbot_hardware.point_cloud_collision import (
    ASSET, PointCloudCollision, PointCloudCollisionError, cloud_check_disabled,
    file_sha256, record_cloud_check, snapshot_reference,
)
from cleanbot_hardware.restriction_points import RestrictionModel
from trajectory_editor.core import atomic_write


def ready(report):
    rows = report.get('rows', [])
    return (report.get('geometric_checks_passed') is True and bool(rows)
            and len(rows) == report.get('points')
            and all(all(row.get(k) is True for k in ('ik_ok', 'point_checked', 'edge_checked'))
                    for row in rows))


def review(report_path, model_root, output, *, progress=None, cancel=None):
    """Audit knots and their actual order against a fresh bound cloud snapshot.

    Keep the original report and joint solutions immutable. A new companion
    report can be exported only after the independent cloud pass.
    """
    started = time.perf_counter()

    def stop():
        if cancel and cancel():
            raise ValueError('已取消配准点云避碰；未下发运动')

    report_path = Path(report_path).resolve()
    output = Path(output).resolve()
    if output.parent == report_path.parent:
        raise ValueError('点云复核报告需使用新的独立目录')
    stop()
    report_hash = file_sha256(report_path)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if (report.get('schema') != REPORT_SCHEMA or not ready(report)
            or report.get('controller_connected') is not False
            or report.get('physical_motion_sent') is not False):
        raise ValueError('请先在⑥得到整条连续的关节解与路径检查报告')
    if cloud_check_disabled(report):
        raise ValueError('当前结果的配准点云避碰已关闭；如需恢复，请切换模式后重新逆解')
    source = Path(report['source']).resolve()
    if file_sha256(source) != report['source_sha256'] or model_hashes(model_root) != report['model_sha256']:
        raise ValueError('逆解后轨迹或模型文件已变化，请重新逆解')
    payload = flange_payload(load_geometry_document(source))
    rows = report['rows']
    expected = [(i,j) for i,segment in enumerate(payload['segments'])
                for j in range(len(segment['poses']))]
    if [(row['segment'],row['index']) for row in rows] != expected:
        raise ValueError('逆解报告的轨迹点或分段顺序不一致')
    if progress:progress(0,'正在读取⑤配准参考云…')
    cloud, record = snapshot_reference(payload,source,output.parent/ASSET,cancel)
    if record is None:
        raise ValueError('轨迹未绑定⑤配准参考云，请先配准并生成法兰轨迹')
    restrictions = RestrictionModel(Path(model_root),report['restriction_config'],
                                    report['settings']['tool_geometry_mm'])
    scene = PointCloudCollision(restrictions,cloud)
    angles = [ik.vector(row['joint_deg'],7,'报告关节解') for row in rows]
    continuous = report.get('search_mode') == CONTINUOUS_IK_MODE
    previous = None if continuous else ik.vector(report['seed_joint_deg'],7,'报告关节种子')
    failure = None
    curve = None
    last = 0.

    def detail(i,stage,reason,**extra):
        return dict(segment=rows[i]['segment'], index=rows[i]['index'], stage=stage,
                    reason=reason, **extra)

    for i, goal in enumerate(angles):
        stop()
        try:
            scene.check_state(goal)
        except PointCloudCollisionError as error:
            failure = detail(i,'point',str(error),check_detail=error.check_detail)
            break
        if previous is not None:
            stage = 'seed_to_first' if i == 0 else 'adjacent_edge'
            delta = goal-previous
            count = max(1,math.ceil(float(np.max(np.abs(delta)))/.15),scene.sample_count(delta))
            # With ordinary IK the first leg includes the seed itself.
            for j in range(0 if i==0 else 1,count):
                stop()
                try:
                    scene.check_state(previous+delta*(j/count))
                except PointCloudCollisionError as error:
                    failure = detail(i,stage,str(error),sample_fraction=j/count,
                                     check_detail=error.check_detail)
                    break
            if failure is not None:break
        now = time.monotonic()
        if progress and (now-last >= .2 or i==len(angles)-1):
            progress((85 if continuous else 99)*(i+1)//len(angles),
                     f'配准点云避碰：已检查 {i+1}/{len(angles)} 个关节目标及相邻路径')
            last = now
        previous = goal

    if continuous and failure is None and len(rows)>1:
        from calib.continuous_ik import build_reference_curve
        from cleanbot_hardware.continuous_curve_audit import audit
        class CloudBackend:
            point_cloud_sample_count = staticmethod(scene.sample_count)
            check_state = staticmethod(scene.check_state)

        def emit(up):
            if progress:
                progress(85+14*(up['edge']+1)//up['edges'],
                         f'配准点云避碰：参考插值 {up["edge"]+1}/{up["edges"]} 条边')
        curve = audit(build_reference_curve(rows,cancel),CloudBackend(),cancel,emit)
        stop()
        if not curve['passed']:
            if curve.get('check_detail',{}).get('kind') != 'point_cloud_collision':
                raise ValueError('点云参考曲线检查未完成：'+curve['reason'])
            failure = detail(curve['failed_edge']+1,'reference_curve',curve['reason'],
                             sample_fraction=curve['sample']/curve['samples_in_edge'],
                             check_detail=curve['check_detail'])

    stop()
    if (file_sha256(report_path)!=report_hash or file_sha256(source)!=report['source_sha256']
            or model_hashes(model_root)!=report['model_sha256']
            or file_sha256(output.parent/ASSET)!=record['asset_sha256']):
        raise ValueError('点云检查期间轨迹、报告、模型或快照发生变化，请重新检查')
    passed = failure is None
    record_cloud_check(report, record, scene.checked_states)
    if continuous and passed:
        report['continuous_validation']['interpolation']['point_cloud_checked'] = True
    report['point_cloud_review'] = dict(status='passed' if passed else 'failed',
        source_report=str(report_path), source_report_sha256=report_hash,
        curve_checked=bool(continuous and (len(rows)==1 or curve and curve['passed'])),
        failure=failure, elapsed_s=time.perf_counter()-started)
    report['next'] = ('配准点云与当前关节路径复核通过；其他执行检查和现场确认仍需满足。'
                      if passed else '点云避碰未通过；请在⑥调整轨迹或逆解参数后重新检查。')
    atomic_write(output,json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return report
