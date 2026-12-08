"""Find an already-reviewed bundle for exactly the current point IK result."""
import json
from pathlib import Path

from cleanbot_hardware import editor_program
from cleanbot_hardware.client import load_program
from cleanbot_hardware.point_cloud_collision import check_binding, file_sha256, geometry_reference


def _read(path):
    return json.loads(path.read_bytes())


def _targets_match(current, checked):
    fields = ('segment', 'index', 'joint_deg', 'selected_T_base_from_flange',
              'offset_xyz_mm_rpy_deg')
    rows = checked.get('rows', [])
    return len(current) == len(rows) and all(
        all(new[field] == old[field] for field in fields)
        for new, old in zip(current, rows))


def _cloud_key(record):
    return {key: value for key, value in (record or {}).items() if key != 'checked_states'}


def _recent_programs(point_path):
    runs = point_path.parent.parent
    if runs.name != 'ik_runs':
        return
    try:
        siblings = sorted(
            (folder for folder in runs.iterdir() if folder.is_dir()
             and not folder.is_symlink() and folder != point_path.parent),
            key=lambda folder: folder.stat().st_mtime_ns, reverse=True)
    except OSError:
        return
    for folder in siblings[:16]:
        for bundle in folder.glob('execution_*'):
            path = bundle / 'joint_program.json'
            if path.is_file() and not bundle.is_symlink() and not path.is_symlink():
                yield path


def find_reviewed_program(point_report_path, data_root):
    """Return an exact, validated recent bundle, or fall back to fresh path review."""
    try:
        point_path = Path(point_report_path).resolve()
        current = _read(point_path)
        if (current.get('schema') != editor_program.REPORT_SCHEMA
                or current.get('search_mode') != editor_program.CONTINUOUS_IK_MODE
                or current.get('verification_mode') != 'point_only'
                or current.get('controller_connected') is not False
                or current.get('physical_motion_sent') is not False
                or current.get('failures') != []
                or current['points'] <= 0
                or current.get('model_sha256') != editor_program.model_hashes(data_root)
                or current.get('check_scope', {}).get('ground_checked') is not True):
            return None
        rows = current['rows']
        if (len(rows) != current['points'] or
                not all(row.get('ik_ok') is True and row.get('point_checked') is True for row in rows)):
            return None
        geometry = point_path.parent / 'nominal_geometry.json'
        if Path(current['source']).resolve() != geometry or file_sha256(geometry) != current['source_sha256']:
            return None
        payload = _read(geometry)
        mode = current['search_options'].get('point_cloud_mode', 'automatic')
        cloud = _cloud_key(current.get('point_cloud_check'))
        if mode != 'disabled' and payload.get('reference_cloud'):
            # Manual point IK never creates a fresh cloud snapshot to compare.
            if mode != 'automatic' or not cloud:
                return None
            binding = geometry_reference(payload)
            raw_cloud = geometry.parent / Path(binding['reference_cloud']).expanduser()
            snapshot = check_binding(payload, current)
            if (snapshot is None or file_sha256(raw_cloud) != cloud['raw_input_sha256']
                    or file_sha256(point_path.parent / snapshot['path']) != snapshot['sha256']):
                return None
        fields = ('source_sha256', 'settings', 'model_sha256', 'constraints', 'restriction_config_sha256')
        step_limit = editor_program.max_segment_step_deg(current)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, RuntimeError):
        return None

    for program_path in _recent_programs(point_path):
        try:
            program = _read(program_path)
            if program.get('schema') != editor_program.SCHEMA:
                continue
            evidence = program['evidence']
            if evidence.get('geometry_sha256') != current['source_sha256']:
                continue
            report_path = editor_program._asset(program_path.parent, evidence['report'], evidence['report_sha256'])
            checked = _read(report_path)
            if (checked.get('search_mode') != editor_program.CONTINUOUS_IK_MODE
                    or checked.get('verification_mode') not in ('full', 'existing_solutions')
                    or checked['search_options'].get('point_cloud_mode', 'automatic') != mode
                    or editor_program.max_segment_step_deg(checked) != step_limit
                    or any(checked.get(field) != current[field] for field in fields)
                    or _cloud_key(checked.get('point_cloud_check')) != cloud
                    or not _targets_match(rows, checked)):
                continue
            validated, _ = load_program(program_path)
            if validated == program and file_sha256(report_path) == evidence['report_sha256']:
                return program_path
        except (OSError, TypeError, ValueError, KeyError, AttributeError, RuntimeError):
            continue
    return None
