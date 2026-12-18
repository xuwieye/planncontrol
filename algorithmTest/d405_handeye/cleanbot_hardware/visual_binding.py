"""Resolve a metric ⑤ template for the post-run report. Never authorize motion."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from calib import reference_registration as rr
from . import point_cloud_collision as pc
from .editor_program import REPORT_SCHEMA, _asset


def _json(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'{path.name} 未绑定或确认后已变化')
    data = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError(f'{path.name} 必须是 JSON 对象')
    return data


def _template(name, directory, digest, scale, matrix, source, *, aligned=None):
    if not isinstance(name, str) or not name.strip():
        raise ValueError('缺少原始模板路径')
    path = directory / Path(name).expanduser()
    if not path.is_absolute():
        raise ValueError('原始模板为相对路径且缺少明确的源文件目录')
    path = path.resolve()
    matrix = rr.validate_rigid_matrix(matrix, '当前 Base ← 模板')
    if scale is not None and (type(scale) not in (float, int) or scale not in (1., .001)):
        raise ValueError('原始模板单位无效')
    before = pc.file_sha256(path)
    if digest is not None and digest != before:
        raise ValueError('原始模板与配准时的 SHA256 不一致')
    if aligned is None and (digest is None or scale is None):
        raise ValueError('缺少原始模板的 SHA256 或单位')
    reference = rr.load_cloud(path, unit='mm' if scale == .001 else 'm', load_mesh=True)
    if pc.file_sha256(path) != before:
        raise ValueError('读取期间原始模板已变化')
    if aligned is not None:
        # ⑤ exports transformed *original* vertices, in order. Its separate
        # sampled cloud is intentionally unsuitable for identifying the input.
        if not aligned.is_file():
            raise ValueError('旧版⑤未记录模板摘要或单位，缺少同目录的 reference_aligned_base.ply')
        checksum = pc.file_sha256(aligned)
        xyz = rr.load_cloud(aligned, unit='m')['xyz']
        if pc.file_sha256(aligned) != checksum:
            raise ValueError('读取期间⑤对齐云已变化')
        raw = reference['xyz'] / reference['scale']
        matches = [s for s in ((scale,) if scale is not None else (1., .001))
                   if _same_vertices(raw * s, matrix, xyz)]
        if len(matches) != 1:
            raise ValueError('旧版⑤对齐云无法逐顶点确认模板、变换和唯一单位')
        scale = matches[0]
        reference.update(xyz=raw * scale, scale=scale, unit='mm' if scale == .001 else 'm')
    return dict(reference=reference, base_from_reference=matrix, source=source,
                sha256=before, path=str(path))


def _same_vertices(vertices, matrix, xyz):
    return (vertices.shape == xyz.shape and
            np.allclose(rr.transform_points(vertices, matrix), xyz, atol=1e-7, rtol=0))


def _registration(options):
    path = Path(options['registration_path']).expanduser().resolve()
    data = _json(path, options.get('registration_sha256'))
    if (data.get('base_frame') != 'current_robot_base' or
            data.get('convention') != 'p_base = T_base_from_reference @ p_reference'):
        raise ValueError('请选用⑤导出的当前 Base 配准结果，方向须为 Base ← 模板')
    matrix = rr.validate_rigid_matrix(data.get('T_base_from_reference'), 'T_base_from_reference')
    inverse = rr.validate_rigid_matrix(data.get('T_reference_from_base'), 'T_reference_from_base')
    if not np.allclose(matrix @ inverse, np.eye(4), atol=1e-7, rtol=0):
        raise ValueError('⑤配准正逆矩阵不一致')
    # Reuse the same composition and current-Base checks as the ⑥ handoff.
    pc.geometry_reference(dict(data, reference_cloud=data['reference']))
    base = data.get('base_position_compensation') or {}
    if 'T_capture_base_from_current_base' in base and 'T_capture_base_from_reference' in base:
        capture = rr.validate_rigid_matrix(base['T_capture_base_from_current_base'])
        original = rr.validate_rigid_matrix(base['T_capture_base_from_reference'])
        if not np.allclose(capture @ matrix, original, atol=1e-7, rtol=0):
            raise ValueError('⑤采图 Base 与当前 Base 的变换不一致')
    digest, scale = data.get('reference_sha256'), data.get('reference_scale')
    legacy = digest is None or scale is None
    return _template(data['reference'], path.parent, digest, scale, matrix,
                     'registration_aligned_vertices' if legacy else 'registration',
                     aligned=path.with_name('reference_aligned_base.ply') if legacy else None)


def _snapshot(path, report, source):
    record = report['point_cloud_check']
    if (record.get('frame') != 'current_robot_base' or record.get('units') != 'm'
            or record.get('asset') != pc.ASSET):
        raise ValueError('⑥点云快照未明确标注当前 Base 和米制单位')
    xyz = pc.load_snapshot(path, record)
    result = _template(record['reference_cloud'], Path(report.get('source') or '').parent,
                       record['raw_input_sha256'], record['raw_input_scale'],
                       record['T_current_base_from_reference'], source)
    if not _same_vertices(result['reference']['xyz'], result['base_from_reference'], xyz):
        raise ValueError('原始模板变换后的顶点与⑥当前 Base 点云快照不一致')
    return result


def _external(options):
    path = Path(options['reference_path']).expanduser().resolve()
    if path.name != pc.ASSET or pc.file_sha256(path) != options.get('reference_sha256'):
        raise ValueError('外选的⑥当前 Base 点云快照文件名错误或确认后已变化')
    sibling = path.with_name('ik_report.json')
    if not sibling.is_file():
        return None
    report = _json(sibling, pc.file_sha256(sibling))
    record = report.get('point_cloud_check') or {}
    if record.get('asset_sha256') != options['reference_sha256']:
        raise ValueError('同目录⑥逆解报告没有绑定此外选点云快照')
    return _snapshot(path, report, 'external_snapshot')


def _program(evidence, root):
    from calib.trajectory_document import load_geometry_document
    report_path = _asset(root, evidence['report'], evidence['report_sha256'])
    report = _json(report_path, evidence['report_sha256'])
    geometry = _asset(root, evidence['geometry'], evidence['geometry_sha256'])
    if report.get('schema') != REPORT_SCHEMA or report.get('source_sha256') != evidence['geometry_sha256']:
        raise ValueError('⑥逆解报告与轨迹几何文件不绑定')
    doc = load_geometry_document(geometry)
    if pc.file_sha256(geometry) != evidence['geometry_sha256']:
        raise ValueError('读取期间⑥轨迹几何文件已变化')
    payload = dict(doc.metadata['geometry_template'], base_frame=doc.frame)
    asset = pc.check_binding(payload, report, evidence)
    if asset:
        snapshot = _asset(root, asset['path'], asset['sha256'])
        return _snapshot(snapshot, report, 'program_snapshot')
    # Cloud collision checks may be explicitly disabled while the authored
    # geometry still identifies its original reference for visual inspection.
    binding = pc.geometry_reference(payload)
    if not binding:
        return None
    scale = {'mm': .001, 'm': 1.}.get(binding['input_unit'])
    return _template(binding['reference_cloud'], Path(report.get('source') or '').parent,
                     binding.get('expected_input_sha256'), scale,
                     binding['T_current_base_from_reference'], 'program_geometry')


def resolve_reference(program, path, options):
    """Return the verified original template and its current-Base transform, or None."""
    evidence = program.get('evidence') or {}
    external = 'reference_path' in options or 'reference_sha256' in options
    registration = 'registration_path' in options or 'registration_sha256' in options
    try:
        if sum((external, registration, 'point_cloud' in evidence)) > 1:
            raise ValueError('不能替换⑥已绑定快照或同时指定两份观测模板')
        if registration:
            return _registration(options)
        if external:
            return _external(options)
        if evidence:
            return _program(evidence, Path(path).resolve().parent)
        return None
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError(f'无法核验视觉报告模板：{error}') from error
