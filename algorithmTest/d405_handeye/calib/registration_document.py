"""Registration persistence always uses capture Base, never simulation world or current Base."""
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import numpy as np
from calib.reference_registration import (validate_rigid_matrix,transform_points,_jsonable,
    ReferenceRegistrationError, register_clouds, registration_fit_passed, require_base_source,
    restore_sampled_reference, source_points_in_roi)
from trajectory_editor.core import atomic_write
from trajectory_editor.poly_binding import digest


def _input_hashes(data):
    hashes = {}
    for name in ('source', 'reference'):
        asset = data[name]
        path = Path(asset['path'])
        loaded = asset.get('sha256')
        if path.is_file():
            hashes[name] = digest(path)
        if loaded is not None and hashes.get(name) != loaded:
            raise ReferenceRegistrationError(f'当前 {name} 点云文件自加载后已变化，请重新加载')
    context = data['source'].get('observation_files') or {}
    if context:
        for name, expected in context.items():
            path = Path(name)
            if not path.is_file() or digest(path) != expected:
                raise ReferenceRegistrationError(f'采样位姿、手眼或原始深度已变化，请重新加载：{path.name}')
        hashes['view_context'] = sha256(json.dumps(context, sort_keys=True).encode('utf-8')).hexdigest()
    return hashes


def save_registration(path,data,result,*,write_trace=True):
    require_base_source(data['source'])
    matrix=validate_rigid_matrix(result['T_base_from_reference'])
    payload={'schema':'cleanbot.registration.v1','base_frame':'capture_robot_base',
        'convention':'p_capture_base = T_base_from_reference @ p_reference',
        'source':data['source']['path'],'reference':data['reference']['path'],
        'units':{'matrix_translation':'m'},'T_base_from_reference':matrix.tolist(),
        'T_reference_from_base':np.linalg.inv(matrix).tolist(),
        'metrics':_jsonable(result.get('metrics',{})),
        'source_roi':_jsonable(result.get('source_roi'))}
    payload['input_sha256']=_input_hashes(data)
    from calib.coordinate_trace import registration_trace,save_trace
    for name in ('T_reference_from_base_manual','T_reference_correction'):
        if result.get(name) is not None:payload[name]=_jsonable(result[name])
    for name in ('reference_sampling', 'registration_request', 'icp', 'reference_visible_aligned'):
        if result.get(name) is not None:
            payload[name]=_jsonable(result[name])
    payload['coordinate_trace']=registration_trace(result,inputs=data)
    atomic_write(path,json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return save_trace(path,payload['coordinate_trace']) if write_trace else {}


def load_registration(path,data,*,require_input_binding=False):
    require_base_source(data['source'])
    payload=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if payload.get('schema')!='cleanbot.registration.v1' or payload.get('base_frame')!='capture_robot_base':
        raise ValueError('只接受明确采图Base的新版配准文件；旧currentBase文件需先核对补偿方向')
    recorded_units=(payload.get('coordinate_trace') or {}).get('input_unit_normalization',{})
    for name in ('source','reference'):
        if Path(payload[name]).resolve()!=Path(data[name]['path']).resolve():
            raise ValueError('配准文件的'+name+'点云与当前输入不同，不能套用旧矩阵')
        expected=payload.get('input_sha256',{}).get(name)
        scale=recorded_units.get(name,{}).get('scale')
        if require_input_binding and (not expected or scale not in (.001,1.)):
            raise ValueError('配准文件缺少输入摘要或单位记录')
        if scale is not None and data[name].get('scale') != scale:
            raise ValueError('配准文件的'+name+'点云单位与当前加载单位不一致')
        if expected is not None:
            target=Path(data[name]['path'])
            if not target.is_file() or data[name].get('sha256',expected)!=expected or digest(target)!=expected:
                raise ValueError('同一路径下的'+name+'点云内容已改变，请重新配准')
    recorded_context = (payload.get('input_sha256') or {}).get('view_context')
    live_context = _input_hashes(data).get('view_context')
    if (recorded_context is not None or require_input_binding and live_context is not None) and recorded_context != live_context:
        raise ValueError('配准文件绑定的采样位姿、手眼或原始深度与当前数据不同，请重新配准')
    matrix=validate_rigid_matrix(payload['T_base_from_reference'])
    inv=validate_rigid_matrix(payload['T_reference_from_base'])
    if not np.allclose(matrix@inv,np.eye(4),atol=1e-7):raise ValueError('配准正/逆矩阵不一致')
    result={'T_base_from_reference':matrix,'T_reference_from_base':inv,
        'reference_aligned':transform_points(data['reference']['xyz'],matrix),
        'metrics':payload.get('metrics',{}),'source_roi':payload.get('source_roi'),
        'mode':'loaded_capture_base_registration'}
    if payload.get('registration_request') is not None:
        result['registration_request']=payload['registration_request']
    if payload.get('icp') is not None:
        result['icp'] = payload['icp']
    if 'reference_visible_aligned' in payload:
        preview = np.asarray(payload['reference_visible_aligned'], dtype=np.float64).reshape(-1, 3)
        if len(preview) > 7000 or not np.isfinite(preview).all():
            raise ValueError('配准文件可见区预览点无效')
        result['reference_visible_aligned'] = preview
    if 'reference_sampling' in payload:
        sampling=payload['reference_sampling']
        result['reference_sampling']=sampling
        result['reference_points_used']=restore_sampled_reference(data['reference'],sampling)
    for name in ('T_reference_from_base_manual','T_reference_correction'):
        if payload.get(name) is not None:result[name]=validate_rigid_matrix(payload[name])
    from calib.coordinate_trace import registration_trace
    registration_trace(result) # validate optional manual/ICP provenance, without guessing missing data
    return result


def _roi_bounds(roi):
    if roi is None:
        return None
    bounds = np.asarray(roi, dtype=np.float64)
    if bounds.shape != (2,3) or not np.isfinite(bounds).all():
        raise ReferenceRegistrationError('D405 源云 ROI 坐标无效')
    return np.sort(bounds, axis=0).tolist()


def register_with_history(data, settings, *, output_dir, source_roi=None,
                          manual_transform_reference_from_base=None, initial_transform=None,
                          on_progress=None, on_log=None):
    """Repeat a verified request exactly, or refine from a matching saved alignment."""
    def log(level, message):
        if on_log is not None:
            on_log(level, message)

    def reuse(saved, label):
        points = source_points_in_roi(data['source']['xyz'], roi)
        return dict(saved, source_points_used=points,
                    source_aligned_reference=transform_points(points, saved['T_reference_from_base']),
                    settings=settings, elapsed_s=0., registration_reused=label)

    input_hashes = _input_hashes(data)
    roi = _roi_bounds(source_roi)
    manual = manual_transform_reference_from_base
    is_mesh = 'triangles' in data['reference']
    request = _jsonable(dict(version=2 if is_mesh else 1, settings=asdict(settings), source_roi=roi,
                            T_reference_from_base_manual=manual))
    previous = None
    cache = Path(output_dir).expanduser().resolve() / 'last_good_registration.json' if output_dir else None
    if cache is not None:
        for path in (cache, cache.with_name('registration.json')):
            if not path.is_file():
                continue
            try:
                saved = load_registration(path, data, require_input_binding=True)
                if (_roi_bounds(saved.get('source_roi')) != roi or
                        not registration_fit_passed(saved['metrics'])):
                    continue
            except (OSError, ValueError, TypeError, KeyError, ReferenceRegistrationError):
                continue
            if saved.get('registration_request') == request:
                if _input_hashes(data) != input_hashes:
                    raise ReferenceRegistrationError('点云文件在复用期间发生变化，请重新加载')
                log('INFO', f'⑤ 输入、单位、ROI 和参数一致，已复用配准矩阵：{path}')
                return reuse(saved, '已复用相同输入和参数的配准')
            if previous is None and manual is None:
                previous = saved, path

    solve_settings = settings
    if previous is not None:
        saved, path = previous
        initial_transform = saved['T_base_from_reference']
        solve_settings = replace(settings, use_global=False)
        log('INFO', f'⑤ 已核对上次通过的配准与当前两份点云、单位和 ROI，从该矩阵开始精配准：{path}')
    result = register_clouds(data['source'], data['reference'], settings=solve_settings,
        source_roi=roi, initial_transform=initial_transform,
        manual_transform_reference_from_base=manual, on_progress=on_progress, on_log=on_log)
    if (previous is not None and not registration_fit_passed(result['metrics']) and
            (not is_mesh or previous[0]['metrics'].get('kind') == 'visible_point_to_mesh')):
        log('WARN', '⑤ 本次精配准贴合较弱，已恢复已核验的上次配准矩阵')
        result = reuse(previous[0], '已恢复已核验的上次配准')
    if _input_hashes(data) != input_hashes:
        raise ReferenceRegistrationError('点云文件在配准期间发生变化，请重新加载')
    result.update(registration_request=request, settings=settings)
    if cache is not None and {'source', 'reference'} <= input_hashes.keys() and registration_fit_passed(result['metrics']):
        try:
            save_registration(cache, data, result, write_trace=False)
        except OSError as error:
            log('WARN', f'⑤ 上次配准矩阵记录未保存：{error}')
    return result
