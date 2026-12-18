"""Offline eye-in-hand checks: F=base<-flange, X=flange<-camera, C=camera<-board.

No camera/arm connections. A validation never refits X. Training consistency is
explicitly NOT an independent accuracy measurement. Distances are metres inside.
"""
from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, asdict
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation


class ValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ValidationSettings:
    mode: str = 'consistency'
    translation_mm: float = 10.
    rotation_deg: float = 1.5
    pnp_rms_px: float = 2.
    anchor_count: int = 3
    use_training_board: bool = False
    board_static_confirmed: bool = False
    redetect: bool = False
    min_evaluation: int = 3

    def checked(self):
        if self.mode not in ('consistency', 'independent'):
            raise ValidationError('未知验证模式')
        values = [self.translation_mm, self.rotation_deg, self.pnp_rms_px]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValidationError('平移、旋转和重投影阈值必须是有限正数')
        if not 1 <= self.anchor_count <= 100 or not 3 <= self.min_evaluation <= 100:
            raise ValidationError('锚定点数量或最少评估点数量超出范围')
        if self.mode == 'independent' and not self.board_static_confirmed:
            raise ValidationError('请确认：验证会话内基座/底盘静止、标定板固定，且相机/法兰安装没有变化')
        return self


def rigid(value, label='变换矩阵'):
    m = np.asarray(value, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValidationError(label + '必须是有限的 4×4 矩阵')
    r = m[:3, :3]
    if (not np.allclose(m[3], [0, 0, 0, 1], atol=1e-7) or
            not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or
            abs(np.linalg.det(r) - 1) > 1e-4):
        raise ValidationError(label + '不是有效 SE(3) 刚体变换；请核对矩阵方向与单位')
    return m.copy()


def inverse(m):
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


def error(reference, actual):
    delta = inverse(reference) @ actual
    angle = np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())
    return float(np.linalg.norm(delta[:3, 3]) * 1000), float(angle)


def mean_transform(values):
    if not len(values):
        raise ValidationError('不能对空样本求平均板位姿')
    out = np.eye(4)
    out[:3, :3] = Rotation.from_matrix(np.asarray(values)[:, :3, :3]).mean().as_matrix()
    out[:3, 3] = np.mean(np.asarray(values)[:, :3, 3], axis=0)
    return out


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def observation_tokens(observation, directory=None):
    canonical = np.round(np.r_[observation.F.ravel(), observation.C.ravel()], 11)
    canonical[np.abs(canonical) < 1e-11] = 0  # Normalize signed zero for stable numeric identities.
    tokens = {'matrices:' + _hash(canonical.astype('<f8').tobytes())}
    if directory is not None:
        folder = Path(directory) / 'samples' / observation.name
        path = folder / 'pose.json'
        if path.is_file():
            raw = path.read_bytes()
            tokens.add('pose_file:' + _hash(raw))
            payload = json.loads(raw)
            if payload.get('created') and payload.get('flange_pose'):
                ident = json.dumps([payload['created'], payload['flange_pose']], sort_keys=True).encode()
                tokens.add('capture:' + _hash(ident))
            # Copied images remain detectable if pose.json or PnP was reformatted/recomputed.
            images = sorted(folder.glob('color_*.jpg'))
            if images:
                tokens.add('image:' + _file_hash(images[0]))
    return sorted(tokens)


def capture_provenance(session):
    """Record immutable observation identities when solving, including redetected C matrices."""
    meta = session.meta or {}
    board = meta.get('pnp_board') or meta.get('board') or {}
    return {'schema': 'cleanbot.handeye.provenance.v1', 'session': session.name,
            'camera_serial': str((meta.get('camera') or {}).get('serial') or ''),
            'board': {k: board[k] for k in ('cols', 'rows', 'square_mm', 'marker_mm', 'dictionary', 'legacy_pattern') if k in board},
            'observations': [{'name': obs.name, 'tokens': observation_tokens(obs, session.directory)}
                             for obs in session.observations]}


def read_calibration(source):
    """Load a result file or a current in-memory SolveResult without changing either."""
    if hasattr(source, 'to_dict'):
        data = copy.deepcopy(source.to_dict())
        origin = str(Path(source.session_dir) / 'result.json')
        source_kind = 'current_memory_result'
    elif isinstance(source, dict):
        data = copy.deepcopy(source)
        origin = str(data.get('_result_path', ''))
        source_kind = str(data.get('_source_kind') or 'payload')
    else:
        path = Path(source).expanduser().resolve()
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        origin, source_kind = str(path), 'saved_result'
    rigid(data.get('X'), 'X = flange←camera')
    if data.get('Y') is not None:
        rigid(data['Y'], 'Y = base←board')
    if data.get('kind') and 'eye-in-hand' not in str(data['kind']).lower():
        raise ValidationError('该结果未标记为 eye-in-hand，不能套用当前验证公式')
    data['_result_path'], data['_source_kind'] = origin, source_kind
    return data


def load_observations(directory, *, redetect=False, on_log=None, on_progress=None):
    from calib.solver import load_sample
    directory = Path(directory).expanduser().resolve()
    if not (directory / 'meta.json').is_file():
        raise ValidationError('验证会话必须有 meta.json 和 samples/pose_*/pose.json')
    meta = json.loads((directory / 'meta.json').read_text(encoding='utf-8-sig'))
    paths = sorted((directory / 'samples').glob('*/pose.json'))
    if not paths:
        raise ValidationError('该会话没有采集样本')
    detector = None
    if redetect:
        from camera.preview import PreviewDetector
        detector = PreviewDetector(on_log=on_log)
        # Redetection uses the CURRENT board definition, not necessarily the old capture metadata.
        spec = detector.spec
        meta = copy.deepcopy(meta)
        meta['board'] = {k: getattr(spec, k) for k in ('cols', 'rows', 'square_mm', 'marker_mm', 'dictionary', 'legacy_pattern')
                         if hasattr(spec, k)}
    observations, skipped = [], []
    for i, path in enumerate(paths):
        if on_progress:
            on_progress(5 + int(40 * i / len(paths)), '读取验证样本：' + path.parent.name)
        try:
            obs = load_sample(path, detector=detector, camera_meta=meta.get('camera') or {}, undistort=True)
            if obs is None:
                raise ValidationError('没有板位姿')
            obs.F, obs.C = rigid(obs.F, '法兰 F'), rigid(obs.C, '板位姿 C')
            raw = json.loads(path.read_text(encoding='utf-8-sig'))
            # The historical loader uses 0 for missing RMS; never treat missing quality as zero error.
            rms = obs.rms_px if redetect else (raw.get('board') or {}).get('rms_px')
            rms = None if rms is None else float(rms)
            if rms is not None and (not math.isfinite(rms) or rms < 0):
                raise ValidationError('PnP RMS 不是有效非负数')
            observations.append({'name': path.parent.name, 'F': obs.F, 'C': obs.C, 'rms_px': rms,
                                 'corners': obs.corners, 'tokens': observation_tokens(obs, directory)})
        except Exception as exc:
            skipped.append({'name': path.parent.name, 'reason': str(exc)})
    if not observations:
        raise ValidationError('会话没有有效样本：' + '; '.join(x['reason'] for x in skipped[:3]))
    return {'directory': directory, 'name': directory.name, 'meta': meta,
            'observations': observations, 'skipped': skipped}


def training_provenance(calibration):
    value = calibration.get('provenance') or {}
    if value.get('schema') == 'cleanbot.handeye.provenance.v1' and value.get('observations'):
        return value
    # Older result files: recover provenance only from the actual original session.
    candidates = []
    origin = calibration.get('_result_path')
    if origin:
        candidates.append(Path(origin).parent)
    if calibration.get('session_dir'):
        candidates.append(Path(calibration['session_dir']))
    import config
    if calibration.get('session'):
        candidates.append(Path(config.DATA_ROOT) / Path(calibration['session']).name)
    for directory in candidates:
        if directory.name != calibration.get('session') or not (directory / 'meta.json').is_file():
            continue
        from calib.solver import Observation, SessionData
        loaded = load_observations(directory)
        used = {r['name'] for r in calibration.get('samples', []) if r.get('name')}
        if not used:
            continue  # Cannot prove which samples produced a historical X.
        selected = [r for r in loaded['observations'] if r['name'] in used]
        if {r['name'] for r in selected} != used:
            continue
        session = SessionData(directory=directory, meta=loaded['meta'], observations=[
            Observation(index=int(r['name'].split('_')[-1]), F=r['F'], C=r['C']) for r in selected])
        recovered = capture_provenance(session)
        recovered['reconstructed_from_current_files'] = True
        return recovered
    return None


def _summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {'count': 0, 'mean': None, 'median': None, 'rms': None, 'p95': None, 'max': None}
    return {'count': len(values), 'mean': float(values.mean()), 'median': float(np.median(values)),
            'rms': float(np.sqrt(np.mean(values ** 2))), 'p95': float(np.percentile(values, 95)),
            'max': float(values.max())}


def motion_checks(rows, X):
    distances, angles, arm_angles, axes = [], [], [], []
    for i, j in itertools.islice(itertools.combinations(range(len(rows)), 2), 3000):
        a, b = rows[i], rows[j]
        A = inverse(a['F']) @ b['F']
        B = a['C'] @ inverse(b['C'])
        # F_i X C_i = F_j X C_j => inv(F_i) F_j X = X C_i inv(C_j).
        mm, deg = error(A @ X, X @ B)
        distances.append(mm); angles.append(deg)
        vector = Rotation.from_matrix(A[:3, :3]).as_rotvec()
        angle = np.degrees(np.linalg.norm(vector))
        arm_angles.append(angle)
        if angle > 1e-4:
            axes.append(vector)
    singular = np.linalg.svd(np.asarray(axes), compute_uv=False) if axes else np.zeros(3)
    rank = int(np.count_nonzero(singular > max(float(singular[0]), 1e-9) * .01))
    condition = float(singular[0] / singular[-1]) if len(singular) >= 3 and singular[-1] > 1e-12 else None
    return {'pair_count': len(distances), 'translation_mm': _summary(distances),
            'rotation_deg': _summary(angles), 'rotation_axis_rank': rank,
            'rotation_axis_condition': condition, 'arm_max_angle_deg': max(arm_angles, default=0),
            'arm_median_angle_deg': float(np.median(arm_angles)) if arm_angles else 0,
            'formula': 'A=inv(F_i)@F_j; B=C_i@inv(C_j); A@X=X@B'}


def evaluate(calibration, session, settings=None, *, provenance=None):
    from camera import same_wrist_camera

    if not same_wrist_camera(calibration.get('camera'), (session.get('meta') or {}).get('camera')):
        raise ValidationError('验证会话与手眼结果的相机不一致，请选用同一台相机采集的数据')
    settings = (settings or ValidationSettings()).checked()
    X = rigid(calibration['X'], 'X')
    observations = []
    for row in session['observations']:
        row = dict(row)
        row['F'], row['C'] = rigid(row['F'], 'F'), rigid(row['C'], 'C')
        observations.append(row)
    if len(observations) < 3:
        raise ValidationError('至少需要三个有效样本才能进行验证')
    training_tokens = {t for row in (provenance or {}).get('observations', []) for t in row['tokens']}
    if settings.mode == 'independent' and not training_tokens:
        raise ValidationError('缺少训练样本溯源，不能声称独立验证；请加载原会话的 result.json 或重新求解保存')
    eligible, excluded, seen_tokens = [], [], set()
    for row in observations:
        if settings.mode == 'independent' and not row.get('tokens'):
            raise ValidationError('验证样本缺少采集溯源，不能证明其未参与求解')
        overlap = bool(training_tokens.intersection(row.get('tokens', [])))
        if settings.mode == 'independent' and overlap:
            excluded.append({'name': row['name'], 'role': 'excluded_training', 'reason': '参与过求解/重复采集样本'})
        elif settings.mode == 'independent' and seen_tokens.intersection(row.get('tokens', [])):
            excluded.append({'name': row['name'], 'role': 'excluded_duplicate', 'reason': '验证会话内重复的采集样本'})
        else:
            eligible.append(row)
            seen_tokens.update(row.get('tokens', []))
    warnings = []
    if settings.mode == 'consistency':
        warnings.append('同会话一致性不是独立精度验证；低残差不能证明绝对定位准确')
    if excluded:
        warnings.append(f'{len(excluded)} 个训练/重复样本已排除，不计入独立验证')
    reconstructed = bool((provenance or {}).get('reconstructed_from_current_files'))
    if reconstructed:
        warnings.append('历史结果没有不可变溯源，已按原会话当前文件补齐；不能排除原文件曾被替换')
    anchor_count = 0
    if settings.mode == 'independent' and not settings.use_training_board:
        anchor_count = settings.anchor_count
        if len(eligible) < anchor_count + settings.min_evaluation:
            raise ValidationError(f'剔除训练样本后需至少 {anchor_count} 个板位姿锚定点 + '
                                  f'{settings.min_evaluation} 个独立评估点；当前只有 {len(eligible)} 个')
        Y = mean_transform([r['F'] @ X @ r['C'] for r in eligible[:anchor_count]])
        reference_kind = 'new_session_anchor_only'
        warnings.append(f'仅前 {anchor_count} 个新样本锚定板位置，不参与评估；X 保持不变')
    else:
        if calibration.get('Y') is None:
            raise ValidationError('结果缺少 Y=Base←board；不能按原板位置验证，请选独立会话锚定模式')
        Y = rigid(calibration['Y'], '参考板 Y')
        reference_kind = 'training_board_pose'
    if len(eligible) - anchor_count < settings.min_evaluation:
        raise ValidationError('独立评估点不足；请采集未参与求解的新点位')
    rows, scored, bad_anchors = [], [], []
    for i, obs in enumerate(eligible):
        actual = obs['F'] @ X @ obs['C']
        mm, deg = error(Y, actual)
        rms = obs.get('rms_px')
        known_quality = rms is not None and math.isfinite(float(rms)) and float(rms) >= 0
        geometry_ok = mm <= settings.translation_mm and deg <= settings.rotation_deg
        quality_ok = known_quality and rms <= settings.pnp_rms_px and obs.get('corners', 0) >= 6
        role = 'anchor' if i < anchor_count else 'evaluation'
        status = ('ANCHOR' if role == 'anchor' else 'PASS' if geometry_ok and quality_ok
                  else 'FAIL' if not geometry_ok or (known_quality and rms > settings.pnp_rms_px)
                  else 'QUALITY_UNKNOWN')
        row = {'name': obs['name'], 'role': role, 'translation_mm': mm, 'rotation_deg': deg,
               'dx_mm': float((actual[0, 3] - Y[0, 3]) * 1000),
               'dy_mm': float((actual[1, 3] - Y[1, 3]) * 1000),
               'dz_mm': float((actual[2, 3] - Y[2, 3]) * 1000),
               'rms_px': rms, 'corners': obs.get('corners'), 'status': status,
               'T_base_board_predicted': actual.tolist()}
        rows.append(row)
        if role == 'evaluation': scored.append(row)
        elif not quality_ok:
            bad_anchors.append(obs['name'])
    motion = motion_checks(eligible, X)
    weak = motion['rotation_axis_rank'] < 2 or motion['arm_max_angle_deg'] < 5
    if weak: warnings.append('验证姿态变化/旋转轴覆盖较弱，只能说明当前采样范围，建议增加不同方向的倾转样本')
    provenance = provenance or {}
    serial_training = provenance.get('camera_serial', '')
    serial_current = str((session.get('meta', {}).get('camera') or {}).get('serial') or '')
    mismatch = bool(serial_training and serial_current and serial_training != serial_current)
    training_board = provenance.get('board') or {}
    current_board = session.get('meta', {}).get('board') or {}
    for key, value in training_board.items():
        if key in current_board and current_board[key] != value:
            mismatch = True
            warnings.append('标定板参数不一致：' + key)
    if serial_training and serial_current and serial_training != serial_current:
        warnings.append('相机序列号与求解数据不一致，不能把结果当作该相机手眼关系')
    if not serial_training or not serial_current:
        warnings.append('相机序列号记录不完整，仍需人工确认相机及安装未改变')
    failed = [r['name'] for r in scored if r['status'] == 'FAIL']
    missing = [r['name'] for r in scored if r['status'] == 'QUALITY_UNKNOWN']
    if bad_anchors:
        warnings.append('锚定点 PnP 质量不合格或记录不完整：' + '、'.join(bad_anchors))
    verdict = ('FAIL' if failed or mismatch else 'INCOMPLETE' if missing or bad_anchors else
               'SELF_CONSISTENT' if settings.mode == 'consistency' else 'LIMITED' if weak or reconstructed else 'PASS')
    if session.get('skipped'):
        warnings.append('存在无效/缺失样本，已单独列出；不能静默忽略这些数据')
        if verdict == 'PASS': verdict = 'LIMITED'
    return {'schema': 'cleanbot.handeye.validation.v1', 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'mode': settings.mode, 'verdict': verdict, 'independent': settings.mode == 'independent',
            'absolute_accuracy_verified': False, 'identity': 'F_i @ X @ C_i = Y',
            'X_flange_from_camera_m': X.tolist(), 'Y_base_from_board_m': Y.tolist(),
            'reference_kind': reference_kind, 'settings': asdict(settings),
            'calibration_session': calibration.get('session'), 'calibration_source': calibration.get('_result_path'),
            'validation_session': session.get('name'), 'validation_directory': str(session.get('directory', '')),
            'evaluation_count': len(scored), 'pass_count': sum(r['status'] == 'PASS' for r in scored),
            'anchor_count': anchor_count, 'excluded_count': len(excluded),
            'translation_mm': _summary([r['translation_mm'] for r in scored]),
            'rotation_deg': _summary([r['rotation_deg'] for r in scored]),
            'motion_closure': motion, 'rows': rows, 'excluded': excluded,
            'skipped': session.get('skipped', []), 'outlier_names': failed,
            'unknown_quality_names': missing, 'warnings': warnings,
            'notes': '一致性/独立样本验证均非计量真值；未检验机器人绝对精度、深度尺度、工具TCP或动态同步。'}


def validate_session(source, directory, settings=None, *, on_log=None, on_progress=None):
    settings = (settings or ValidationSettings()).checked()
    calibration = read_calibration(source)
    if on_progress: on_progress(1, '读取手眼结果与训练样本溯源')
    provenance = training_provenance(calibration)
    session = load_observations(directory, redetect=settings.redetect,
                                on_log=on_log, on_progress=on_progress)
    if on_progress: on_progress(60, '固定 X，计算板位姿误差及 AX=XB 闭环')
    report = evaluate(calibration, session, settings, provenance=provenance)
    report['calibration_source_kind'] = calibration.get('_source_kind')
    report['calibration_X_sha256'] = _hash(np.asarray(calibration['X'], dtype='<f8').tobytes())
    report['immutable_training_provenance_available'] = bool(provenance and
        not provenance.get('reconstructed_from_current_files'))
    if bool((calibration.get('settings') or {}).get('redetect')) != settings.redetect:
        report['warnings'].append('本次与求解时的“重新检出”选项不同，C_i 可能不是同一套 PnP；请核对板参数与选项')
    if on_progress: on_progress(100, '离线验证完成；没有运动或相机连接')
    return report


def _atomic(path, text):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name(path.name + '.' + time.strftime('%Y%m%d_%H%M%S') + '.' + str(time.time_ns()) + '.bak')
        backup.write_bytes(path.read_bytes())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='', dir=path.parent, delete=False) as stream:
            temporary = stream.name
            stream.write(text); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary): os.unlink(temporary)


def export_report(report, json_path):
    json_path = Path(json_path).with_suffix('.json')
    _atomic(json_path, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    buffer = io.StringIO(newline='')
    keys = ['name', 'role', 'translation_mm', 'rotation_deg', 'dx_mm', 'dy_mm', 'dz_mm', 'rms_px', 'corners', 'status', 'reason']
    writer = csv.DictWriter(buffer, fieldnames=keys, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(report['rows'] + [dict(r, status='EXCLUDED') for r in report['excluded']] +
                     [dict(r, role='skipped', status='INVALID') for r in report['skipped']])
    _atomic(json_path.with_suffix('.csv'), buffer.getvalue())
    return json_path, json_path.with_suffix('.csv')
