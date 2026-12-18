"""Gemini wrist feedback for a single contact segment. No robot SDK calls.

Depth and UDP timestamps refer to host observations, not hardware triggers.
The vision worker owns no native pointers. Only the existing force monitor
publishes fresh estimates to the optional native correction channel.
"""
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from camera import GEMINI_BACKEND, OPENCV_DISTORTION, same_wrist_camera
from calib.cloud import deproject_opencv, depth_to_color_matrix
from utils.transforms import pose_to_matrix
from .visual_surface import VisualSurface
from .visual_inspection import Inspection

MAX_AGE_S = .150
MAX_GAP_S = .020
MAX_COMMAND_M = .001
GAIN = .35


def rigid(value):
    m = np.asarray(value, dtype=float)
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-8, rtol=0.)
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-5, rtol=0.)
            or np.linalg.det(m[:3, :3]) < .99999):
        raise ValueError('视觉伺服坐标变换无效')
    return m


def load_calibration(options):
    if not isinstance(options, dict) or options.get('mode') not in ('observe', 'correct'):
        raise ValueError('视觉伺服模式无效')
    raw = Path(options['handeye_path']).read_bytes()
    if sha256(raw).hexdigest() != options.get('handeye_sha256'):
        raise ValueError('确认后手眼结果变化，请重新选择')
    record = json.loads(raw.decode('utf-8-sig'))
    camera = record.get('camera') or {}
    if camera.get('backend') != GEMINI_BACKEND or not camera.get('serial'):
        raise ValueError('需要带序列号的 Gemini 336L 手眼标定')
    return camera, rigid(record.get('X'))


def correction_maps(model, tcp, samples, cancel):
    """Precompute differential IK at each nominal reference, never on the timer.

    A full six-dimensional constraint holds tool Z translation and orientation
    fixed to first order. Only the two tangent components can contribute.
    """
    out = np.empty((len(samples), 7, 3))
    for start in range(0, len(samples), 1024):
        if cancel():
            raise ValueError('视觉伺服准备已取消')
        q = np.deg2rad(np.asarray(samples[start:start+1024], dtype=float))
        n = len(q)
        positions = np.zeros((n, 3))
        rotations = np.broadcast_to(np.eye(3), (n, 3, 3))
        axes, origins = [], []
        for index, (origin, axis, active) in enumerate(model.steps):
            positions = positions + rotations @ origin[:3, 3]
            rotations = rotations @ origin[:3, :3]
            if active:
                axes.append(rotations @ axis)
                origins.append(positions)
                rotations = rotations @ Rotation.from_rotvec(q[:, index, None] * axis).as_matrix()
        center = positions + rotations @ tcp[:3, 3]
        normal = rotations @ tcp[:3, 2]
        axes = np.stack(axes, axis=1)
        linear = np.cross(axes, center[:, None, :] - np.stack(origins, axis=1))
        jac = np.concatenate((linear, axes), axis=2).transpose(0, 2, 1)
        # Fail closed at rank loss or large amplification, including wrist singularities.
        singular = np.linalg.svd(jac, compute_uv=False)
        if np.any(singular[:, -1] < .005):
            raise ValueError('接触段存在近奇异位姿，拒绝视觉纠偏')
        projector = np.eye(3) - normal[:, :, None] * normal[:, None, :]
        mapping = np.rad2deg(np.linalg.pinv(jac)[:, :, :3] @ projector)
        if not np.isfinite(mapping).all():
            raise ValueError('接触段视觉纠偏关节放大过大，请调整姿态')
        out[start:start+n] = mapping
    return out


def command_cap(maps):
    """Keep 10% headroom below the independent 0.5 degree native limit."""
    peak = float(np.linalg.norm(maps, axis=2).max())
    if not np.isfinite(peak) or peak <= 0 or peak > 4500.:
        raise ValueError('接触段关节放大过大或映射无效，拒绝视觉纠偏')
    return min(MAX_COMMAND_M, .45/peak)


class DepthProjector:
    """Cache undistorted sampled rays, using depth optics and the live camera scale."""
    def __init__(self, camera, calibration, tcp):
        declared, flange_from_rgb = calibration
        if not same_wrist_camera(declared, camera):
            raise ValueError('相机与视觉伺服手眼结果序列号不一致')
        intr = camera['streams']['depth']
        if (intr['model'] != OPENCV_DISTORTION or min(intr['fx'], intr['fy']) <= 0
                or not np.isfinite([intr[k] for k in ('fx','fy','ppx','ppy')]).all()):
            raise ValueError('实时深度内参无效')
        self.shape = intr['h'], intr['w']
        self.tcp_from_depth = (np.linalg.inv(rigid(tcp)) @ rigid(flange_from_rgb)
                               @ rigid(depth_to_color_matrix(camera['extrinsics'])))
        rows, cols = np.mgrid[0:intr['h']:4, 0:intr['w']:4]
        uv = np.column_stack((cols.ravel(), rows.ravel())).astype(float)
        self.rays = deproject_opencv(uv, np.ones(len(uv)), intr)
        if not np.isfinite(self.rays).all():
            raise ValueError('深度反投影无效')

    def points(self, depth, scale, actual):
        if depth.shape != self.shape or not np.isfinite(scale) or scale <= 0:
            raise ValueError('深度尺寸或尺度变化')
        z = depth[::4, ::4].ravel() * scale
        keep = (z >= .15) & (z <= 1.5)
        transform = actual @ self.tcp_from_depth
        return np.einsum('ij,kj->ki', transform[:3, :3], self.rays[keep]*z[keep,None]) + transform[:3, 3]


def interpolate(before, after, stamp):
    """Interpolate reported TCP at frame time. Never extrapolate or use planned FK."""
    t0, p0, k, active0 = before
    t1, p1, _, active1 = after
    if not (t0 <= stamp <= t1 and 0. < t1-t0 <= MAX_GAP_S):
        raise ValueError('深度帧缺少时间相邻的 TCP 反馈')
    u = (stamp - t0) / (t1 - t0)
    a, b = pose_to_matrix(p0), pose_to_matrix(p1)
    delta = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()
    a[:3, :3] = a[:3, :3] @ Rotation.from_rotvec(delta*u).as_matrix()
    a[:3, 3] += (b[:3, 3]-a[:3, 3])*u
    return a, k, active0 and active1


class VisualServo:
    def __init__(self, options, program, path, model, tcp, body, cancel):
        from .editor_program import _asset
        from .point_cloud_collision import bound_scene
        calibration = load_calibration(options)
        evidence = program.get('evidence') or {}
        if not evidence.get('point_cloud'):
            raise ValueError('视觉伺服需要⑥绑定的配准参考云')
        root = Path(path).resolve().parent
        report_path = _asset(root, evidence['report'], evidence['report_sha256'])
        report = json.loads(report_path.read_bytes().decode('utf-8-sig'))
        surface = VisualSurface(bound_scene(program, report, root))
        self._init_session(options, calibration, tcp, surface, evidence['point_cloud']['sha256'], program, path)
        self.maps = correction_maps(model, tcp, body, cancel) if self.correct else None
        self.cap = command_cap(self.maps) if self.correct else 0.
        self.report['cap_mm'] = self.cap*1000

    def _init_session(self, options, calibration, tcp, surface, reference_hash, program, path):
        from camera.local_gemini import LocalGemini
        self.calibration = calibration
        self.correct = options['mode'] == 'correct'
        if self.correct and surface is None:
            raise ValueError('视觉纠偏需要已绑定参考云')
        self.surface = surface
        self.maps, self.cap = None, 0.
        self.tcp = tcp
        self.camera = LocalGemini()
        self.condition = threading.Condition()
        self.history = deque(maxlen=160)
        self.stop = threading.Event()
        self.worker = None
        self.current = None
        self.previous = None
        self.forwarded = None
        self.error = None
        self.inspection = Inspection(program, path, options, tcp)
        self.report = dict(mode=options['mode'], handeye_sha256=options['handeye_sha256'],
                           reference_sha256=reference_hash,
                           serial=self.calibration[0]['serial'], clock='host_system_to_monotonic',
                           hardware_synchronized=False, gain=GAIN, cap_mm=self.cap*1000,
                           frames=0, accepted=0, submitted=0, max_applied_mm=0.)

    def open(self):
        metadata = self.camera.open_depth_session()
        self.projector = DepthProjector(metadata, self.calibration, self.tcp)
        self.inspection.intrinsics = metadata['streams']['depth']
        self.clock_offset = time.monotonic()-time.time()
        self.report.update(depth_shape=self.projector.shape, camera_fps=metadata['color']['fps'])

    def start(self, poses, prefix):
        self.poses, self.prefix = poses, prefix
        self.inspection.start(poses, prefix)
        worker = threading.Thread(target=self._run, name='gemini-visual-servo', daemon=True)
        worker.start()
        self.worker = worker

    def ready(self):
        row = self.current
        if self.error:
            raise RuntimeError(self.error)
        return bool(row and row.get('paired') and (not self.correct or row['valid'])
                    and 0 <= time.monotonic()-row['stamp_s'] <= MAX_AGE_S)

    def check_ready(self, cancel):
        deadline = time.monotonic()+3.
        while time.monotonic() < deadline:
            if cancel():
                raise ValueError('视觉伺服准备已取消')
            if self.ready():
                return
            self.stop.wait(.01)
        status = (self.current or {}).get('status', '未收到深度帧')
        raise RuntimeError('启动前视觉伺服未就绪，未开启力位透传：'+status)

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join(timeout=1.)
            if self.worker.is_alive():
                raise RuntimeError('视觉线程未退出，仍在等待相机释放')
        else:
            self.camera.close_session()

    def _at(self, stamp):
        with self.condition:
            self.condition.wait_for(lambda: self.history and self.history[-1][0] >= stamp, .025)
            history = list(self.history)
        for i in range(len(history)-1, 0, -1):
            if history[i-1][0] <= stamp <= history[i][0]:
                return interpolate(history[i-1], history[i], stamp)
        raise ValueError('相机与机械臂位姿未对齐')

    def _estimate(self, stamp, depth, scale):
        pose, k, active = self._at(stamp)
        self._measured_tcp = pose
        reference = pose_to_matrix(self.poses[k])
        points = self.projector.points(depth, scale, pose)
        estimate = self.surface.estimate(points, reference)
        shift = np.asarray(estimate['offset_base_m'])
        estimate.update(paired=True, sample_index=k, active=active,
                        offset_tool_mm=(1000*reference[:3, :2].T @ shift).tolist())
        if not estimate['valid']:
            self.previous = None
            return estimate
        # These are absolute displacements of the workpiece in Base. Integrating
        # them would drift even when the workpiece remains perfectly still.
        previous = self.previous
        self.previous = (stamp, shift, active)
        if (previous is None or not 0 < stamp-previous[0] <= .18
                or previous[2] != active or np.linalg.norm(shift-previous[1]) > .0012):
            return dict(estimate, valid=False, reason='等待连续两帧一致的视觉偏移')
        return dict(estimate, filtered_base_m=((shift+previous[1])/2.).tolist())

    def _run(self):
        try:
            last_stamp = 0.
            while not self.stop.is_set():
                wall_s, scale, depth = self.camera.read_depth()
                if abs(time.monotonic()-time.time()-self.clock_offset) > .005:
                    raise RuntimeError('主机时钟跳变，视觉时间对齐失效')
                stamp = wall_s + self.clock_offset
                now = time.monotonic()
                if not np.isfinite(stamp) or stamp <= last_stamp or stamp > now:
                    raise RuntimeError('相机时间戳异常或乱序')
                last_stamp = stamp
                try:
                    if now - stamp > MAX_AGE_S:
                        raise ValueError('相机积压旧帧')
                    row = self._estimate(stamp, depth, scale)
                    if time.monotonic() - stamp > MAX_AGE_S:
                        raise ValueError('视觉处理超时')
                except ValueError as exc:
                    self.previous = None
                    row = dict(valid=False, reason=str(exc))
                self.report['frames'] += 1
                if row['valid']:
                    self.report['accepted'] += 1
                self.current = dict(row, stamp_s=stamp, status=row['reason'])
                # Publish first. Only capture data on this worker, never on UDP or CANFD.
                self.inspection.capture(self.current, depth, scale, getattr(self, '_measured_tcp', None),
                                        self.projector.tcp_from_depth)
        except Exception as exc:
            self.error = '视觉伺服失败：'+str(exc)
            self.report['error'] = self.error
        finally:
            self.camera.close_session()

    def finish_inspection(self, folder, summary):
        self.inspection.finish(folder, summary, self.report, self.surface,
                               worker_alive=self.worker is not None and self.worker.is_alive())

    def feedback(self, runner, stamp, pose, k, active):
        with self.condition:
            self.history.append((stamp, list(pose), k, active and self.prefix <= k < len(self.poses)-1))
            self.condition.notify()
        if self.error and self.correct:
            raise RuntimeError(self.error)
        row = self.current
        now = time.monotonic()
        age = None if row is None else now-row['stamp_s']
        fresh = age is not None and 0 <= age <= MAX_AGE_S
        valid = bool(fresh and row['valid'] and not self.error)
        status = self.error or ('等待深度帧' if row is None else row['status'] if fresh else '视觉帧已过期')
        value = dict(row or {}, mode=self.report['mode'], valid=valid, status=status, cap_mm=self.cap*1000,
                     age_ms=None if age is None else age*1000, applied_tool_mm=[0., 0.])
        if self.correct:
            applied = runner.visual_servo_stats()
            j = applied['sample_index']
            if 0 <= j < len(self.poses):
                rotation = pose_to_matrix(self.poses[j])[:3, :2]
                xy = 1000 * rotation.T @ applied['applied_base_m']
                value.update(applied_tool_mm=xy.tolist(), applied_sample_index=j,
                             applied_joint_deg=applied['applied_joint_deg'])
                if valid:
                    residual = rotation.T @ (np.asarray(row['filtered_base_m']) - applied['applied_base_m'])
                    value['residual_tool_mm'] = (1000*residual).tolist()
                self.report['max_applied_mm'] = max(self.report['max_applied_mm'], float(np.linalg.norm(xy)))
            if row is not None and row is self.forwarded and row.get('active') and not active:
                # Consume this frame on contact loss, even if it is still young.
                runner.update_visual_servo(row['stamp_s'], None)
            if row is not self.forwarded and row is not None:
                self.forwarded = row
                use = (valid and active and row.get('active') and self.prefix <= k < len(self.poses)-1
                       and self.prefix <= j < len(self.poses)-1)
                command = None
                if use:
                    # Compare the observed surface shift to the portion already
                    # applied. Do not feed the controller's tracking lag or Z
                    # compliance into an accumulating position command.
                    target = rotation @ (xy*.001 + GAIN*residual)
                    target *= self.cap/max(self.cap, np.linalg.norm(target))
                    command = target.tolist()
                    value['command_base_m'] = command
                    self.report['submitted'] += 1
                runner.update_visual_servo(row['stamp_s'], command)
        return value
