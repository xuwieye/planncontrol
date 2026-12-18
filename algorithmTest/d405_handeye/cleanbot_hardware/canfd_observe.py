"""Passive Gemini measurements for ordinary joint CANFD. No sender or force inputs."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
import numpy as np
from utils.transforms import pose_to_matrix
from .client import RobotError
from .force_reference import reference_poses
from .visual_servo import MAX_AGE_S, MAX_GAP_S, VisualServo, VisualSurface, load_calibration


def observe_options(mode, options):
    if mode != 'canfd_stream' or not isinstance(options, dict) or options.get('mode') != 'observe':
        raise RobotError('普通轨迹仅支持 CANFD 流式的视觉仅观测，禁止纠偏')
    if not all(isinstance(options.get(k), str) and options[k].strip()
               for k in ('handeye_path', 'handeye_sha256')):
        raise RobotError('请为普通轨迹选择③ Gemini 336L 手眼标定结果')
    keys = ['mode', 'handeye_path', 'handeye_sha256']
    if 'reference_path' in options or 'reference_sha256' in options:
        if not all(isinstance(options.get(k), str) and options[k].strip()
                   for k in ('reference_path', 'reference_sha256')):
            raise RobotError('普通观测参考点云信息不完整')
        keys.extend(['reference_path', 'reference_sha256'])
    if 'registration_path' in options or 'registration_sha256' in options:
        if 'reference_path' in options:
            raise RobotError('独立参考点云和⑤配准结果只能选择一个')
        if not all(isinstance(options.get(k), str) and options[k].strip()
                   for k in ('registration_path', 'registration_sha256')):
            raise RobotError('⑤配准结果信息不完整')
        keys.extend(['registration_path', 'registration_sha256'])
    return {k: options[k] for k in keys}


class CanfdObserver(VisualServo):
    """Interpolate measured encoders on the camera worker using kernel packet time.

    Ordinary UDP has no guaranteed controller TCP frame. Its measured joints,
    the frozen URDF and the program TCP determine the actual camera transform.
    Sent sample indices select only the nominal region and tool axes.
    """
    def __init__(self, options, bundle, model, samples, cancel, folder):
        options = observe_options('canfd_stream', options)
        values = np.asarray(bundle.program['tool_tcp_mm_deg'], dtype=float)
        tcp = pose_to_matrix([*(values[:3]/1000), *np.deg2rad(values[3:])])
        self.model = model
        poses = reference_poses(samples, model, tcp, cancel)
        if (bundle.program.get('evidence') or {}).get('point_cloud'):
            if 'reference_path' in options or 'registration_path' in options:
                raise RobotError('当前程序已绑定参考云，不能替换')
            super().__init__(options, bundle.program, bundle.path, model, tcp, None, cancel)
            source = 'bound_program'
        else:
            # A standalone reference is visual evidence only. It confers no
            # collision clearance, execution approval or force-control ability.
            calibration = load_calibration(options)
            surface, digest, source = None, None, 'depth_only'
            if 'reference_path' in options:
                from .point_cloud_collision import ASSET
                path = Path(options['reference_path'])
                if path.name != ASSET:
                    raise RobotError('请使用⑥导出的当前 Base 米制点云快照 '+ASSET)
                data = path.read_bytes()
                digest = sha256(data).hexdigest()
                if digest != options['reference_sha256']:
                    raise RobotError('确认后参考点云发生变化，请重新选择')
                points = np.load(BytesIO(data), allow_pickle=False)
                if not isinstance(points,np.ndarray) or points.dtype.kind not in 'fiu':
                    raise RobotError('参考云应为米制 XYZ 数组')
                surface = VisualSurface(points)
                source = 'operator_current_base'
            self._init_session(options, calibration, tcp, surface, digest, bundle.program, bundle.path)
        self.poses = poses
        self.log_path = folder / 'visual_observation.jsonl'
        self.log = None
        self.report.update(source='ordinary_canfd', reference_source=source,
                           pose_source='measured_udp_joints_fk', paired_frames=0,
                           gain=0., commands_modified=False, log_path=str(self.log_path),
                           logged_samples=0, logged_valid=0)

    def open(self):
        self.log = self.log_path.open('x', encoding='utf-8')
        super().open()

    inspection_entry_end = 0

    def start_observing(self):
        self.start(self.poses, self.inspection_entry_end)

    def push(self, state, sent):
        # Do not run FK, image processing, logging or SDK calls in the UDP reader.
        index = max(0, min(sent-1, len(self.poses)-1))
        with self.condition:
            self.history.append((state['_feedback_monotonic'], tuple(state['joint']), index, sent > 0))
            self.condition.notify()

    def _at(self, stamp):
        with self.condition:
            self.condition.wait_for(lambda: self.history and self.history[-1][0] >= stamp, .025)
            history = list(self.history)
        for lo, hi in zip(reversed(history[:-1]), reversed(history)):
            t0, q0, index, moving = lo
            t1, q1, _, after = hi
            if not t0 <= stamp <= t1:
                continue
            if not 0 < t1-t0 <= MAX_GAP_S or moving != after:
                break
            u = (stamp-t0)/(t1-t0)
            q = (1.-u)*np.asarray(q0) + u*np.asarray(q1)
            if q.shape != (7,) or not np.isfinite(q).all():
                break
            return self.model.fk(np.deg2rad(q)) @ self.tcp, index, moving
        raise ValueError('深度帧缺少相邻的实测关节反馈')

    def wait_ready(self, cancel):
        deadline = time.monotonic()+3.
        while time.monotonic() < deadline:
            if cancel():
                raise RobotError('普通轨迹视觉观测准备已取消')
            if self.ready():
                return
            self.stop.wait(.01)
        reason = (self.current or {}).get('status', '未收到深度帧')
        raise RobotError('普通轨迹视觉观测未就绪，未透传：'+reason)

    def _estimate(self, stamp, depth, scale):
        if self.surface is not None:
            result = super()._estimate(stamp, depth, scale)
        else:
            actual, k, moving = self._at(stamp)
            self._measured_tcp = actual
            points = self.projector.points(depth, scale, actual)
            local = (points - actual[:3, 3]) @ actual[:3, :3]
            r2 = local[:, 0]**2 + local[:, 1]**2
            ring = local[(r2 >= .030**2) & (r2 <= .105**2) & (np.abs(local[:, 2]) <= .060)]
            result = dict(paired=True, sample_index=k, active=moving, depth_only=True,
                          valid=False, reason='无参考云，无法计算曲面 XY 偏差',
                          depth_points=len(points), roi_points=len(ring))
            # Signed median in the brush annulus is a depth statistic only.
            # The contact patch at the centre may be occluded by the tool.
            if len(ring) >= 100:
                result['ring_median_z_mm'] = float(1000*np.median(ring[:, 2]))
            if len(points) < 100:
                result['reason'] = '有效深度不足'
        self.report['paired_frames'] += 1
        return result

    def reading(self):
        row = self.current
        age = time.monotonic()-row['stamp_s'] if row else None
        fresh = age is not None and 0 <= age <= MAX_AGE_S
        valid = bool(fresh and row['valid'] and not self.error)
        status = self.error or ('等待深度帧' if not row else row['status'] if fresh else '视觉帧已过期')
        value = dict(row or {}, mode='observe', valid=valid, status=status,
                     age_ms=None if age is None else age*1000, applied_tool_mm=[0., 0.])
        if not valid:
            for field in ('offset_tool_mm', 'offset_base_m', 'filtered_base_m', 'normal_offset_mm'):
                value.pop(field, None)
        if not fresh or self.error:
            for field in ('depth_only','depth_points','roi_points','ring_median_z_mm'):
                value.pop(field, None)
        return value

    def publish(self, detail):
        """Called only from the UI publisher. Disk latency never delays the sender."""
        row = self.reading()
        detail['visual_servo'] = row
        self.report['last_observation'] = row
        if self.log is not None and 'log_error' not in self.report:
            try:
                sample = dict(stage=detail['stage'], sent_samples=detail['sent_samples'], visual_servo=row)
                self.log.write(json.dumps(sample, ensure_ascii=False, allow_nan=False)+'\n')
                self.report['logged_samples'] += 1
                self.report['logged_valid'] += int(row['valid'])
            except (OSError, ValueError, TypeError) as exc:
                self.report['log_error'] = str(exc)

    def close(self):
        try:
            super().close()
        finally:
            if self.log is not None:
                self.log.close()
