"""Explicitly confirmed, point-by-point scan jobs for page ④."""
import json
import math
from pathlib import Path
import threading
import time

from .stitch import StitchError, read_session_samples, SAMPLE_PAYLOAD

DEFAULT_SPEED_PERCENT = 3
SPEED_RANGE = (1, 10)
TARGET_DEG = .1
DRIFT_DEG = .03
QUIET_DEG = .015
MAX_ATTEMPTS = 3


class CaptureDrift(StitchError):
    """Only in-tolerance, stationary capture drift can trigger an in-place retry."""


def valid_speed(value):
    return type(value) is int and SPEED_RANGE[0] <= value <= SPEED_RANGE[1]


def vector(row, count=7):
    if (not isinstance(row, (tuple, list)) or len(row) != count or
            any(type(v) not in (float, int) or not math.isfinite(v) for v in row)):
        raise StitchError(f'需要 {count} 个有限数值，请核对点位和反馈')
    return tuple(map(float, row))


def distance(q, target):
    return max(abs(a-b) for a,b in zip(q,target))


def error_detail(q, ref):
    delta, joint = max((abs(a-b), j) for j, (a,b) in enumerate(zip(q,ref),1))
    return f'J{joint} {delta:.4f}°'


def at_target(q, target, phase):
    if distance(q,target) > TARGET_DEG:
        raise StitchError(f'{phase}偏离目标 {error_detail(q,target)}，上限 {TARGET_DEG}°，已停止')


def verify_prefix(directory, targets, start_index):
    """Require a contiguous, matching set of usable captures, including legacy v1."""
    rows = read_session_samples(directory)
    if len(rows) != start_index - 1:
        raise StitchError(f'续采第 {start_index} 点需要读取前 {start_index-1} 点的原会话')
    for i, row in enumerate(rows, 1):
        folder = Path(row['folder'])
        if row['status'] != 'ok' or row['index'] != i or not row['points']:
            raise StitchError(f'原会话第 {i} 个样本不完整，无法续采')
        data = json.loads((folder/SAMPLE_PAYLOAD).read_text(encoding='utf8'))
        if (data.get('source') != 'auto_waypoint' or data.get('waypoint_index') != i
                or data.get('index') != i or vector(data.get('target_joint_deg')) != targets[i-1]
                or distance(vector(data.get('joint_deg')), targets[i-1]) > TARGET_DEG):
            raise StitchError(f'原会话第 {i} 点与当前点位列表不符，无法续采')
        vector(row['pose'], 6)
        count = data['cloud'].get('median_frames')
        if (type(count) is not int or count < 1 or
                any(not (folder/f'{stream}_{k:02d}.{ext}').is_file()
                    for k in range(count) for stream,ext in [('color','jpg'),('depth','png')])):
            raise StitchError(f'原会话第 {i} 点图片不完整，无法续采')


def measured(robot):
    if robot is None or not robot.connected or robot.dof != 7:
        raise StitchError('需要先连接七轴机械臂')
    state = robot.get_state()
    if state.get('alarm') != []:
        raise StitchError('机械臂报警或报警状态未知，采集已停止')
    return vector(state.get('joint')), vector(state.get('pose'), 6)


class ScanSequence:
    """No persistent motion approval. Only the run worker may send a waypoint."""
    def __init__(self, runner, positions, speed, confirmed, *, start_index=1):
        if confirmed is not True or not valid_speed(speed):
            raise StitchError('须确认本次运动，采图速度范围为 1～10%')
        if not isinstance(positions,(list,tuple)) or not positions:
            raise StitchError('请先记录机械臂点位')
        self.targets = tuple(vector(q) for q in positions)
        if type(start_index) is not int or not 1 <= start_index <= len(self.targets):
            raise StitchError('请核对续采起点')
        self.start_index = start_index
        self.speed = speed
        self.runner = runner
        self.robot = runner.robot
        self.cancelled = threading.Event()
        self.used = False
        self.saved = 0
        self.moving = False

    def gate(self):
        if self.cancelled.is_set():
            raise StitchError(f'已停止自动采图，保留已保存的 {self.saved} 个点位')

    def checked(self):
        self.gate()
        q, pose = measured(self.robot)
        if self.robot.power_state() != 1 or self.robot.run_mode() != 1:
            raise StitchError('需已上电并处于真实模式，不会自动切换')
        if not self.robot.scan_idle():
            raise StitchError('控制器仍有运动，已取消后续点位')
        self.gate()
        return q, pose

    def move(self, target):
        self.gate()
        self.moving = True
        self.robot.scan_movej(list(target), self.speed, self.cancelled)
        dispatched = time.monotonic()
        idle_grace_end = dispatched + 1.0
        deadline = dispatched + 120.0
        while True:
            self.gate()
            current,_ = measured(self.robot)
            if self.robot.scan_idle():
                if distance(current,target) <= TARGET_DEG:
                    self.moving = False
                    return
                if time.monotonic() >= idle_grace_end:
                    raise StitchError('控制器已空闲但关节未到目标点')
            if time.monotonic() >= deadline:
                raise StitchError('点位运动超时，已停止')
            self.cancelled.wait(.05)

    def _quiet_joints(self, target):
        # Check the envelope of the whole window, not just consecutive differences.
        deadline = time.monotonic() + 3.
        window = []
        while True:
            q, _ = self.checked()
            at_target(q, target, '拍前')
            window.append(q)
            window = window[-6:]
            span = tuple(max(axis)-min(axis) for axis in zip(*window))
            if len(window) == 6 and max(span) <= QUIET_DEG:
                return q, max(span)
            if time.monotonic() >= deadline:
                raise StitchError(f'关节未停稳，窗口波动 {error_detail(span, (0.,)*7)}，未采图')
            self.cancelled.wait(.05)

    def capture_stationary(self, number, target, frames):
        prefix = f'自动采图 {number}/{len(self.targets)}'
        camera = self.runner.camera
        checks = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.gate()
            if attempt > 1:
                self.runner._state(f'{prefix} · 原地等稳重拍 {attempt}/{MAX_ATTEMPTS}')
                if not self.robot.wait_until_settled(*self.runner.settings.settle):
                    raise StitchError('原地重拍停稳超时，未继续')
                self.gate()
            record = {'attempt':attempt}
            checks.append(record)

            def before():
                self.runner._state(f'{prefix} · 核对关节停稳')
                q, span = self._quiet_joints(target)
                record.update(before_deg=q, quiet_span_deg=span)
                self.runner._state(f'{prefix} · 采集 {frames} 帧')
                self.gate()

            def after():
                q, _ = self.checked()
                initial = record['before_deg']
                record.update(after_deg=q, drift_deg=distance(initial,q), target_error_deg=distance(q,target))
                at_target(q, target, '拍后')
                if record['drift_deg'] > DRIFT_DEG:
                    raise CaptureDrift(f'采图期间变化 {error_detail(q,initial)}，上限 {DRIFT_DEG}°')
                pose, joints = self.runner.read_flange_pose(strict=True)
                self.gate()
                joints = vector(joints)
                at_target(joints, target, '法兰回读')
                record.update(flange_deg=joints, pose=vector(pose,6))
                for ref in (initial,q):
                    if distance(joints,ref) > DRIFT_DEG:
                        raise CaptureDrift(f'法兰回读变化 {error_detail(joints,ref)}，上限 {DRIFT_DEG}°')

            try:
                if hasattr(camera, 'capture_guarded'):
                    captured = camera.capture_guarded(frames, ('depth',), False, before=before, after=after)
                else:
                    before()
                    captured = camera.capture(frames, save_extra=('depth',), align=False)
                    after()
                self.gate()
                at_target(self.checked()[0], target, '采图收尾')
                return captured, list(record['pose']), list(record['flange_deg']), checks
            except CaptureDrift as exc:
                self.gate()
                record['rejected'] = str(exc)
                self.runner._log('WARN', f'{prefix} 第 {attempt} 次 {exc}，已丢弃本次图像')
                if attempt == MAX_ATTEMPTS:
                    raise StitchError(f'{exc}，共 {attempt} 次未通过，未保存此点') from exc
            except StitchError:
                raise
            except Exception as exc:
                raise StitchError(f'采图或状态检查失败：{exc}') from exc

    def run(self):
        if self.used:
            raise StitchError('本轮授权已使用，请重新确认')
        self.used = True
        robot,runner = self.robot,self.runner
        if self.start_index > 1:
            verify_prefix(runner.writer.directory, self.targets, self.start_index)
        current,_ = self.checked()
        if self.start_index > 1:
            at_target(current, self.targets[self.start_index-1], '续采起点')
        low,high = map(vector,robot.joint_limits())
        for i,q in enumerate((current,*self.targets)):
            for j,(a,b,v) in enumerate(zip(low,high,q),1):
                if not a < b or not a <= v <= b:
                    raise StitchError(f'点位 {i} 的 J{j} 超出关节限位，未启动')
        if not runner.settings.auto_zero_tool:
            raise StitchError('自动采图需要勾选自动切零工具系，确保记录法兰位姿')
        if not robot.wait_until_settled(*runner.settings.settle):
            raise StitchError('起点尚未停稳，未启动')
        if distance(self.checked()[0], current) > .1:
            raise StitchError('准备期间起点变化，未启动')
        if hasattr(runner.camera,'probe'):
            probe = runner.camera.probe()
            if not probe.get('ok'):
                raise StitchError('相机不可用，未启动：'+str(probe.get('detail','')))
        self.gate()
        previous = current
        for i,target in enumerate(self.targets[self.start_index-1:],self.start_index):
            prefix = f'自动采图 {i}/{len(self.targets)}'
            try:
                runner._state(prefix+' · 核对起点')
                now,_ = self.checked()
                if distance(now,previous) > .1:
                    raise StitchError('机械臂位置已变化，请重新核对路径')
                if i == self.start_index and i > 1:
                    at_target(now, target, '续采起点')
                elif distance(now,target) > .01:
                    runner._state(prefix+' · 走位中')
                    self.move(target)
                self.gate()
                runner._state(prefix+' · 等待停稳')
                if not robot.wait_until_settled(*runner.settings.settle):
                    raise StitchError('停稳超时，未采图')
                before,_ = self.checked()
                at_target(before,target,'停稳后')
                result = runner.capture_once(sequence=self, waypoint=(i,target))
                self.saved += 1
                previous = target
                if runner.on_progress:
                    runner.on_progress(round(100*i/len(self.targets)),prefix+' · 已存盘')
                self.gate()
            except Exception as exc:
                if self.moving:
                    try:
                        robot.stop_now()
                    except Exception as failure:
                        raise StitchError(f'{prefix}：{exc}；停止失败，立即检查实体急停：{failure}') from exc
                raise StitchError(f'{prefix}：{exc}；本轮已存 {self.saved} 点') from exc
        return dict(result, auto_count=self.saved)
