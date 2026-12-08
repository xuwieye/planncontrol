"""Contact acceptance state only; never commands motion or changes force data."""
from .force_limits import normalize_limits, positive_limit, tool_z_force_limit


def validate_contact_range(limits,target):
    """Return whether a paired, explicit contact interval has been configured."""
    lower=limits.get('contact_min_force_n');upper=limits.get('contact_max_force_n')
    if lower is None and upper is None:return False
    if lower is None or upper is None:raise ValueError('接触力区间上下限必须同时设置或同时留空')
    for name,value in (('contact_min_force_n',lower),('contact_max_force_n',upper)):
        if not positive_limit(value):
            raise ValueError('无效力控边界：'+name)
    if not lower<target<upper:raise ValueError('接触力区间必须满足：下限 < 目标力 < 上限')
    if upper>tool_z_force_limit(limits):raise ValueError('接触力区间上限不能超过工具 Z 力保护上限')
    return True


def validate_execution_limits(values, defaults, target):
    limits = normalize_limits(values, defaults)
    range_enabled = validate_contact_range(limits, target)
    if tool_z_force_limit(limits) <= target:
        raise ValueError('工具 Z 力保护上限必须大于目标接触力')
    if not range_enabled and limits['contact_threshold_n'] >= target:
        raise ValueError('接触检测阈值必须小于目标接触力')
    return limits


class ContactTracker:
    """Track accepted contact separately from sustained target-force accuracy.

    ``measured`` is tool-Z force normalized by the operator-verified sign. No
    baseline subtraction, sign inference or sensor-zero operation happens here.
    Pre-activation samples are observations only. Tangential motion is released
    only after the selected contact policy has held continuously. An explicit
    interval accepts contact in that interval; it does not certify target force.
    """
    def __init__(self,settings,limits):
        self.target=float(settings.target_force_n);self.limits=limits
        self.range_enabled=validate_contact_range(limits,self.target)
        self.minimum=limits.get('contact_min_force_n');self.maximum=limits.get('contact_max_force_n')
        self.policy='contact_force_range' if self.range_enabled else 'target_force_band'
        self.verified=False;self.ever=False
        self.stable_since=None;self.target_since=None;self.lost_since=None;self.error_since=None

    def update(self,now,measured,*,started,origin):
        limits=self.limits;present=measured>=(self.minimum if self.range_enabled else limits['contact_threshold_n'])
        error=measured-self.target;in_force=abs(error)<=limits['contact_tolerance_n']
        in_range=self.minimum<=measured<=self.maximum if self.range_enabled else None
        accepted=in_range if self.range_enabled else in_force and present
        elapsed=0. if not started or origin is None else max(0.,now-origin)
        if not started:
            self.stable_since=None;self.target_since=None;self.lost_since=None;self.error_since=None
        else:
            if origin is None:raise ValueError('力控已启动但缺少启动时间')
            self.ever=self.ever or present
            if in_force and present:
                if self.target_since is None:self.target_since=now
            else:self.target_since=None
            if accepted:
                if self.stable_since is None:self.stable_since=now
            else:self.stable_since=None
            if (not self.verified and elapsed<=limits['contact_timeout_s'] and self.stable_since is not None
                    and now-self.stable_since>=limits['contact_settle_s']):
                self.verified=True
            if self.verified:
                if present:self.lost_since=None
                elif self.lost_since is None:self.lost_since=now
                if in_force:self.error_since=None
                elif self.error_since is None:self.error_since=now
        return self._snapshot(now,measured,started,elapsed,present,in_force,in_range)

    def observe_native(self,stamp,measured,status):
        """Report timers from the exact UDP sample checked by the native guard."""
        self.verified=status['verified'];self.ever=status['ever']
        self.stable_since=status['stable_since'];self.target_since=status['target_since']
        self.lost_since=status['lost_since'];self.error_since=status['error_since']
        origin=status['origin'];started=origin is not None
        elapsed=max(0.,stamp-origin) if started else 0.
        present=measured>=(self.minimum if self.range_enabled else self.limits['contact_threshold_n'])
        in_force=abs(measured-self.target)<=self.limits['contact_tolerance_n']
        in_range=self.minimum<=measured<=self.maximum if self.range_enabled else None
        result=self._snapshot(stamp,measured,started,elapsed,present,in_force,in_range)
        # Failure events come from the native guard. Only accepted frames are
        # published here, including frames just before a native contact timeout.
        result['failure_code']=None
        return result

    def _snapshot(self,now,measured,started,elapsed,present,in_force,in_range):
        limits=self.limits
        def duration(stamp):return max(0.,now-stamp) if stamp is not None else 0.
        stable=duration(self.stable_since);lost=duration(self.lost_since);force_error=duration(self.error_since)
        target_stable=duration(self.target_since)
        target_verified=bool(started and self.target_since is not None and target_stable>=limits['contact_settle_s'])
        failure=None
        if self.range_enabled and measured>self.maximum:failure='contact_force_high'
        elif started:
            if not self.verified and elapsed>limits['contact_timeout_s']:failure='contact_not_established'
            elif self.verified and self.lost_since is not None and lost>limits['lost_contact_s']:failure='contact_lost'
            elif (not self.range_enabled and self.verified and self.error_since is not None
                    and force_error>limits['force_error_timeout_s']):failure='force_error'
        return dict(stage='prestart' if not started else 'streaming' if self.verified else 'establishing_contact',
            contact_acceptance_policy=self.policy,contact_min_force_n=self.minimum,contact_max_force_n=self.maximum,
            contact_force_in_range=in_range,target_force_verified=target_verified,
            target_force_stable_for_s=target_stable,
            contact_present=bool(present),contact_ever_detected=bool(self.ever),contact_verified=bool(self.verified),
            in_force=bool(in_force),stable_for_s=stable,lost_for_s=lost,force_error_for_s=force_error,
            activation_elapsed_s=elapsed,signed_force_error_n=float(measured-self.target),measured_signed_tool_z_force_n=float(measured),
            target_signed_normalized_force_n=self.target,failure_code=failure)


def failure_message(snapshot,limits):
    code=snapshot['failure_code']
    if code=='contact_not_established':
        range_mode=snapshot.get('contact_acceptance_policy')=='contact_force_range'
        label=(f"接触力区间[{snapshot['contact_min_force_n']:g},{snapshot['contact_max_force_n']:g}]N"
            if range_mode else '目标力带')
        detail=(f"{'区间接触未在时限内建立' if range_mode else '单点恒力未在时限内稳定'}：启动后{snapshot['activation_elapsed_s']:.3f}s，"
            f"建立时限{limits['contact_timeout_s']:.3f}s；{label}内连续"
            f"{snapshot['stable_for_s']:.3f}s / 要求{limits['contact_settle_s']:.3f}s；未开始切向擦拭")
    elif code=='contact_lost':
        threshold=snapshot.get('contact_min_force_n') or limits['contact_threshold_n']
        detail=(f"稳定接触后持续失去接触：低于{threshold:.3f}N已持续"
            f"{snapshot['lost_for_s']:.3f}s > {limits['lost_contact_s']:.3f}s")
    elif code=='force_error':
        detail=(f"恒力偏差持续超出允许范围：已持续{snapshot['force_error_for_s']:.3f}s"
            f" > {limits['force_error_timeout_s']:.3f}s")
    elif code=='contact_force_high':
        detail=(f"归一工具Z接触力超过允许上限{snapshot['contact_max_force_n']:g}N；"
            '立即停止，不等待目标力稳定或接触建立')
    else:raise ValueError('没有接触状态失败原因')
    return (detail+f"；归一接触压力{snapshot['measured_signed_tool_z_force_n']:.3f}N，"
        f"目标{snapshot['target_signed_normalized_force_n']:.3f}±{limits['contact_tolerance_n']:.3f}N；"
        '请核对实际间隙、接触表面及实测力方向；未自动修改力方向、零点或阈值')
