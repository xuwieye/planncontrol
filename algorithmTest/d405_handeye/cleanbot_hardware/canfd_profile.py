"""Explicit vendor follow-mode selection for supported CANFD periods."""
MOTION_FREQUENCIES_HZ = (10, 50, 200)
FORCE_FREQUENCIES_HZ = (50, 200)


def profile(frequency_hz):
    if type(frequency_hz) is not int or frequency_hz not in MOTION_FREQUENCIES_HZ:
        raise ValueError('普通CANFD频率仅支持10、50或200 Hz')
    period_ns=1_000_000_000//frequency_hz
    return dict(frequency_hz=frequency_hz,period_s=period_ns/1e9,period_ns=period_ns,
        follow=frequency_hz==200,follow_name='高跟随' if frequency_hz==200 else '低跟随',
        late_ns=period_ns//2,min_gap_ns=period_ns//2,max_gap_ns=period_ns*18//10)


def force_profile(frequency_hz):
    if type(frequency_hz) is not int or frequency_hz not in FORCE_FREQUENCIES_HZ:
        raise ValueError('力位透传频率仅支持50或200 Hz')
    return profile(frequency_hz)


def transport_profile(config):
    """Interpolate a low-rate plan on the proven high-follow send cadence."""
    actual_hz = (200 if config.canfd_interpolate_points and not config.canfd_low_follow
                 else config.canfd_frequency_hz)
    return profile(actual_hz)
