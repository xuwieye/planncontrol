"""Explicit vendor follow-mode selection for supported CANFD periods."""
def profile(frequency_hz):
    if type(frequency_hz) is not int or frequency_hz not in (50,200):
        raise ValueError('CANFD频率仅支持50或200 Hz')
    period_ns=1_000_000_000//frequency_hz
    return dict(frequency_hz=frequency_hz,period_s=period_ns/1e9,period_ns=period_ns,
        follow=frequency_hz==200,follow_name='高跟随' if frequency_hz==200 else '低跟随',
        late_ns=period_ns//2,min_gap_ns=period_ns//2,max_gap_ns=period_ns*18//10)
