"""Linear TCP speed of the planned CANFD commands, calculated offline."""
import numpy as np

from utils.transforms import pose_to_matrix

from .canfd_stream import samples_for
from .force_reference import reference_poses


def summarize(plan, model, tcp_mm_deg, cancel=None, *, samples=None):
    """Summarize consecutive reference samples from first target to last."""
    tcp_values = np.asarray(tcp_mm_deg, dtype=float)
    tcp = pose_to_matrix([*(tcp_values[:3] / 1000), *np.deg2rad(tcp_values[3:])])
    if samples is None:
        samples = samples_for(plan, cancel)
    first_tick = plan['knots'][int(plan['entry_joint_deg'] is not None)]['tick']
    period = plan['period_s']
    xyz = reference_poses(samples[first_tick:], model, tcp, cancel)[:, :3].astype(float)
    distances = 1000 * np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    duration = len(distances) * period
    length = float(distances.sum())
    peak = float(distances.max() / period) if duration else None
    return {
        'method': 'bound_urdf_tcp_reference_chords_per_send_period',
        'scope': 'first_trajectory_target_to_last_excludes_approach_and_holds',
        'distance_mm': length,
        'duration_s': duration,
        'mean_mm_s': length / duration if duration else None,
        'max_period_average_mm_s': peak,
        'sample_period_s': period,
        'frequency_hz': round(1 / period),
        'speed_percent': plan['speed_percent'],
        'interpolate_points': plan['interpolate_points'],
        'measured': False,
    }
