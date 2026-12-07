"""Format recorded force-control diagnostics without I/O, callbacks or devices."""
from datetime import datetime,timezone
import math
import numbers

import numpy as np
from scipy.spatial.transform import Rotation


def _number(value):
    if isinstance(value,bool) or not isinstance(value,numbers.Real):return None
    value=float(value)
    return value if math.isfinite(value) else None


def _vector(value,count):
    if isinstance(value,(str,bytes,dict)):return None
    try:values=list(value)
    except TypeError:return None
    if len(values)!=count:return None
    result=[_number(v) for v in values]
    return result if all(v is not None for v in result) else None


def debug_fields(*,state,joint_reference,reference_pose,target_force_z,contact,
                 trajectory_index,force_control_enabled,now,stop_reason=None,execution_phase=None):
    """Use signed physical tool-Z force; unknown feedback values remain ``None``.

    ``now`` and the feedback receipt stamp are host monotonic seconds. The UTC
    timestamp describes this diagnostic formatting event, not a sensor clock.
    Reference/feedback inputs are copied and never modified.
    """
    state=state if isinstance(state,dict) else {}
    contact=contact if isinstance(contact,dict) else {}
    force=state.get('force')
    force=force if isinstance(force,dict) else {}
    wrench=_vector(force.get('tool_zero_force_data'),6)
    measured=wrench[2] if wrench is not None else None
    target=_number(target_force_z)
    actual=_vector(state.get('pose'),6);reference=_vector(reference_pose,6)
    position_error=None;orientation_error=None
    if actual is not None and reference is not None:
        position_error=float(np.linalg.norm(np.asarray(actual[:3])-reference[:3])*1000.)
        orientation_error=float(np.rad2deg((Rotation.from_euler('xyz',reference[3:]).inv()*
            Rotation.from_euler('xyz',actual[3:])).magnitude()))
    stamp=_number(state.get('_feedback_monotonic'));current=_number(now)
    age=max(0.,current-stamp)*1000. if stamp is not None and current is not None else None
    lost=_number(contact.get('lost_for_s'))
    detected=contact.get('contact_present')
    phase=execution_phase if execution_phase is not None else contact.get('stage')
    return dict(timestamp=datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z'),
        execution_phase=phase,trajectory_index=int(trajectory_index)
            if isinstance(trajectory_index,numbers.Integral) and not isinstance(trajectory_index,bool) else None,
        force_control_enabled=force_control_enabled if type(force_control_enabled) is bool else None,
        target_force_z=target,measured_force_z=measured,
        force_error_z=target-measured if target is not None and measured is not None else None,
        contact_detected=detected if type(detected) is bool else None,
        contact_lost_duration_ms=max(0.,lost)*1000. if lost is not None else None,
        tcp_position_error_mm=position_error,tcp_orientation_error_deg=orientation_error,
        force_feedback_age_ms=age,joint_reference=_vector(joint_reference,7),
        joint_feedback=_vector(state.get('joint'),7),force_control_stop_reason=stop_reason)
