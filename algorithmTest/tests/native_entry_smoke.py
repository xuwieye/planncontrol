"""Reproduce the screenshot using stored angles + OFFLINE SDK; all moves are mock calls."""
from pathlib import Path
import socket
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from Robotic_Arm.rm_robot_interface import RoboticArm
def forbidden(*a,**k):raise AssertionError('Native entry test must not connect or move real hardware')
socket.create_connection=forbidden
for name in ('rm_create_robot_arm','rm_movej','rm_movej_p','rm_movel','rm_set_arm_power'):
    setattr(RoboticArm,name,forbidden)
from cleanbot_hardware.runtime_entry import audit_entry
from cleanbot_hardware.client import load_program,RealManClient,HardwareConfig
from cleanbot_hardware.editor_program import digest
from test_api_speed_and_trace import SDK

path=Path(sys.argv[1]);program,sha=load_program(path)
before={p:digest(p) for p in path.parent.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
current=[24.02400016784668,138.84100341796875,-96.69999694824219,-115.41500091552734,
    78.66400146484375,12.670000076293945,97.19100189208984]
started=time.monotonic();report=audit_entry(program,path,sha,current)
assert report['passed'] and report['original_joint_targets_unchanged']
assert report['checked_states']>2 and not report['move_to_old_seed']
assert not report['physical_motion_sent'] and not report['opens_controller_connection']
sdk=SDK();sdk.q=current.copy();sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
sdk.rm_get_joint_max_speed=lambda:(0,[100]*7);sdk.rm_get_joint_max_acc=lambda:(0,[100]*7)
client=RealManClient(HardwareConfig(allow_motion=True,approved_program_sha256=sha,
    environment_profile='operator_verified_site',start_tolerance_deg=.15,target_tolerance_deg=.05,
    speed_percent=20,poll_s=.001))
client.arm=sdk;client.execute_program(path,confirm_hardware=True)
expected=[q for phase in program['phases'] for q in phase['waypoints_deg']]
assert [c[0] for c in sdk.calls]==expected and len(sdk.calls)==28
assert all(c[1]==20 for c in sdk.calls)
assert before=={p:digest(p) for p in before}
print('Screenshot start -> first target: OFFLINE official self/tool/ground + limits checked states=',report['checked_states'],
    'seed difference deg=',report['maximum_seed_difference_deg'],'elapsed_s=',round(time.monotonic()-started,3))
print('Original 28 targets exact order/API v=20, mock execution PASS; original bundle unchanged, NO hardware connection or real motion')
