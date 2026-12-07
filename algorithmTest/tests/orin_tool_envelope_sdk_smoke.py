"""Real official OFFLINE Algo, custom TCP/body, portable bundle and entry. No IO."""
import copy,json,sys,tempfile,socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from scipy.spatial.transform import Rotation
from Robotic_Arm.rm_robot_interface import RoboticArm

def forbidden(*a,**kw):raise AssertionError('Tool geometry test cannot connect to a device or move')
socket.create_connection=forbidden
for name in ('rm_create_robot_arm','rm_movej','rm_movej_p','rm_movel','rm_set_arm_power'):
    setattr(RoboticArm,name,forbidden)
from calib import trajectory_document as td
from calib.geometry_ik_audit import audit_geometry,OfficialBackend
from cleanbot_hardware.editor_program import export
from cleanbot_hardware.client import load_program
from cleanbot_hardware.runtime_entry import audit_entry
from test_tool_envelope_binding import customize

with tempfile.TemporaryDirectory() as temp:
    for index,tool in enumerate((dict(shaft_diameter=20.,head_diameter=50.,total_length=373.),
            dict(shaft_diameter=20.,head_diameter=50.,total_length=176.46),
            dict(shaft_diameter=12.,head_diameter=38.,total_length=220.))):
        root=Path(temp)/str(index);root.mkdir();models,_,synthetic,doc=customize(root,tool)
        settings=synthetic['settings'];seed=synthetic['seed_joint_deg'];source=root/'nominal_geometry.json';output=root/'official_ik_report.json'
        report=audit_geometry(source,models,settings,seed,output,options={'budget':1,'multiple_seeds':False,'check_ground':True})
        assert report['geometric_checks_passed'],json.dumps(report['failures'],ensure_ascii=False)
        assert report['ik_points']==2 and report['tool_envelope']['tool_geometry_mm']==tool
        assert not report['controller_connected'] and not report['physical_motion_sent']
        target=export(output,models);program,sha=load_program(target)
        assert program['tool_tcp_mm_deg'][2]==176.46 and program['tool_geometry_mm']==tool
        q=np.asarray(report['rows'][0]['joint_deg']);current=q+np.array([.05,0,0,0,0,0,0])
        entry=audit_entry(program,target,sha,current.tolist())
        assert entry['passed'] and not entry['physical_motion_sent']
        # Installed spheres are flange-relative even for a shifted/rotated TCP.
        backend=OfficialBackend(models,settings,check_ground=False)
        assert backend.tool_envelope==report['tool_envelope']
        for sphere in backend.tool_envelope['spheres']:assert sphere['centre_flange_m'][:2]==[0,0]
        print('OFFLINE official IK/FK, body',tool,'TCP',settings['tool_tcp_mm_deg'],'2/2, bundle + actual-to-first entry: PASS')
print('No controller connection, calibration writes or physical motion: PASS')
