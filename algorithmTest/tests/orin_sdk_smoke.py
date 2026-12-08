"""Read existing model/config, exercise OFFLINE SDK FK/IK and legacy UI; prohibit network/motion."""
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import hashlib
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from PyQt5 import QtWidgets
from Robotic_Arm.rm_robot_interface import RoboticArm,Algo,rm_robot_arm_model_e,rm_force_type_e
def forbidden(*_a,**_kw):raise AssertionError('Offline smoke must not connect or move')
socket.create_connection=forbidden
for name in ('rm_create_robot_arm','rm_movej','rm_movej_p','rm_movel','rm_set_arm_power'):
    setattr(RoboticArm,name,forbidden)
from calib import reference_registration as r
from calib import trajectory_document as td
from calib.geometry_ik_audit import audit_geometry
from calib import ik_constraints as bounds
from cleanbot_hardware.board_settings import load
data_root=Path(sys.argv[1])
settings=load(data_root/'operator_settings.json')
source=json.loads((data_root/'air_run_45_keypoints.json').read_text())
q=source['expected_start_joint_deg']
algo=Algo(rm_robot_arm_model_e.RM_MODEL_RXR75II_E,rm_force_type_e.RM_MODEL_RM_ISF_E)
pose=algo.rm_algo_forward_kinematics(q)
matrix=r.transforms.pose_to_matrix(list(pose))
delta=settings['measured_base_xyyaw_mm_deg']
base=r.pose_mm_deg_to_matrix([delta[0],delta[1],0,0,0,delta[2]])
payload={'target_frame':'zero_tool_flange','base_frame':'current_robot_base','tcp_compensation_applied':True,
    'settings':{'tcp_pose':[0,0,.373,0,0,0]},
    'base_position_compensation':{'T_capture_base_from_current_base':base.tolist()},
    'segments':[{'segment':0,'poses':[{'T_base_from_flange':matrix.tolist()}]}]}
with tempfile.TemporaryDirectory() as temp:
    path=Path(temp)/'test_geometry.json';td.save_geometry(td.from_flange_payload(payload),path)
    report=audit_geometry(path,data_root,settings,q,Path(temp)/'audit.json')
    assert report['ik_points']==1,report
    assert report['controller_connected'] is False and report['hardware_authorized'] is False
    assert report['physical_motion_sent'] is False
    print('Official offline FK/IK + self/floor diagnostics:',report['ik_points'],'/1; candidates never authorized')
    # Exercise new persisted bounds using a known offline posture; never change live settings.
    doc=td.load_geometry_document(path);spec,_=bounds.spec_for(doc)
    spec['default']={'xyz_min_mm':[-1]*3,'xyz_max_mm':[1]*3,
        'rpy_min_deg':[-2]*3,'rpy_max_deg':[2]*3}
    doc.metadata['ik_constraints']=spec;bounded=td.save_geometry(doc,Path(temp)/'bounded_geometry.json')
    bounded_settings=dict(settings)
    bounded_settings['base_installation_pose_mm_deg']=source.get('base_installation_pose_mm_deg',[0,0,900,0,0,0])
    # A stale, hidden execution-page displacement must not be applied/compared again.
    bounded_settings['measured_base_xyyaw_mm_deg']=[1234,5678,42]
    bounded_report=audit_geometry(bounded,data_root,bounded_settings,q,Path(temp)/'bounded_audit.json',
        options={'budget':1,'multiple_seeds':True,'seed_source':'offline_smoke_reference_not_live_feedback'})
    assert bounded_report['ik_points']==1,bounded_report
    assert bounded_report['rows'][0]['offset_xyz_mm_rpy_deg']==[0]*6
    assert bounded_report['constraints']['default']==spec['default']
    assert bounded_report['physical_motion_sent'] is False and bounded_report['hardware_authorized'] is False
    assert bounded_report['rows'][0]['ik_calls']==1
    print('Official bounded IK + persisted per-axis ranges + seed + no duplicate Base transform: PASS')
    assert bounded_report['geometric_checks_passed'],bounded_report
    from cleanbot_hardware.editor_program import export
    from cleanbot_hardware.client import load_program
    exported=export(Path(temp)/'bounded_audit.json',data_root)
    imported,_=load_program(exported)
    assert imported['expected_start_joint_deg']==q and len(imported['phases'][0]['waypoints_deg'])==1
    assert imported['hardware_authorized'] is False
    print('Official offline all-pass IK -> bound portable joint bundle -> ⑦ loader: PASS; no motion/connection')
    from cleanbot_hardware.board_plan import plan
    from cleanbot_hardware.start_return import validate_return
    source_path=data_root/'air_run_45_keypoints.json'
    digest=hashlib.sha256(source_path.read_bytes()).hexdigest()
    request={'source_path':str(source_path),'source_sha256':digest,
        'return_speed_percent':75,'speed_limit_percent':5,'current_joint_deg':q,
        'flange_pose_m_rad':list(pose),'lower_joint_deg':[-179]*7,'upper_joint_deg':[179]*7,
        'base_installation_pose_mm_deg':source.get('base_installation_pose_mm_deg',[0,0,900,0,0,0]),
        'model_path':str(data_root/'model_bounds.json')}
    planned=plan(request,Path(temp))
    return_program,_=validate_return(Path(temp)/'return_to_start.json',source,digest,q,expected_speed_percent=75)
    assert planned['physical_motion_sent'] is False and planned['dynamics_validated'] is False
    assert return_program['api_command_speed_percent']==75
    assert 'max_speed_percent' not in return_program
    print('Official OFFLINE return-path geometry + selected API v=75 metadata: PASS; no dynamics approval/no hardware I/O')
diagnostic_temp=tempfile.TemporaryDirectory()
os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=diagnostic_temp.name
app=QtWidgets.QApplication([])
import config
config.ROOT_DIR=data_root.parent
from ui.panels.trajectory_panel import TrajectoryPanel
class Host(QtWidgets.QWidget):
    def _sync_trajectory_ownership(self):pass
    def log(self,*_):pass
host=Host();panel=TrajectoryPanel(host)
assert panel.service.program is None,'startup must not implicitly load a historical motion program'
panel.window.import_path(data_root/'air_run_45_keypoints.json')
assert panel.service.program is not None,'explicit legacy-file import is no longer compatible'
panel.compact.requested_speed.setValue(30)
panel.window.return_speed.setValue(75)
assert panel.service.config.speed_percent==30
assert panel.service.settings['return_speed_percent']==75
assert panel.window.speed.maximum()==100 and panel.window.return_speed.maximum()==100
assert panel.service.client is None and not panel.owns_controller
assert not hasattr(panel,'_poll')
assert panel.shutdown()
panel.close();host.close()
diagnostic_temp.cleanup()
print('Existing motion_data settings + reviewed program + execution UI compatibility: PASS; no controller connection')
