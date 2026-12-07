"""Offline captured-pose return at the new mounting yaw, without a controller."""
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from Robotic_Arm.rm_robot_interface import Algo,RoboticArm,rm_robot_arm_model_e,rm_force_type_e


def forbidden(*_args,**_kwargs):raise AssertionError('No physical controller connection permitted')


def main():
    RoboticArm.rm_create_robot_arm=forbidden
    from cleanbot_hardware.client import load_program,RobotError
    from cleanbot_hardware.board_plan import plan
    from cleanbot_hardware.start_return import validate_return
    data=ROOT/'motion_data';path=data/'air_run_45_yaw_minus90.json';program,digest=load_program(path)
    q=program['expected_start_joint_deg'].copy();q[0]+=.3
    algo=Algo(rm_robot_arm_model_e.RM_MODEL_RXR75II_E,rm_force_type_e.RM_MODEL_RM_ISF_E)
    request={'source_path':str(path),'source_sha256':digest,'current_joint_deg':q,
        'flange_pose_m_rad':algo.rm_algo_forward_kinematics(q),
        'lower_joint_deg':[-173,-35,-173,-130,-173,-55,-35],
        'upper_joint_deg':[173,178,173,15,173,55,109],
        'model_path':str(data/'model_bounds.json'),'return_speed_percent':3,'speed_limit_percent':20,
        'base_installation_pose_mm_deg':[0,0,900,0,0,-90]}
    with tempfile.TemporaryDirectory() as temp:
        output=Path(temp);result=plan(request,output)
        return_program,_=validate_return(output/'return_to_start.json',program,digest,q,expected_speed_percent=3)
        assert result['passed'] and result['base_installation_pose_mm_deg']==[0,0,900,0,0,-90]
        assert return_program['base_installation_pose_mm_deg']==[0,0,900,0,0,-90]
        # A changed mounting angle is not accepted as the same return plan.
        raw=json.loads((output/'return_to_start.json').read_text());raw['base_installation_pose_mm_deg'][-1]=0
        (output/'tampered.json').write_text(json.dumps(raw))
        try:validate_return(output/'tampered.json',program,digest,q,expected_speed_percent=3)
        except RobotError:pass
        else:raise AssertionError('Mounting mismatch was accepted')
    print(json.dumps({'passed':True,'physical_motion_sent':False,'controller_connected':False,
        'return_speed_percent':3,'installation_pose_mm_deg':[0,0,900,0,0,-90],
        'world_vs_sdk_base_frame_cross_check_passed':True,'changed_installation_refused':True}))


if __name__=='__main__':main()
