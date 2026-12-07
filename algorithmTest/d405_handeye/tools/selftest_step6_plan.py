"""Offline SDK model smoke test using a previously captured pose. No network."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from Robotic_Arm.rm_robot_interface import RoboticArm


def forbidden(*args,**kwargs):raise AssertionError('No real handle in offline model test')


def main():
    RoboticArm.rm_create_robot_arm=forbidden
    from cleanbot_hardware.board_plan import plan
    from cleanbot_hardware.client import load_program,RobotError
    from cleanbot_hardware.start_return import validate_return
    path=ROOT/'motion_data/air_run_45.json';source,digest=load_program(path)
    q=[15.809,83.803,-104.496,-87.477,91.575,-11.986,85.877]
    request={'source_path':str(path),'source_sha256':digest,'current_joint_deg':q,
        'flange_pose_m_rad':[-.32432,-.020766,.39781,-3.128,-.012,-2.91],
        'lower_joint_deg':[-173,-35,-173,-130,-173,-55,-35],
        'upper_joint_deg':[173,178,173,15,173,55,109],
        'model_path':str(ROOT/'motion_data/model_bounds.json'),
        'return_speed_percent':3,'speed_limit_percent':10}
    output=ROOT/'motion_data/offline_model_selftest';output.mkdir(exist_ok=True)
    result=plan(request,output)
    program,sha=validate_return(output/'return_to_start.json',source,digest,q,expected_speed_percent=3)
    assert result['passed'] and result['minimum_arm_ground_clearance_mm']>=50
    assert program['phases'][-1]['waypoints_deg'][-1]==source['expected_start_joint_deg']
    assert program['max_speed_percent']==3 and result['return_speed_percent']==3
    # A false live-frame mapping must be refused, not silently compensated.
    request['flange_pose_m_rad'][2]+=.9
    try:plan(request,output)
    except RobotError:pass
    else:raise AssertionError('Incorrect Base/pose mapping was accepted')
    # The new sparse SOURCE must still produce a separate audited DENSE
    # recovery, never inherit the sparse profile/proof for a different path.
    path2=ROOT/'motion_data/air_run_45_keypoints.json';source2,digest2=load_program(path2)
    request.update(source_path=str(path2),source_sha256=digest2)
    request['flange_pose_m_rad'][2]-=.9
    output2=ROOT/'motion_data/offline_keypoint_return_selftest';output2.mkdir(exist_ok=True)
    result2=plan(request,output2)
    return2,_=validate_return(output2/'return_to_start.json',source2,digest2,q,expected_speed_percent=3)
    assert result2['passed'] and 'execution_profile' not in return2 and 'keypoint_review' not in return2
    path3=ROOT/'motion_data/air_run_45_keypoints_operator20.json';source3,digest3=load_program(path3)
    request.update(source_path=str(path3),source_sha256=digest3)
    output3=ROOT/'motion_data/offline_operator20_return_selftest';output3.mkdir(exist_ok=True)
    result3=plan(request,output3)
    return3,_=validate_return(output3/'return_to_start.json',source3,digest3,q,expected_speed_percent=3)
    assert result3['passed'] and 'operator_speed_policy' not in return3 and 'execution_profile' not in return3
    (ROOT/'step6_model_selftest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({key:result[key] for key in ['passed','checker','method','checked_states',
        'minimum_joint_margin_deg','minimum_tool_ground_clearance_mm','minimum_arm_ground_clearance_mm']}),flush=True)
    print('KEYPOINT SOURCE -> SEPARATE DENSE RETURN VERIFIED',result2['checked_states'],flush=True)


if __name__=='__main__':main()
