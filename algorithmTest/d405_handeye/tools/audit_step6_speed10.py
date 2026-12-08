"""Full-path offline model re-audit for the explicit10% request. No network."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from cleanbot_hardware.board_plan import GroundModel,densify
from cleanbot_hardware.client import load_program,RobotError
from Robotic_Arm.rm_robot_interface import (Algo,RoboticArm,rm_robot_arm_model_e,rm_force_type_e,rm_tool_sphere_t)


def no_network(*args,**kwargs):raise AssertionError('This audit cannot connect a controller')


def main():
    RoboticArm.rm_create_robot_arm=no_network
    data=ROOT/'motion_data';source,digest=load_program(data/'air_run_45.json')
    model=GroundModel(data/'model_bounds.json')
    algo=Algo(rm_robot_arm_model_e.RM_MODEL_RXR75II_E,rm_force_type_e.RM_MODEL_RM_ISF_E)
    import math
    for i,z in enumerate([.0435,.1305,.2175,.3045,.348]):
        sphere=rm_tool_sphere_t();sphere.radius=math.hypot(.0435,.012) if i<4 else .025;sphere.centrePoint[:]=[0,0,z]
        algo.rm_algo_set_tool_envelope(i,sphere)
    low=np.array([-173,-35,-173,-130,-173,-55,-35]);high=np.array([173,178,173,15,173,55,109])
    previous=np.array(source['expected_start_joint_deg']);minimum=999.;ground=99999.;body=99999.;count=0
    report={'passed':False,'source_program_sha256':digest,'motion_sent':False,'network_connected':False,
        'requested_command_speed_cap_percent':10,'self_and_tool_collision_checks':True,'floor_bounds_checks':True,
        'audit_step_deg':.15,'max_output_joint_step_deg':.5,'controller_handles_speed_planning':True,
        'dynamic_torque_force_or_load_validation':False,
        'limitation':'Offline geometric checks plus operator-requested10% commissioning cap; not a dynamics/force/contact-cleaning safety certification.',
        'created_utc':datetime.now(timezone.utc).isoformat(),'phases':[]}
    start=time.monotonic()
    try:
        for phase in source['phases']:
            rows=[previous]+[np.array(q) for q in phase['waypoints_deg']]
            if max(np.max(np.abs(b-a)) for a,b in zip(rows[:-1],rows[1:]))>.50001:
                raise RobotError('Unexpected source step')
            phase_count=0
            for q in densify(rows,.15):
                margin=float(np.minimum(q-low,high-q).min())
                if margin<3.2:raise RobotError('Joint margin below3.2deg')
                if algo.rm_algo_safety_robot_self_collision_detection(q.tolist())!=0:
                    # Preserve the rejection; diagnose, never reinterpret as a
                    # passed SDK-envelope check. Exact FCL is a separate audit.
                    report['rejected_joint_deg']=q.tolist()
                    for i in range(5):
                        empty=rm_tool_sphere_t();empty.radius=0;empty.centrePoint[:]=[0,0,0]
                        algo.rm_algo_set_tool_envelope(i,empty)
                    report['arm_only_result_at_rejected_sample']=algo.rm_algo_safety_robot_self_collision_detection(q.tolist())
                    head=rm_tool_sphere_t();head.radius=.025;head.centrePoint[:]=[0,0,.348]
                    algo.rm_algo_set_tool_envelope(4,head)
                    report['head_only_result_at_rejected_sample']=algo.rm_algo_safety_robot_self_collision_detection(q.tolist())
                    raise RobotError('Official self/tool collision: '+phase['name']+' sample'+str(phase_count))
                tool,arm,_=model.check(q)
                minimum=min(minimum,margin);ground=min(ground,tool);body=min(body,arm);count+=1;phase_count+=1
            report['phases'].append({'name':phase['name'],'audited_states':phase_count})
            previous=rows[-1];print('AUDITED',phase['name'],phase_count,flush=True)
        report.update(passed=True,checked_states=count,minimum_joint_margin_deg=minimum,
            minimum_tool_ground_clearance_mm=ground,minimum_arm_ground_clearance_mm=body,elapsed_s=time.monotonic()-start)
        # Diagnostic report only: never promotes a motion program's speed cap.
    except BaseException as error:report['error']=str(error);raise
    finally:(data/'speed10_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
