"""CLI commands never default to movement and never implicitly power the arm."""
import argparse
import json
from pathlib import Path
import sys
from .client import HardwareConfig,RealManClient,RobotError,load_program

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('state',help='Read model, joints, active TCP/work frame and power only')
    ik=commands.add_parser('ik',help='Calculate IK without moving, using Base + zero flange frame')
    ik.add_argument('--pose',nargs=6,type=float,required=True,metavar=('X_M','Y_M','Z_M','RX_RAD','RY_RAD','RZ_RAD'))
    ik.add_argument('--seed-deg',nargs=7,type=float)
    pre=commands.add_parser('precheck',help='Check a reviewed hardware joint program; no movement')
    pre.add_argument('program',type=Path)
    execute=commands.add_parser('execute',help='Motion ONLY for a separate reviewed hardware program')
    execute.add_argument('program',type=Path)
    execute.add_argument('--confirm',choices=['RUN_REAL_HARDWARE'],required=True)
    commands.add_parser('stop',help='Software controlled stop, NOT a hardware emergency stop')
    args=parser.parse_args(argv)
    try:
        config=HardwareConfig.load(args.config) if args.config else HardwareConfig()
        if args.command in ['precheck','execute']:
            program,digest=load_program(args.program)  # Refuse unsafe files before connecting.
            if args.command=='execute' and not config.allow_motion:raise RobotError('allow_motion=false: no connection or motion was made')
        with RealManClient(config) as client:
            if args.command=='state':result=client.snapshot()
            elif args.command=='ik':result={'joint_deg':client.inverse_kinematics(args.pose,args.seed_deg),'moved':False}
            elif args.command=='precheck':
                client.preflight(program,digest);result={'precheck_ok':True,'moved':False,'sha256':digest}
            elif args.command=='stop':client.stop();result={'controlled_stop_sent':True,'power_changed':False}
            else:
                client.execute_program(args.program,confirm_hardware=True,
                    on_point=lambda phase,index,_:print(json.dumps({'phase':phase,'point':index,'reached':True}),flush=True))
                result={'completed':True}
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    except (RobotError,OSError,ValueError,ImportError) as error:
        print(f'ERROR: {error}',file=sys.stderr);return 2
    except KeyboardInterrupt:
        print('Interrupted. If a motion was active, the adapter attempted a software stop; verify the pendant.',file=sys.stderr)
        return 130
if __name__=='__main__':raise SystemExit(main())
