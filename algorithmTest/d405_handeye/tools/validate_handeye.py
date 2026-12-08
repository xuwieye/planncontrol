"""Offline CLI for saved eye-in-hand calibration validation. No motion or camera streaming."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calib.handeye_validation import ValidationSettings, validate_session, export_report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result',required=True)
    parser.add_argument('--session',required=True)
    parser.add_argument('--independent',action='store_true')
    parser.add_argument('--confirm-static',action='store_true')
    parser.add_argument('--same-board',action='store_true',help='Board relative to Base and Base location unchanged')
    parser.add_argument('--anchors',type=int,default=3)
    parser.add_argument('--translation-mm',type=float,default=10)
    parser.add_argument('--rotation-deg',type=float,default=1.5)
    parser.add_argument('--rms-px',type=float,default=2)
    parser.add_argument('--redetect',action='store_true')
    parser.add_argument('--output',help='Explicit report JSON path; CSV is exported beside it')
    args=parser.parse_args()
    settings=ValidationSettings(mode='independent' if args.independent else 'consistency',
        translation_mm=args.translation_mm,rotation_deg=args.rotation_deg,pnp_rms_px=args.rms_px,
        anchor_count=args.anchors,use_training_board=args.same_board,
        board_static_confirmed=args.confirm_static,redetect=args.redetect)
    report=validate_session(args.result,args.session,settings)
    print('Verdict:',report['verdict'],'Evaluated:',report['evaluation_count'])
    print('Translation mm:',report['translation_mm'])
    print('Rotation deg:',report['rotation_deg'])
    for warning in report['warnings']:print('NOTE:',warning)
    if args.output:print('Export:',*[str(p) for p in export_report(report,args.output)])
    return 2 if report['verdict'] in ('FAIL','INCOMPLETE') else 0

if __name__=='__main__':raise SystemExit(main())
