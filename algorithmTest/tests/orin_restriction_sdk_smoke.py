"""Real offline Algo + URDF restrictions, no controller handle or movement."""
import copy
from pathlib import Path
import socket
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))


def forbidden(*args,**kwargs):raise AssertionError('Offline restriction test cannot connect to a device')
socket.create_connection=forbidden
from Robotic_Arm.rm_robot_interface import RoboticArm
RoboticArm.rm_create_robot_arm=forbidden
from calib.geometry_ik_audit import OfficialBackend
from cleanbot_hardware.board_settings import DEFAULTS
from cleanbot_hardware.restriction_points import empty_config,RestrictionCollisionError
import numpy as np

models=Path(sys.argv[1]);settings=copy.deepcopy(DEFAULTS)
q=np.asarray([14.133,86.528,-105.692,-88.331,92.416,-12.851,87.489])
config=empty_config();config.update(enabled=True,points=[{
    'id':'sdk-far','label':'offline synthetic','center_mm':[10000.,10000.,10000.],
    'radius_mm':25.,'enabled':True}])
backend=OfficialBackend(models,settings,check_ground=False,restriction_config=config)
backend.check_state(q);backend.check_edge(q,q+np.asarray([.2,0,0,0,0,0,0]))
assert backend.restrictions.summary()['enabled_point_count']==1
collision=copy.deepcopy(config);collision['points'][0].update(id='sdk-base',center_mm=[0.,0.,0.])
backend=OfficialBackend(models,settings,check_ground=False,restriction_config=collision)
try:backend.check_state(q)
except RestrictionCollisionError as error:
    assert error.detail['point_id']=='sdk-base'
    assert 'base' in error.detail['link']
else:raise AssertionError('Offline SDK/URDF state must reject base sphere')
backend=OfficialBackend(models,settings,check_ground=False)
backend.check_state(q)
assert backend.restrictions.summary()['enabled_point_count']==0
print('Real OFFLINE Algo + URDF restriction integration: far/edge pass, base collision rejected, legacy empty pass; no robot handle: PASS')
