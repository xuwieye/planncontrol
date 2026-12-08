"""Native SDK against loopback JSON only; never connects to a real controller."""
import copy,json,socket,sys,tempfile,threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware import force_calibration as api
from Robotic_Arm.rm_robot_interface import RoboticArm,rm_thread_mode_e

INITIAL=dict(name='Clawcamer',pose=[0,0,176460,0,0,0],payload=532,position=[134567,-270123,106789])
packets=[];errors=[];tools={'Clawcamer':copy.deepcopy(INITIAL)};active=['Clawcamer']
listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1);listener.settimeout(15)
port=listener.getsockname()[1]


def reply(request):
    name=request['command']
    fixed={
        'get_arm_software_info':dict(command='arm_software_info',Product_version='RXR75II-6FB',
            algorithm_info=dict(version='1.6.0-09366f54'),
            ctrl_info=dict(version='V1.7.5',build_time='2026/09/01 17:00:25',commit_id='b570c1e'),
            plan_info=dict(version='V1.7.5',build_time='2026/09/01 17:00:43',commit_id='fac2e60'),
            dynamic_info=dict(model_version='2')),
        'get_arm_current_trajectory':dict(state='arm_current_trajectory',type='none',data=[0]*7),
        'get_realtime_push':dict(command='get_realtime_push',cycle=1,enable=False,force_coordinate=0,
            ip='127.0.0.1',port=8090,custom={}),
        'get_current_work_frame':dict(state='current_work_frame',frame_name='Base',pose=[0]*6),
        'get_install_pose':dict(state='install_pose',pose=[0]*3),
        'get_joint_min_pos':dict(state='joint_min_pos',min_pos=[-173000]*7),
        'get_joint_max_pos':dict(state='joint_max_pos',max_pos=[173000]*7),
        'get_joint_max_acc':dict(state='joint_max_acc',joint_acc=[100000]*7),
        'get_joint_max_speed':dict(state='joint_max_speed',joint_speed=[30000]*7),
        'get_DH_data':dict(command='get_DH_data',**{f'joint_{i}':[0]*4 for i in range(1,9)})}
    if name in fixed:return fixed[name]
    if name in ('get_current_tool_frame','get_tool_frame'):
        tool=tools[active[0] if name=='get_current_tool_frame' else request['tool_name']]
        return dict(state='current_tool_frame' if name=='get_current_tool_frame' else 'given_tool_frame',
            tool_name=tool['name'],pose=tool['pose'],payload=tool['payload'],position=tool['position'])
    if name in ('update_tool_frame','set_manual_tool_frame'):
        tools[request['tool_name']]=dict(name=request['tool_name'],pose=request['tool_pose'],
            payload=request['payload'],position=request['position'])
        return dict(command=name,**({'update_state':True} if name=='update_tool_frame' else {'manual_tool_frame':True}))
    if name=='set_change_tool_frame':
        active[0]=request['tool_name'];return dict(command=name,change_tool_frame=True)
    raise AssertionError('Unexpected SDK command to loopback: '+name)


def server():
    try:
        with listener.accept()[0] as connection:
            connection.settimeout(10);pending=b''
            while True:
                block=connection.recv(8192)
                if not block:break
                pending+=block
                while b'\n' in pending:
                    line,pending=pending.split(b'\n',1)
                    if not line.strip():continue
                    request=json.loads(line);packets.append(request)
                    connection.sendall((json.dumps(reply(request),separators=(',',':'))+'\r\n').encode())
    except Exception as error:errors.append(repr(error))
    finally:listener.close()


worker=threading.Thread(target=server,daemon=True);worker.start()
arm=RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E);arm.rm_set_timeout(1000)
handle=arm.rm_create_robot_arm('127.0.0.1',port)
assert handle.id>=0,('Loopback SDK handshake failed',packets,errors)
client=SimpleNamespace(lock=threading.RLock(),require=lambda:arm)


def context(_):
    ret,tool=arm.rm_get_current_tool_frame();api.check(ret,'loopback current tool')
    return dict(robot_info=dict(arm_model='RXR75II',force_type='6FB'),ip='127.0.0.1',port=port,
        tool_frame=tool,work_frame=dict(name='Base',pose=[0.]*6))


try:
    with tempfile.TemporaryDirectory(prefix='tool_sdk_units_') as folder,\
        patch.object(api,'idle'),patch.object(api,'read_context',side_effect=context),\
        patch.object(api,'read_sample',return_value={'loopback_only':True}):
        # This pair exposes both the 1000x endpoint inconsistency and rounding.
        code,current=arm.rm_get_current_tool_frame();assert code==0
        code,named=arm.rm_get_given_tool_frame('Clawcamer');assert code==0
        assert current['x']==134.567 and named['x']==.135,(current,named)
        selected=api.read_controller_tool(client,folder,name='Clawcamer')
        assert selected['com_mm']==[134.567,-270.123,106.789],selected
        requested=[12.345,-27.891,106.123]
        update=api.configure_tool(client,folder,name='Clawcamer',tcp_mm_deg=[0,0,176.46,0,0,0],
            mass_kg=.532,com_mm=requested,overwrite=True)
        assert update['tool_write_verified']
        for key,wanted in zip(api.TOOL_COM_FIELDS,requested):assert abs(update['readback'][key]-wanted)<.0011
        wire=next(p for p in packets if p['command']=='update_tool_frame')
        assert all(abs(a-b)<=1 for a,b in zip(wire['position'],[12345,-27891,106123])),wire
        # Exercise native create separately against the same loopback table.
        tools['NewTool']=copy.deepcopy(INITIAL);tools['NewTool']['name']='NewTool'
        original=arm.rm_get_given_tool_frame
        def absent(name):return (1,{}) if name=='NewTool' else original(name)
        with patch.object(arm,'rm_get_given_tool_frame',side_effect=absent):
            create=api.configure_tool(client,folder,name='NewTool',tcp_mm_deg=[0,0,200,0,0,0],
                mass_kg=.4,com_mm=[1,-2,3])
        assert create['tool_write_verified'];assert create['readback']['x']==1.
        wire_create=next(p for p in packets if p['command']=='set_manual_tool_frame')
        assert all(abs(a-b)<=1 for a,b in zip(wire_create['position'],[1000,-2000,3000])),wire_create
finally:
    arm.rm_delete_robot_arm();worker.join(5)
assert not errors,errors
assert not worker.is_alive()
print(json.dumps(dict(passed=True,native_sdk_loopback=True,source_com_current_mm=current,
    source_com_named_m=named,verified_update_wire=wire,verified_create_wire=wire_create,
    canonical_readback_mm=update['readback'],real_controller_connections=0,motion_commands_sent=0),ensure_ascii=False))
