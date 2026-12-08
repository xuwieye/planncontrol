"""Board GUI service: exclusive ownership and offline local start-path audit."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import replace

from .client import RobotError,RealManClient,load_program
from .gui_service import GuiService
from .start_return import validate_return
from . import board_settings


class BoardService(GuiService):
    def __init__(self,config,data_root,can_acquire,client_factory=RealManClient):
        self.data_root=Path(data_root);self.can_acquire=can_acquire
        self.settings=board_settings.load(self.data_root/'operator_settings.json')
        config=replace(config,speed_percent=self.settings['program_speed_percent'],operator_airrun_speed_enabled=False,
            expected_tcp_mm_deg=self.settings['tool_tcp_mm_deg'],expected_tool_geometry_mm=self.settings['tool_geometry_mm'],
            measured_base_xyyaw_mm_deg=self.settings['measured_base_xyyaw_mm_deg'])
        super().__init__(config,client_factory=client_factory,start_planner=self._local_return)

    def apply_settings(self,values,persist=False):
        with self.guard:
            self._idle();values=board_settings.validate(values)
            if self.program is not None:
                values=dict(values,tool_tcp_mm_deg=self.program['tool_tcp_mm_deg'],tool_geometry_mm=self.program['tool_geometry_mm'],
                    base_installation_pose_mm_deg=self.program.get('base_installation_pose_mm_deg',[0,0,900,0,0,0]))
            config=replace(self.config,speed_percent=values['program_speed_percent'],
                expected_tcp_mm_deg=values['tool_tcp_mm_deg'],expected_tool_geometry_mm=values['tool_geometry_mm'],
                measured_base_xyyaw_mm_deg=values['measured_base_xyyaw_mm_deg'],allow_motion=False)
            config.validate()
            if values!=self.settings or config!=self.config:self.invalidate()
            self.settings=values;self.config=config
            if self.client is not None:self.client.config=config
            if persist:board_settings.save(self.data_root/'operator_settings.json',values)

    def _geometry_matches(self):
        if self.program is None:return
        # No editable second world/Base/TCP configuration here. Evidence is revalidated
        # by _fresh/load_program; geometry is sourced once from the imported program.

    def import_program(self,path):
        summary=super().import_program(path)
        self.apply_settings(self.settings)
        profile=self.program.get('environment_profile','scanned_environment')
        self.config=replace(self.config,environment_profile=profile)
        if self.client is not None:self.client.config=self.config
        return summary

    def configured_preview(self):
        from . import configured_trajectory as ct
        return ct.preview(self.data_root,self.settings)

    def configured_program(self,operator=False):
        from . import configured_trajectory as ct
        return ct.matching_program(self.data_root,self.settings,operator)

    def regenerate_configured(self):
        """Pose export/IK only. Never acquires or commands a robot connection."""
        from . import configured_trajectory as ct
        with self.guard:
            self._idle();self.busy=True;self.invalidate();self.run_cancel=threading.Event()
            values=board_settings.validate(self.settings)
        try:
            preview=ct.preview(self.data_root,values)
            runs=self.data_root/'generated';runs.mkdir(exist_ok=True)
            output=Path(tempfile.mkdtemp(prefix=time.strftime('%Y%m%d_%H%M%S_'),dir=runs))
            preview_path=ct.export(output,preview)
            selected=ct.matching_program(self.data_root,values,operator=values['program_speed_percent']>5)
            if selected:
                program,digest=load_program(selected)
                if program['base_xyyaw_mm_deg']!=values['measured_base_xyyaw_mm_deg']:
                    raise RobotError('配置对应程序站位不匹配')
                if program.get('base_installation_pose_mm_deg',[0,0,900,0,0,0])!=values['base_installation_pose_mm_deg']:
                    raise RobotError('配置对应程序安装位姿不匹配')
                if program['tool_tcp_mm_deg']!=values['tool_tcp_mm_deg'] or program['tool_geometry_mm']!=values['tool_geometry_mm']:
                    raise RobotError('配置对应程序工具不匹配')
                for desired,actual in zip(preview['targets'],program['original_targets']):
                    if max(abs(a-b) for a,b in zip(desired['tcp_base_m'],actual['tcp_base_m']))>1e-6:
                        raise RobotError('配置对应程序没有保留本次补偿后的接触点')
                result={'poses':45,'ik_points':45,'matched_reviewed_program':str(selected),
                    'program_sha256':digest,'geometry_export':str(preview_path),
                    'actual_ik_flange_export':str(ct.export_ik(output,program,self.data_root/'physical_model.urdf',digest)),
                    'physical_motion_sent':False,'reused_matching_bound_ik_review':True}
            else:
                request={'preview_path':str(preview_path),'model_path':str(self.data_root/'model_bounds.json'),
                    'physical_urdf':str(self.data_root/'physical_model.urdf'),
                    'seed_program':str(self.data_root/'air_run_45_keypoints.json')}
                (output/'request.json').write_text(json.dumps(request,indent=2),encoding='utf-8')
                with (output/'ik.log').open('w',encoding='utf-8') as log:
                    process=subprocess.Popen([sys.executable,'-m','cleanbot_hardware.configured_ik','--request',str(output/'request.json')],
                        cwd=str(Path(__file__).resolve().parents[1]),stdout=log,stderr=subprocess.STDOUT)
                    try:
                        deadline=time.monotonic()+600
                        while process.poll() is None:
                            if self.run_cancel.wait(.1):raise RobotError('重算已取消，未下发运动')
                            if time.monotonic()>deadline:raise RobotError('离线逆解超过600s，未下发运动')
                        if process.returncode:
                            raise RobotError('配置后位姿已导出，离线逆解失败：'+(output/'ik.log').read_text(encoding='utf-8',errors='replace')[-1200:])
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            try:process.wait(timeout=3)
                            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=2)
                result=json.loads((output/'ik_report.json').read_text(encoding='utf-8'))
                result.update(geometry_export=str(preview_path),matched_reviewed_program=None,
                    note='坐标和IK已更新；新候选仍需完整FCL/现场检查，不自动授权执行')
            if self.run_cancel.is_set():raise RobotError('重算已取消，未运动')
            (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            return result
        finally:
            with self.guard:self.busy=False

    def configure(self,**kwargs):
        values=dict(self.settings,program_speed_percent=kwargs['speed_percent'],
                    measured_base_xyyaw_mm_deg=kwargs['base_xyyaw_mm_deg'])
        self.apply_settings(values)
        # Pending full-program requests must not accidentally raise the
        # separate, checked return-to-start movement's configured speed.
        kwargs['speed_percent']=self.config.speed_percent
        return super().configure(**kwargs)

    def _trajectory_speed_matches(self):
        requested=self.settings['program_speed_percent']
        if type(requested) is not int or not 1<=requested<=100:
            raise RobotError('API轨迹速度必须为1～100%的整数')
        if self.config.speed_percent!=requested:
            raise RobotError(f'页面轨迹速度{requested}%尚未应用，客户端为{self.config.speed_percent}%；不会按不同速度静默执行')

    def set_operator_speed_enabled(self,enabled):
        if type(enabled) is not bool:raise RobotError('Expected boolean session opt-in')
        with self.guard:
            self._idle()
            cfg=replace(self.config,operator_airrun_speed_enabled=enabled,allow_motion=False)
            if cfg!=self.config:self.invalidate()
            self.config=cfg
            if self.client is not None:self.client.config=cfg

    def precheck(self):
        self._geometry_matches();self._trajectory_speed_matches();return super().precheck()

    def plan_start_return(self):
        self._geometry_matches()
        client=self.require()
        client.config=replace(self.config,speed_percent=self.settings['return_speed_percent'],
                              operator_airrun_speed_enabled=False)
        try:return super().plan_start_return()
        finally:client.config=self.config

    def _return_config(self,digest,allow_motion=False):
        return replace(super()._return_config(digest,allow_motion),speed_percent=self.settings['return_speed_percent'],
                       operator_airrun_speed_enabled=False)

    def _validate_start_return(self,path,source,digest,captured):
        return validate_return(path,source,digest,captured,expected_speed_percent=self.settings['return_speed_percent'])

    def connect(self):
        reason=self.can_acquire()
        if reason:raise RobotError(reason)
        return super().connect()

    def _journal_run(self,kind,operation,kwargs):
        runs=self.data_root/'runs';runs.mkdir(parents=True,exist_ok=True)
        path=runs/(kind+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]+'.jsonl')
        callback=kwargs.get('on_point')
        client=self.client;previous_feedback=getattr(client,'motion_feedback',None) if client is not None else None
        previous_entry=getattr(client,'entry_audit_feedback',None) if client is not None else None
        with path.open('x',encoding='utf-8') as stream:
            def record(event,**values):
                stream.write(json.dumps(dict(event=event,unix_time=time.time(),**values),ensure_ascii=False)+'\n');stream.flush()
            def on_point(phase,index,state):
                record('controller_feedback_reached',phase=phase,index=index,state=state)
                if callback:callback(phase,index,state)
            def moving(state):
                record('controller_feedback_progress',state=state)
                if previous_feedback:previous_feedback(state)
            def entry(data):
                record('current_to_first_entry_check',details=data)
                if previous_entry:previous_entry(data)
            if client is not None:client.motion_feedback=moving;client.entry_audit_feedback=entry
            phase_index=self.execution_phase_index if kind=='selected_phase' else None
            record('operator_requested_run',kind=kind,ip=self.config.ip,port=self.config.port,
                   phase_index=phase_index,
                   phase_name=self.program['phases'][phase_index]['name'] if phase_index is not None else None,
                   execution_mode=self.config.execution_mode,
                   requested_blend_percent=self.config.blend_percent,
                   effective_blend_percent=self.config.blend_percent if self.config.execution_mode in ('connected_exact','controller_program') else 0,
                   lookahead_requested_s=self.config.lookahead_s,
                   lookahead_kind=('entire_controller_program' if self.config.execution_mode=='controller_program' else
                       'host_estimated_batch_duration; not controller lookahead time or per-point duration'),
                   program_sha256=self.digest,operator_settings=self.settings,
                   note='Controller feedback is not independent confirmation of physical motion')
            try:
                result=operation(**dict(kwargs,on_point=on_point))
                record('completed',result=result,execution_summary=getattr(client,'last_connected_summary',None))
                return result
            except BaseException as error:
                record('failed_or_stopped',error=str(error),execution_summary=getattr(client,'last_connected_summary',None))
                raise
            finally:
                if client is not None:client.motion_feedback=previous_feedback;client.entry_audit_feedback=previous_entry

    def execute(self,**kwargs):
        self._geometry_matches();self._trajectory_speed_matches()
        kind='full_program' if self.execution_phase_index is None else 'selected_phase'
        return self._journal_run(kind,super().execute,kwargs)

    def execute_start_return(self,**kwargs):
        self._geometry_matches()
        return self._journal_run('return_to_start',super().execute_start_return,kwargs)

    def _local_return(self,source_path,captured,cancel):
        manifest=json.loads((self.data_root/'planner_manifest.json').read_text(encoding='utf-8'))
        root=self.data_root.parent.resolve()
        for name,expected in manifest.items():
            item=(root/name).resolve()
            if not item.is_relative_to(root) or hashlib.sha256(item.read_bytes()).hexdigest()!=expected:
                raise RobotError('板端模型/规划器校验失败：'+name)
        source,digest=self._fresh();client=self.require()
        client.planning_state(source,digest)
        snapshot=client.snapshot();low,high=client.limits()
        if max(abs(a-b) for a,b in zip(snapshot['state']['joint'],captured))>.05:
            raise RobotError('采集规划起点时关节仍在变化，请停稳后重新规划')
        runs=self.data_root/'runs';runs.mkdir(parents=True,exist_ok=True)
        output=Path(tempfile.mkdtemp(prefix='return_',dir=runs))
        request={'source_path':str(source_path),'source_sha256':digest,
            'current_joint_deg':captured,'flange_pose_m_rad':snapshot['state']['pose'],
            'return_speed_percent':self.settings['return_speed_percent'],
            'speed_limit_percent':self.settings['speed_limit_percent'],
            'base_installation_pose_mm_deg':self.settings['base_installation_pose_mm_deg'],
            'lower_joint_deg':low,'upper_joint_deg':high,'model_path':str(self.data_root/'model_bounds.json')}
        (output/'request.json').write_text(json.dumps(request,indent=2),encoding='utf-8')
        with (output/'planner.log').open('w',encoding='utf-8') as stream:
            proc=subprocess.Popen([sys.executable,'-m','cleanbot_hardware.board_plan','--request',str(output/'request.json')],
                cwd=str(root),stdout=stream,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+120
                while proc.poll() is None:
                    if cancel.wait(.1):raise RobotError('板端回起点规划已取消；未运动')
                    if time.monotonic()>deadline:raise RobotError('板端回起点检查超时；未运动')
                if proc.returncode:
                    detail=(output/'planner.log').read_text(encoding='utf-8',errors='replace')[-1400:]
                    raise RobotError('板端回起点检查失败；不强制直连MoveJ。\n'+detail)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=4)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=2)
        path=output/'return_to_start.json';self._validate_start_return(path,source,digest,captured)
        return path
