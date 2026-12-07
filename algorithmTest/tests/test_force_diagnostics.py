"""Cached force details in main logs; no getters, sockets or motion APIs."""
import copy,json,os,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware import execution_diagnostics as diagnostics


class Field:
    def __init__(self,value):self.val=value
    def value(self):return self.val
    def text(self):return self.val
    def isChecked(self):return bool(self.val)


class Tests(unittest.TestCase):
    def setUp(self):
        self.client=N(last_force_summary=None,
            require=Mock(side_effect=AssertionError('diagnostics cannot require device')),
            verified_feedback=Mock(side_effect=AssertionError('diagnostics cannot read device')),
            healthy_powered=Mock(side_effect=AssertionError('diagnostics cannot read device')))
        self.service=N(program={'schema':'cleanbot.editor_joint_program.v1'},path=Path('/fixture/program.json'),
            digest='a'*64,client=self.client,busy=False,prechecked=True,start_return=None,
            settings={},config=N(ip='192.0.2.20',port=8080,expected_model='RXR75II',speed_percent=20),
            _geometry_matches=lambda:None,_trajectory_speed_matches=lambda:None)
        self.window=N(service=self.service,normal_busy=False,path=Field('/fixture/program.json'),
            speed=Field(20),return_speed=Field(1),compact=N(requested_speed=Field(20)),
            station_confirm=Field(True),air_confirm=Field(False),identity_confirm=Field(True),confirm=Field(True))
        self.debug=dict(timestamp='2026-11-23T06:00:00.123Z',execution_phase='stopped',trajectory_index=0,
            force_control_enabled=False,target_force_z=5.,measured_force_z=-.7,force_error_z=5.7,
            contact_detected=False,contact_lost_duration_ms=0.,tcp_position_error_mm=5.2,
            tcp_orientation_error_deg=.4,force_feedback_age_ms=.1,joint_reference=[0.]*7,
            joint_feedback=[1.]*7,force_control_stop_reason='contact_not_established')
        self.summary=dict(debug=self.debug,last_debug_fields=dict(self.debug,execution_phase='establishing_contact'),
            report_path='/fixture/force_stream_runs/run/result.json',stage_timings_s={'reference_generation':3.2},
            start_comparisons=[dict(source='最新SDK',maximum_joint_delta_deg=.02)],
            prestart_state_check=dict(raw_status='stop',joint_speed_deg_s=[0.]*7,
                maximum_joint_speed_deg_s=0.,maximum_allowed_joint_speed_deg_s=.5,
                accepted_statuses=['idle','stop'],joint_comparison_passed=True,
                passed=True,reason='状态允许、速度停稳且关节首帧比较通过'))
        self.entry_summary=dict(stage_timings_s={'full_program_validation':2.3,'selected_start_fk':.001},
            full_program_validation_count=1,selected_start_fk_count=1,
            validation_policy='once_per_request_then_bound_file_hash_checks',
            preparation_before_move_s=3.1,report_path='/fixture/force_entry_runs/current/summary.json')

    def build(self,event='OPERATION_FAILED',action='真实力控擦拭'):
        return diagnostics.build_record(self.window,event,action,reason='fixture failure',dispatch='worker_unknown')

    def test_context_prefers_stopped_debug_and_copies_cached_summary(self):
        self.client.last_force_summary=self.summary
        context=diagnostics.context(self.window)
        self.assertEqual(context['force_control_debug'],self.debug)
        self.assertEqual(context['force_control_debug']['execution_phase'],'stopped')
        self.assertEqual(context['force_report_path'],self.summary['report_path'])
        self.assertEqual(context['force_stage_timings_s'],self.summary['stage_timings_s'])
        self.assertEqual(context['force_start_comparisons'],self.summary['start_comparisons'])
        self.assertEqual(context['force_prestart_state_check'],self.summary['prestart_state_check'])
        context['force_control_debug']['joint_feedback'][0]=99.
        self.assertEqual(self.debug['joint_feedback'][0],1.)

    def test_effective_force_contract_is_cached_copied_and_not_inherited_if_not_dispatched(self):
        self.summary.update(effective_sdk_parameters={'control_mode':[3,3,4,3,3,3]},
            contact_acceptance_policy='force_window',target_force_verified=False,
            speed_percent=37,speed_application='joint_time_plan',
            limits={'contact_min_force_n':1.,'contact_max_force_n':10.})
        self.client.last_force_summary=self.summary
        self.window.compact.force_controls=N(wiping_speed=Field(37))
        record=self.build();data=record['context']
        self.assertEqual(data['force_effective_sdk_parameters']['control_mode'],[3,3,4,3,3,3])
        self.assertEqual(data['force_contact_window_n'],{'contact_min_force_n':1.,'contact_max_force_n':10.})
        self.assertFalse(data['force_target_verified'])
        self.assertIn('force_window',diagnostics.format_record(record))
        self.assertIn('CANFD 参考轨迹规划比例：37%',diagnostics.format_record(record))
        self.assertEqual(data['requested_percent'],20)
        data['force_effective_sdk_parameters']['control_mode'][0]=2
        data['force_contact_window_n']['contact_min_force_n']=9.
        self.assertEqual(self.summary['effective_sdk_parameters']['control_mode'][0],3)
        self.assertEqual(self.summary['limits']['contact_min_force_n'],1.)
        rejected=diagnostics.build_record(self.window,'OPERATION_FAILED','真实力控擦拭',reason='not dispatched',dispatch='not_dispatched')
        for key in ('force_effective_sdk_parameters','force_contact_acceptance_policy','force_run_speed_percent',
                'force_contact_window_n','force_target_verified'):
            self.assertIsNone(rejected['context'][key])

    def test_prestart_state_snapshot_deep_copies_lists_in_both_directions(self):
        self.client.last_force_summary=self.summary
        context=diagnostics.context(self.window)
        source=self.summary['prestart_state_check'];snapshot=context['force_prestart_state_check']
        self.assertIsNot(snapshot,source)
        snapshot['joint_speed_deg_s'][0]=99.
        snapshot['accepted_statuses'].append('fixture_only')
        self.assertEqual(source['joint_speed_deg_s'],[0.]*7)
        self.assertEqual(source['accepted_statuses'],['idle','stop'])
        record=self.build();saved=copy.deepcopy(record['context']['force_prestart_state_check'])
        source['joint_speed_deg_s'][1]=.1
        source['accepted_statuses'].clear()
        self.assertEqual(record['context']['force_prestart_state_check'],saved)

    def test_missing_prestart_state_compatible_with_old_summary_and_record(self):
        self.client.last_force_summary={key:value for key,value in self.summary.items()
            if key!='prestart_state_check'}
        record=self.build()
        self.assertIsNone(record['context']['force_prestart_state_check'])
        self.assertIn('"force_prestart_state_check": null',diagnostics.format_record(record))
        del record['context']['force_prestart_state_check']
        self.assertIn('力控调试：',diagnostics.format_record(record))

    def test_context_falls_back_to_last_feedback_debug(self):
        self.client.last_force_summary={k:v for k,v in self.summary.items() if k!='debug'}
        context=diagnostics.context(self.window)
        self.assertEqual(context['force_control_debug']['execution_phase'],'establishing_contact')
        self.client.last_force_summary=None
        self.assertIsNone(diagnostics.context(self.window)['force_control_debug'])

    def test_force_terminal_record_flattens_user_fields_but_preserves_beijing_timestamp(self):
        self.client.last_force_summary=self.summary
        for event in ('OPERATION_FAILED','OPERATION_COMPLETED'):
            record=self.build(event=event)
            self.assertTrue(record['timestamp'].endswith('+08:00'))
            self.assertNotEqual(record['timestamp'],self.debug['timestamp'])
            self.assertEqual(record['force_control_debug'],self.debug)
            for key,value in self.debug.items():
                if key!='timestamp':self.assertEqual(record[key],value,key)

    def test_submitted_force_record_does_not_flatten_previous_run(self):
        self.client.last_force_summary=self.summary
        record=self.build(event='OPERATION_SUBMITTED')
        self.assertNotIn('force_control_debug',record)
        self.assertNotIn('target_force_z',record)
        self.assertNotIn('力控调试：',diagnostics.format_record(record))

    def test_ordinary_action_logs_do_not_gain_force_fields_or_force_paragraph(self):
        self.client.last_force_summary=self.summary
        for action in ('执行','停止','接触段首点定位','只读状态'):
            record=self.build(action=action)
            self.assertNotIn('force_control_debug',record)
            self.assertNotIn('target_force_z',record)
            self.assertNotIn('execution_phase',record)
            self.assertNotIn('力控调试：',diagnostics.format_record(record))
            self.assertEqual(record['context']['requested_percent'],20)

    def test_force_fields_persist_in_jsonl_and_plain_text(self):
        self.client.last_force_summary=self.summary
        record=self.build()
        with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,CLEANBOT_DIAGNOSTICS_ROOT=temp):
            plain,structured=diagnostics.persist(temp,record)
            persisted=json.loads(structured.read_text(encoding='utf-8').splitlines()[-1])
            self.assertEqual(persisted['force_control_debug'],self.debug)
            self.assertEqual(persisted['force_error_z'],5.7)
            self.assertEqual(persisted['context']['force_prestart_state_check'],
                self.summary['prestart_state_check'])
            text=plain.read_text(encoding='utf-8')
            self.assertIn('力控调试：',text)
            for term in ('force_report_path','reference_generation','force_start_comparisons','最新SDK',
                    'force_prestart_state_check','joint_speed_deg_s','"raw_status": "stop"',
                    '状态允许、速度停稳且关节首帧比较通过'):
                self.assertIn(term,text)
        json.dumps(record,allow_nan=False)

    def test_prestart_failure_retains_unknown_force_enabled_and_values(self):
        debug=dict(self.debug,execution_phase='stopped',force_control_enabled=None,
            measured_force_z=None,force_error_z=None,force_control_stop_reason='启动前反馈不一致')
        self.client.last_force_summary=dict(debug=debug,report_path='/fixture/prestart/result.json',
            start_comparisons=[dict(maximum_joint_delta_deg=.2)],stage_timings_s={})
        record=self.build()
        self.assertIsNone(record['force_control_enabled'])
        self.assertIsNone(record['measured_force_z'])
        self.assertIn('启动前反馈不一致',diagnostics.format_record(record))

    def test_logging_uses_only_cached_fields_and_does_not_mutate_source(self):
        self.client.last_force_summary=self.summary
        before=copy.deepcopy(self.summary)
        self.window.diagnostics_context_provider=lambda:{'host_state':{'joint':[1.]*7}}
        record=self.build();diagnostics.format_record(record)
        self.assertEqual(self.summary,before)
        self.client.require.assert_not_called()
        self.client.verified_feedback.assert_not_called()
        self.client.healthy_powered.assert_not_called()
        self.assertTrue(record['context']['cached_only'])

    def test_early_preparation_failure_without_summary_keeps_all_debug_fields_unknown(self):
        self.client.last_force_summary=None
        record=self.build()
        self.assertEqual(record['execution_phase'],'stopped')
        self.assertEqual(record['force_control_stop_reason'],'fixture failure')
        for key in ('trajectory_index','force_control_enabled','target_force_z','measured_force_z','force_error_z',
                'contact_detected','contact_lost_duration_ms','tcp_position_error_mm','tcp_orientation_error_deg',
                'force_feedback_age_ms','joint_reference','joint_feedback'):
            self.assertIn(key,record);self.assertIsNone(record[key],key)
        self.assertTrue(record['timestamp'].endswith('+08:00'))
        self.assertTrue(record['force_control_debug']['timestamp'].endswith('Z'))
        self.assertIsNone(record['context']['force_report_path'])
        self.assertIn('力控调试：',diagnostics.format_record(record))
        json.dumps(record,allow_nan=False)

    def test_not_dispatched_failure_does_not_inherit_previous_run_debug_or_report(self):
        self.client.last_force_summary=self.summary
        before=copy.deepcopy(self.summary)
        record=diagnostics.build_record(self.window,'OPERATION_FAILED','真实力控擦拭',
            reason='本次配置文件错误',dispatch='not_dispatched')
        self.assertIsNone(record['measured_force_z'])
        self.assertIsNone(record['force_control_enabled'])
        self.assertIsNone(record['contact_detected'])
        self.assertEqual(record['force_control_stop_reason'],'本次配置文件错误')
        self.assertIsNone(record['context']['force_report_path'])
        self.assertIsNone(record['context']['force_stage_timings_s'])
        self.assertIsNone(record['context']['force_start_comparisons'])
        self.assertIsNone(record['context']['force_prestart_state_check'])
        self.assertEqual(self.summary,before)
        self.assertNotIn(self.summary['report_path'],diagnostics.format_record(record))

    def test_unknown_preparation_failure_can_use_exception_message_without_reason(self):
        record=diagnostics.build_record(self.window,'OPERATION_FAILED','真实力控擦拭',
            exception={'message':'执行配置缺失'},dispatch='worker_unknown')
        self.assertEqual(record['force_control_stop_reason'],'执行配置缺失')
        self.assertIsNone(record['target_force_z'])
        self.client.require.assert_not_called()

    def test_positioning_terminal_records_keep_independent_cached_entry_timings_and_counts(self):
        self.client.last_force_summary=self.summary
        self.client.last_force_entry_summary=self.entry_summary
        for event in ('OPERATION_FAILED','OPERATION_COMPLETED'):
            record=self.build(event=event,action='接触段首点定位')
            detail=record['force_entry_summary']
            for key,value in self.entry_summary.items():self.assertEqual(detail[key],value,key)
            self.assertTrue(detail['cached_only'])
            self.assertEqual(record['context']['force_entry_summary'],detail)
            self.assertNotIn('force_control_debug',record)
            self.assertNotIn('力控调试：',diagnostics.format_record(record))
            self.assertIn('接触段首点定位耗时与次数（仅缓存，不额外读取设备）',diagnostics.format_record(record))
        detail['stage_timings_s']['full_program_validation']=99.
        self.assertEqual(self.entry_summary['stage_timings_s']['full_program_validation'],2.3)
        record=self.build(action='接触段首点定位')
        self.entry_summary['stage_timings_s']['selected_start_fk']=99.
        self.assertEqual(record['force_entry_summary']['stage_timings_s']['selected_start_fk'],.001)

    def test_positioning_timings_and_counts_persist_in_jsonl_and_plain_text(self):
        self.client.last_force_entry_summary=self.entry_summary
        record=self.build(action='接触段首点定位')
        with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,CLEANBOT_DIAGNOSTICS_ROOT=temp):
            plain,structured=diagnostics.persist(temp,record)
            saved=json.loads(structured.read_text(encoding='utf-8').splitlines()[-1])
            self.assertEqual(saved['force_entry_summary'],record['force_entry_summary'])
            self.assertEqual(saved['context']['force_entry_summary'],record['force_entry_summary'])
            text=plain.read_text(encoding='utf-8')
            for term in (*self.entry_summary,'once_per_request_then_bound_file_hash_checks',
                    self.entry_summary['report_path'],'2.3','0.001','3.1'):
                self.assertIn(term,text)

    def test_positioning_submitted_or_not_dispatched_never_inherits_previous_entry(self):
        self.client.last_force_entry_summary=self.entry_summary
        before=copy.deepcopy(self.entry_summary)
        submitted=self.build(event='OPERATION_SUBMITTED',action='接触段首点定位')
        self.assertNotIn('force_entry_summary',submitted)
        self.assertIsNone(submitted['context']['force_entry_summary'])
        self.assertNotIn(self.entry_summary['report_path'],diagnostics.format_record(submitted))
        for event in ('OPERATION_FAILED','OPERATION_COMPLETED'):
            record=diagnostics.build_record(self.window,event,'接触段首点定位',dispatch='not_dispatched')
            for key in self.entry_summary:self.assertIsNone(record['force_entry_summary'][key],key)
            self.assertNotIn(self.entry_summary['report_path'],diagnostics.format_record(record))
        self.assertEqual(self.entry_summary,before)

    def test_ordinary_force_or_snapshot_records_do_not_inherit_positioning_summary(self):
        self.client.last_force_entry_summary=self.entry_summary
        self.client.last_force_summary=self.summary
        self.assertIsNone(diagnostics.context(self.window)['force_entry_summary'])
        for action in ('执行','停止','真实力控擦拭','只读状态'):
            record=self.build(action=action)
            self.assertNotIn('force_entry_summary',record)
            self.assertIsNone(record['context']['force_entry_summary'])
            text=diagnostics.format_record(record)
            self.assertNotIn('接触段首点定位耗时与次数',text)
            self.assertNotIn(self.entry_summary['report_path'],text)

    def test_positioning_missing_summary_and_missing_fields_are_unknown_without_device_reads(self):
        for summary in (None,[],{'stage_timings_s':{'before_failure':.4}}):
            self.client.last_force_entry_summary=summary
            before=copy.deepcopy(summary)
            record=self.build(action='接触段首点定位')
            detail=record['force_entry_summary']
            self.assertIsNone(detail['full_program_validation_count'])
            self.assertIsNone(detail['selected_start_fk_count'])
            self.assertIsNone(detail['report_path'])
            self.assertIn('接触段首点定位耗时与次数',diagnostics.format_record(record))
            self.assertEqual(self.client.last_force_entry_summary,before)
            json.dumps(record,allow_nan=False)
        self.client.require.assert_not_called();self.client.verified_feedback.assert_not_called()
        self.client.healthy_powered.assert_not_called()


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
