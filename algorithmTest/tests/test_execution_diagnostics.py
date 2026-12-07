"""Pure cached diagnostics: no SDK, camera, network or motion calls."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware import execution_diagnostics as d

class Field:
    def __init__(self,v):self.v=v
    def value(self):return self.v
    def text(self):return self.v
    def isChecked(self):return self.v

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.env=patch.dict(os.environ,CLEANBOT_DIAGNOSTICS_ROOT=self.temp.name)
        self.env.start();self.addCleanup(self.env.stop)
        self.service=N(program={'schema':'cleanbot.hardware_air_run.v1','max_speed_percent':10},
            path=Path('/example/program.json'),digest='a'*64,client=object(),busy=False,prechecked=True,
            start_return=None,settings={'speed_limit_percent':30,'program_speed_percent':30},
            config=N(ip='192.168.200.1',port=8080,expected_model='RXR75II',speed_percent=10),
            _geometry_matches=lambda:None,_trajectory_speed_matches=lambda:None)
        self.window=N(service=self.service,normal_busy=False,path=Field('/example/program.json'),
            speed=Field(30),speed_cap=Field(30),return_speed=Field(5),
            compact=N(requested_speed=Field(30)),station_confirm=Field(True),air_confirm=Field(True),
            identity_confirm=Field(True),confirm=Field(True))

    def test_file_source(self):
        data=d.context(self.window)
        self.assertEqual(data['program_cap_source'],'historical_file_field_not_enforced')
        self.assertEqual(data['program_cap_percent'],10)
        self.assertEqual(data['effective_execution_cap_percent'],100)
        self.assertFalse(data['legacy_speed_fields_enforced'])

    def test_no_program_is_not_file_ten(self):
        self.service.program=None
        data=d.context(self.window)
        self.assertEqual(data['program_cap_source'],'no_program_loaded')
        self.assertIsNone(data['program_cap_percent'])
        self.assertIsNone(data['effective_execution_cap_percent'])

    def test_missing_field_does_not_add_default_cap(self):
        del self.service.program['max_speed_percent']
        data=d.context(self.window)
        self.assertIsNone(data['program_cap_percent'])
        self.assertEqual(data['program_cap_source'],'no_file_speed_field_no_default_cap')
        self.assertIsNone(data['legacy_default_percent'])

    def test_all_blockers_and_actual_expected(self):
        self.service.client=None;self.service.prechecked=False
        self.window.compact.requested_speed.v=101
        self.window.confirm.v=False;self.window.identity_confirm.v=False
        conditions,data=d.blockers(self.window)
        codes={c['code'] for c in conditions}
        self.assertTrue({'NO_SHARED_CONNECTION','PRECHECK_NOT_PASSED','ONE_RUN_NOT_AUTHORIZED',
            'IDENTITY_NOT_CONFIRMED','SPEED_OUTSIDE_API_RANGE'}.issubset(codes))
        speed=next(c for c in conditions if c['code']=='SPEED_OUTSIDE_API_RANGE')
        self.assertEqual((speed['actual'],speed['expected_max']),(101,100))

    def test_geometry_and_shared_guard_details(self):
        def bad():raise ValueError('TCP 373 != 400 mm')
        self.service._geometry_matches=bad
        self.window.operation_guard=lambda:'拖动示教未结束'
        conditions,_=d.blockers(self.window)
        self.assertTrue(any(c['reason']=='TCP 373 != 400 mm' for c in conditions))
        self.assertTrue(any(c['reason']=='拖动示教未结束' for c in conditions))

    def test_return_does_not_invent_trajectory_speed_gate(self):
        conditions,_=d.blockers(self.window,'回起点')
        codes={c['code'] for c in conditions}
        self.assertNotIn('SPEED_EXCEEDS_CAP',codes)
        self.assertIn('NO_START_RETURN_PLAN',codes)

    def test_state_and_authorization_not_mutated(self):
        self.window.diagnostics_context_provider=lambda:{'joint':[1,2,3,4,5,6,7]}
        before=dict(vars(self.service))
        record=d.build_record(self.window,'READ_ONLY_GATE_REPORT','执行')
        self.assertEqual(vars(self.service),before)
        self.assertTrue(self.window.confirm.isChecked())
        self.assertTrue(record['context']['cached_only'])
        self.assertEqual(record['context']['cached_context']['joint'],[1,2,3,4,5,6,7])

    def test_repeated_attempts_each_persist_full_text_and_json(self):
        long_error='detail '*1500
        for _ in range(2):
            record=d.build_record(self.window,'OPERATION_FAILED','执行',reason=long_error,
                exception={'exception_type':'RuntimeError','code':7,'traceback':'full trace'})
            plain,structured=d.persist(Path(self.temp.name)/'unused',record)
        rows=[json.loads(x) for x in structured.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows),2)
        self.assertNotEqual(rows[0]['event_id'],rows[1]['event_id'])
        self.assertTrue(rows[0]['timestamp'].endswith('+08:00'))
        self.assertEqual(rows[0]['exception']['code'],7)
        self.assertEqual(plain.read_text(encoding='utf-8').count(long_error),2)

    def test_failure_does_not_claim_no_command_was_sent(self):
        self.service.prechecked=False
        record=d.build_record(self.window,'OPERATION_FAILED','执行',dispatch='worker_unknown')
        self.assertNotEqual(record['motion_sent_by_this_record'],False)
        self.assertIn('不等同于失败根因',d.format_record(record))

    def test_stop_is_not_gated_by_execution_conditions(self):
        self.service.client=None;self.service.program=None
        record=d.build_record(self.window,'OPERATION_SUBMITTED','停止')
        self.assertEqual(record['blockers'],[])

    def test_request_not_silently_clamped(self):
        self.window.compact.requested_speed.v=100
        conditions,data=d.blockers(self.window)
        self.assertEqual(data['requested_percent'],100)
        self.assertEqual(data['legacy_widget_percent'],30)
        self.assertTrue(any(c['code']=='SPEED_REQUEST_NOT_APPLIED' for c in conditions))

    def test_provider_failure_is_reported(self):
        def fail():raise RuntimeError('cached state unavailable')
        self.window.diagnostics_context_provider=fail
        self.assertEqual(d.context(self.window)['cached_context']['cached_context_error'],'cached state unavailable')

if __name__=='__main__':unittest.main(verbosity=2)
