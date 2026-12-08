"""Offline checks for the ordering and failure semantics of a force sequence."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'d405_handeye'))

from cleanbot_hardware.client import HardwareConfig, RobotError
from cleanbot_hardware import force_sequence as sequence


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root/'joint_program.json'
        self.profile = self.root/'profile.json'
        self.profile.write_text('{}')
        self.program = {'phases': [{'waypoints_deg': [[q]*7 for q in points]}
                                   for points in ([0,1],[2,3],[4,5])]}
        self.bundle = Mock(program=self.program)
        self.client = SimpleNamespace(config=HardwareConfig())
        self.events = []
        self.cancelled = False
        self.selection = [(0,'contact'),(1,'transition'),(2,'contact')]

    def test_requires_an_explicit_transition_for_disjoint_contact_targets(self):
        with self.assertRaisesRegex(RobotError,'加入已审核的衔接段'):
            sequence.validate_sequence(self.program,[(0,'contact'),(2,'contact')])
        self.assertEqual(sequence.validate_sequence(self.program,self.selection),tuple(self.selection))

    def run_sequence(self, *, fail=None):
        def append(role, phase, point=0):
            self.events.append((role,phase,point))
            return dict(completed=role!=fail,report_path=f'{role}/{phase}/{point}.json')
        def locate(client,root,program,profile,phase,**kwargs):
            self.assertTrue(client.config.allow_motion)
            self.assertIs(kwargs['validated_bundle'],self.bundle)
            return append('position',phase,kwargs['waypoint_index'])
        def wipe(client,root,program,profile,settings,phase,limits,**kwargs):
            self.assertFalse(client.config.allow_motion)
            self.assertTrue(kwargs['confirmed'])
            return append('contact',phase)
        def audit(bundle,anchor,**kwargs):
            append('audit',kwargs['phase_index'],kwargs['waypoint_index'])
        with patch.object(sequence,'ValidatedEditorBundle',Mock(load=Mock(return_value=self.bundle))), \
                patch.object(sequence,'audit_validated_entry',audit), patch.object(sequence,'position',locate):
            return sequence.execute_sequence(self.client,self.root,self.path,self.profile,'a'*64,self.selection,
                wipe,None,{},entry_speed=5,allow_split_entry=False,cancel=lambda:self.cancelled,
                on_sample=None,on_feedback=None,on_progress=lambda message:None,contact_options={})

    def test_audits_all_transitions_before_contact_then_visits_points_in_order(self):
        result=self.run_sequence()
        self.assertEqual(self.events, [('audit',1,0),('audit',1,1),('audit',2,0),('contact',0,0),
                                       ('position',1,0),('position',1,1),('position',2,0),('contact',2,0)])
        self.assertTrue(result['completed'])
        self.assertFalse(self.client.config.allow_motion)
        self.assertEqual(len(json.loads(Path(result['report_path']).read_text())['stages']),5)

    def test_contact_failure_does_not_dispatch_transition_or_next_contact(self):
        with self.assertRaisesRegex(RobotError,'后续段未启动'):
            self.run_sequence(fail='contact')
        self.assertEqual(self.events[-1],('contact',0,0))
        self.assertFalse(self.client.config.allow_motion)

    def test_executes_custom_segment_order_and_rejects_duplicate_segments(self):
        self.selection=[(2,'contact'),(1,'transition'),(0,'contact')]
        result=self.run_sequence()
        self.assertEqual(result['sequence'],self.selection)
        self.assertEqual(self.events,[('audit',1,0),('audit',1,1),('audit',0,0),('contact',2,0),
            ('position',1,0),('position',1,1),('position',0,0),('contact',0,0)])
        with self.assertRaisesRegex(RobotError,'只能选一次'):
            sequence.validate_sequence(self.program,[(2,'contact'),(1,'transition'),(2,'contact')])

    def test_cancelled_sequence_never_moves(self):
        self.cancelled=True
        with self.assertRaisesRegex(RobotError,'多段力控已取消'):
            self.run_sequence()
        self.assertEqual(self.events,[])


if __name__ == '__main__':
    unittest.main(verbosity=2)
