"""Compare compiled floor checks with the installed original on real models."""
import hashlib,importlib.util,json,statistics,sys,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from cleanbot_hardware.board_plan import GroundModel
from cleanbot_hardware.client import RobotError
MODELS=Path(sys.argv[1]);old_source=MODELS.parent/'cleanbot_hardware/board_plan.py'
spec=importlib.util.spec_from_file_location('cleanbot_hardware._ground_reference',old_source)
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
class Tests(unittest.TestCase):
    def setUp(self):self.rng=np.random.default_rng(20261120)
    @staticmethod
    def result(model,q):
        try:
            a,b,matrix=model.check(q);return ('passed',a,b,matrix)
        except RobotError as error:return ('failed',str(error))
    def test_transforms_clearances_and_pass_fail_match_previous_implementation(self):
        for tool in (None,dict(shaft_diameter=20.,head_diameter=50.,total_length=373.),
                dict(shaft_diameter=12.,head_diameter=38.,total_length=176.46)):
            for mount in ([0,0,0,0,0,0],[30,-40,1000,0,0,-90],[0,0,900,15,30,80]):
                prior=reference.GroundModel(MODELS/'model_bounds.json',mount,tool)
                current=GroundModel(MODELS/'model_bounds.json',mount,tool)
                for q in self.rng.uniform(-170,170,(80,7)):
                    with self.subTest(tool=tool,mount=mount):
                        first=self.result(prior,q);last=self.result(current,q)
                        self.assertEqual(first[0],last[0])
                        if first[0]=='failed':self.assertEqual(first[1],last[1])
                        else:
                            self.assertEqual(first[1:3],last[1:3]);np.testing.assert_array_equal(first[3],last[3])
                        before=prior.transforms(q);after=current.transforms(q);self.assertEqual(set(before),set(after))
                        for name in before:np.testing.assert_array_equal(before[name],after[name])
    def test_height_threshold_is_unchanged(self):
        for height in (49.999,50.,50.001,900.,1000.):
            prior=reference.GroundModel(MODELS/'model_bounds.json',[0,0,height,0,0,0])
            current=GroundModel(MODELS/'model_bounds.json',[0,0,height,0,0,0])
            for q in ([0]*7,[-5.042,136.888,-90.598,-115.275,96.753,-8.4,95.578]):
                first=self.result(prior,q);last=self.result(current,q)
                self.assertEqual(first[:3],last[:3])
    def test_constant_box_vertices_are_not_rebuilt_during_each_state_check(self):
        from unittest.mock import patch
        import cleanbot_hardware.board_plan as board
        current=GroundModel(MODELS/'model_bounds.json',[0,0,1000,0,0,0])
        with patch.object(board.itertools,'product',side_effect=AssertionError('Repeated fixed geometry construction')):
            current.check([0]*7);current.check([1,2,3,4,5,6,7])

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():sys.exit(1)
    q=np.random.default_rng(17).uniform(-150,150,(450,7));tool=dict(shaft_diameter=20.,head_diameter=50.,total_length=373.)
    old=reference.GroundModel(MODELS/'model_bounds.json',[0,0,1000,0,0,0],tool)
    new=GroundModel(MODELS/'model_bounds.json',[0,0,1000,0,0,0],tool);times={'before':[],'after':[]}
    for repeat in range(3):
        for label,model in ((('before',old),('after',new)) if repeat%2==0 else (('after',new),('before',old))):
            start=time.perf_counter()
            for row in q:Tests.result(model,row)
            times[label].append(time.perf_counter()-start)
    summary=dict(samples_per_repeat=len(q),repeats=3,seconds=times,
        median_before=statistics.median(times['before']),median_after=statistics.median(times['after']),
        reference_source_sha256=hashlib.sha256(old_source.read_bytes()).hexdigest(),
        pass_fail_and_geometry_unchanged=True,controller_connections=0,motion_commands_sent=0)
    (ROOT/'ground_benchmark.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
