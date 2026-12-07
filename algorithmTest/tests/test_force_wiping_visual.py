"""Only FK draft reference remains; synthetic force generators were removed."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye')]
from cleanbot_hardware import force_wiping_visual as visual

class Tests(unittest.TestCase):
    def test_no_synthetic_force_entry(self):
        for name in ('demo','surface','tool_rotation'):self.assertFalse(hasattr(visual,name))
    def test_reference_label_and_original_matrices(self):
        d=dict(schema='cleanbot.force_wiping_draft.v1',hardware_executable=False,settings={},
            tool_tcp_mm_deg=[0,0,373,0,0,0],tool_geometry_mm={},phases=[dict(name='one',contact=True,
                points=[dict(T_base_from_brush_tcp=[[1,0,0,0]])])])
        r=visual.draft_view(d);self.assertEqual(r['source'],'draft_fk_reference_not_force_feedback')
        self.assertEqual(r['phases'][0]['tcp_matrices'],[[[1,0,0,0]]])
        with self.assertRaises(ValueError):visual.draft_view(dict(d,hardware_executable=True))

if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
