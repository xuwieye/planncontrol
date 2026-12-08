"""Conservative geometry and readback verification, no SDK/network/hardware."""
import copy,math,sys,unittest
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware.tool_model import normalize_tool,tool_cylinders,tool_envelope,install_tool_envelope


class Sphere:
    def __init__(self):self.radius=0.;self.centrePoint=[0.,0.,0.]


class OfflineAlgo:
    def __init__(self):self.spheres={};self.bad=None
    def rm_algo_set_tool_envelope(self,index,sphere):self.spheres[index]=copy.deepcopy(sphere)
    def rm_algo_get_tool_envelope(self,index):
        sphere=copy.deepcopy(self.spheres[index])
        if self.bad=='centre':sphere.centrePoint[0]+=.001
        if self.bad=='nan':sphere.radius=math.nan
        return sphere


class Tests(unittest.TestCase):
    def test_five_spheres_cover_shaft_head_and_both_flat_cap_rims(self):
        for shaft,head,length in ((20,50,373),(20,50,176.46),(8,20,80),(50,70,700),(50,50,50)):
            tool=dict(shaft_diameter=shaft,head_diameter=head,total_length=length)
            envelope=tool_envelope(tool);self.assertEqual(len(envelope['spheres']),5)
            for name,z0,z1,radius in tool_cylinders(tool):
                for index in range(1001):
                    z=z0+(z1-z0)*index/1000
                    self.assertTrue(any(math.hypot(radius,z-s['centre_flange_m'][2])<=s['radius_m']+1e-12
                        for s in envelope['spheres'] if s['body']==name),(tool,name,z))
            self.assertFalse(envelope['tcp_applied_to_physical_geometry'])
    def test_invalid_physical_dimensions_cannot_silently_become_old_tool(self):
        valid=dict(shaft_diameter=20,head_diameter=50,total_length=373)
        for bad in (0,-1,True,math.nan,math.inf,'373'):
            with self.subTest(bad=bad),self.assertRaises(ValueError):normalize_tool(dict(valid,total_length=bad))
        with self.assertRaises(ValueError):normalize_tool(dict(valid,total_length=40))
        with self.assertRaises(ValueError):normalize_tool({})
    def test_all_centres_and_radii_are_read_back_not_only_radius(self):
        tool=dict(shaft_diameter=12,head_diameter=38,total_length=220)
        algo=OfflineAlgo();result=install_tool_envelope(algo,Sphere,tool)
        self.assertEqual(len(algo.spheres),5);self.assertEqual(result['tool_geometry_mm'],normalize_tool(tool))
        for bad in ('centre','nan'):
            algo=OfflineAlgo();algo.bad=bad
            with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,'回读失败'):
                install_tool_envelope(algo,Sphere,tool)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
