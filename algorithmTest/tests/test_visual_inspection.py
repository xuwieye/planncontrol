"""Run-level report tests. Synthetic, no camera session, SDK or motion."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'d405_handeye'), str(Path(__file__).resolve().parent)]
from cleanbot_hardware import visual_inspection as vi
from cleanbot_hardware.canfd_observe import observe_options
from cleanbot_hardware.client import RobotError
from test_visual_mesh import scene, vm, PlaneMatcher


class InspectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mesh, self.matrix, views, self.path = scene()
        self.rec = vi.Inspection({}, self.root/'joint_program.json', {}, np.eye(4))
        self.rec.start(self.path, 3)
        self.rec.intrinsics = views[0].intrinsics
        self.depth = np.full((90,120),502,dtype=np.uint16)
        self.report = dict(mode='observe', submitted=0, pose_source='measured_udp_joints_fk')
        self.row = dict(stamp_s=1., valid=False, active=True, paired=True,
                        sample_index=8, depth_only=True, reason='无参考云')

    def put(self, **updates):
        self.rec.capture(dict(self.row, **updates), self.depth, .001, np.eye(4), np.eye(4))

    def finish(self, **options):
        self.rec.finish(self.root, dict(completed=True, phase_index=1), self.report, None, **options)
        info = self.report['inspection']
        data = json.loads(Path(info['path']).read_text(encoding='utf8'))
        self.assertEqual(data['text'], info['text'])
        self.assertEqual(data['status'], info['status'])
        self.assertIn('第 2 段', info['text'])
        return data

    def test_unique_paired_frames_only_and_unknown_invalid_xy(self):
        self.put(active=False)
        self.put(stamp_s=2., paired=False, reason='旧帧')
        self.put(stamp_s=3., sample_index=1)
        self.put(stamp_s=4., sample_index=29)
        self.put(stamp_s=5., ring_median_z_mm=-1.5, offset_tool_mm=[0.,0.])
        self.put(stamp_s=5., valid=True, offset_tool_mm=[1.,1.])
        result = self.finish()
        stats = result['statistics']
        self.assertEqual((stats['frames'],stats['paired'],stats['active'],stats['inactive']),(5,4,1,3))
        self.assertEqual(stats['unpaired'],{'旧帧':1})
        self.assertEqual(stats['ring_median_z_mm']['median'],-1.5)
        self.assertIsNone(stats['xy_mm'])
        self.assertIsNone(result['comparison'])
        self.assertIn('未知',result['summary'])

    def test_stats_separate_signed_xy_from_residual(self):
        for i, x in enumerate([-3.,3.]):
            self.put(stamp_s=1.+i, valid=True, depth_only=False, offset_tool_mm=[x,-4.],
                     residual_p90_mm=.8, inlier_fraction=.87)
        s = self.finish()['statistics']
        self.assertEqual(s['x_mm']['median'],0.)
        self.assertEqual(s['y_mm']['median'],-4.)
        self.assertEqual(s['xy_mm']['p95'],5.)
        self.assertEqual(s['frame_p90_mm']['median'],.8)

    def test_bound_memory_projection_pose_units_and_brush_mask(self):
        self.rec.intrinsics = dict(self.rec.intrinsics,w=480,h=360,fx=540.,fy=540.,ppx=240.,ppy=180.)
        self.depth = np.full((360,480),502,dtype=np.uint16)
        self.rec.program['tool_geometry_mm'] = dict(head_diameter=50., shaft_diameter=20.,total_length=500.)
        for i in range(30):
            self.rec.capture(dict(self.row,stamp_s=i+1.,sample_index=i),self.depth,.001,self.matrix,np.eye(4))
        self.depth.fill(0)
        views, details = self.rec._views()
        self.assertEqual(len(views),8)
        self.assertGreater(details[-1]['sample_index'],25)
        self.assertGreater(details[0]['masked_tool_pixels'],0)
        self.assertEqual(views[0].depth_m[90,120],0.)
        self.assertEqual(views[0].intrinsics['fx'],270.)
        self.assertAlmostEqual(views[0].measured()[0,2],1.002,places=5)

    def test_original_and_refined_from_single_frame_with_unknown_live_xy(self):
        binding = dict(reference=self.mesh, base_from_reference=self.matrix, path='object.obj',
                       source='registration',sha256='a'*64)
        self.put()
        with patch('cleanbot_hardware.visual_binding.resolve_reference',return_value=binding), \
                patch.object(vm.rr,'require_open3d',return_value=(None,None)), \
                patch.object(vm,'_ReviewMatcher',PlaneMatcher):
            result = self.finish()
        self.assertEqual(result['status'],'ready',result['text'])
        self.assertIn('实时 XY 偏移未知', result['text'])
        self.assertIn('原始 可见区 Point-to-Mesh', result['text'])
        self.assertIn('精修后残差', result['text'])
        self.assertIsNone(result['statistics']['xy_mm'])
        original = result['comparison']['metrics']
        self.assertAlmostEqual(original['median_mm'],2.,places=3)
        self.assertLess(result['comparison']['refined_metrics']['median_mm'],.1)
        self.assertGreater(result['comparison']['roi_metrics']['reverse_coverage']['unknown_area_fraction'],.05)
        self.assertFalse(result['comparison']['applied_to_motion'])

    def test_cloud_only_does_not_claim_visible_area(self):
        self.put()
        points = self.rec._views()[0][0].measured()
        binding = dict(reference=dict(xyz=points),base_from_reference=np.eye(4),path='a.npz',
                       sha256='a'*64,source='registration')
        with patch('cleanbot_hardware.visual_binding.resolve_reference',return_value=binding):
            result = self.finish()
        self.assertEqual(result['comparison']['method'],'point_to_point')
        self.assertIn('可见面积未知',result['text'])
        self.assertIsNone(result['comparison']['refined_metrics'])

    def test_changed_file_never_reused(self):
        self.put()
        with patch('cleanbot_hardware.visual_binding.resolve_reference',side_effect=ValueError('文件变化')):
            result = self.finish()
        self.assertIn('文件变化',result['text'])
        self.assertIsNone(result['comparison'])

    def test_errors_do_not_change_motion_result(self):
        self.put()
        with patch.object(self.rec,'_compare',side_effect=RuntimeError('mesh unavailable')):
            result = self.finish()
        self.assertEqual(result['status'],'error')
        self.assertIn('mesh unavailable',result['text'])
        self.assertTrue(result['completed'])
        self.rec.finish(self.root,{},self.report,None,worker_alive=True)
        self.assertEqual(self.report['inspection']['status'],'error')
        self.rec.finish(self.root,{},self.report,None)
        self.assertEqual(self.report['inspection']['path'],'')
        self.assertEqual(json.loads((self.root/'visual_report.json').read_text(encoding='utf8')),result)

    def test_registration_is_only_for_post_run_and_exclusive(self):
        options=dict(mode='observe',handeye_path='x',handeye_sha256='y',
                     registration_path='registration.json',registration_sha256='abc')
        self.assertEqual(observe_options('canfd_stream',options),options)
        for bad in (dict(options,mode='correct'),dict(options,registration_sha256=''),
                    dict(options,reference_path='a',reference_sha256='b')):
            with self.assertRaises(RobotError):
                observe_options('canfd_stream',bad)


if __name__ == '__main__':
    unittest.main(verbosity=2)
