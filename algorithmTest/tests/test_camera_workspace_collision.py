"""Measured flange box and Base-frame editable obstacles; no SDK/network IO."""
import copy
import json
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'d405_handeye'))
MODELS=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'models'/'rm75'
from cleanbot_hardware.restriction_points import (RestrictionModel,RestrictionCollisionError,
    CYLINDER_CHECKER,WORKSPACE_CHECKER,normalize_config,empty_config,camera_template,active_config,config_digest,
    box_transform,obb_gap,segment_box_distance,obb_cylinder_gap,segment_cylinder_distance)

TOOL={'shaft_diameter':20.,'head_diameter':50.,'total_length':373.}
Q=[14.133,86.528,-105.692,-88.331,92.416,-12.851,87.489]


def box(center,size=(10.,10.,10.),rpy=(0.,0.,0.)):
    return dict(id='B1',label='fixture',enabled=True,center_mm=list(center),size_mm=list(size),rpy_deg=list(rpy))


def cylinder(center,radius=10.,height=25.,rpy=(0.,0.,0.)):
    return dict(id='C1',label='fixture',enabled=True,center_mm=list(center),rpy_deg=list(rpy),
                radius_mm=radius,height_mm=height)


def camera_config(enabled=True):
    result=empty_config();camera=camera_template();camera['enabled']=enabled;result['camera']=camera
    return result


class Tests(unittest.TestCase):
    def test_legacy_normalization_and_hash_do_not_add_extension_fields(self):
        old=empty_config();self.assertEqual(normalize_config(old),old)
        self.assertNotIn('boxes',normalize_config(old));self.assertNotIn('camera',normalize_config(old))
        self.assertFalse(active_config(old));self.assertFalse(active_config(camera_config(False)))
        self.assertTrue(active_config(camera_config()))

    def test_camera_measured_center_size_and_flange_transform(self):
        row=camera_template();self.assertEqual(row['center_mm'],[73.48,0.,24.5])
        self.assertEqual(row['size_mm'],[85.,42.,104.]);self.assertFalse(row['enabled'])
        model=RestrictionModel(MODELS,camera_config(),TOOL);flange=model.transforms(Q)[-1]
        expected=flange[:3,3]+flange[:3,:3]@np.array([.07348,0.,.0245])
        np.testing.assert_allclose((flange@model.camera_origin)[:3,3],expected,atol=1e-12)
        self.assertEqual(model.summary()['camera_mount_exempt_links'],['Link7','Link8'])
        self.assertIn('base_link',model.names);self.assertIn('Link6',model.names)

    def test_camera_and_box_mutations_change_frozen_digest(self):
        data=camera_config();data['boxes']=[box([10000.,10000.,10000.])]
        model=RestrictionModel(MODELS,data,TOOL);original=model.config_sha256
        for section,key,value in [('camera','center_mm',[0,0,0]),('camera','enabled',False),
                ('camera','size_mm',[86,42,104]),('camera','rpy_deg',[0,0,90])]:
            other=copy.deepcopy(data);other[section][key]=value;self.assertNotEqual(config_digest(other),original)
        data['camera']['center_mm'][0]=0.;data['boxes'][0]['size_mm'][0]=500.
        self.assertEqual(model.config_sha256,original);self.assertEqual(model.config['camera']['center_mm'][0],73.48)

    def test_schema_rejects_ambiguous_camera_and_invalid_boxes(self):
        cases=[]
        for key,value in [('frame','current_robot_base'),('enabled',1),('size_mm',[0,42,104]),
                ('center_mm',[True,0,0]),('rpy_deg',[0,float('nan'),0])]:
            data=camera_config();data['camera'][key]=value;cases.append(data)
        data=empty_config();data['boxes']=[box([0,0,0])];data['boxes'][0]['size_mm']=[1,-1,1];cases.append(data)
        data=empty_config();data['boxes']=[box([0,0,0]),box([1,1,1])];cases.append(data)
        data=empty_config();data['boxes']=[box([0,0,0])];data['points']=[dict(id='B1',center_mm=[0,0,0],radius_mm=1.,enabled=True)];cases.append(data)
        for data in cases:
            with self.subTest(data=data),self.assertRaises(ValueError):normalize_config(data)

    def test_obb_sat_rotated_disjoint_overlap_and_touch(self):
        a=np.eye(4);b=np.eye(4);half=np.array([1.,.2,.2])
        b[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix();b[0,3]=1.21
        self.assertGreater(obb_gap(a,half,b,half),0)
        b[0,3]=1.2;self.assertAlmostEqual(obb_gap(a,half,b,half),0.)
        b[0,3]=1.;self.assertLess(obb_gap(a,half,b,half),0)

    def test_segment_box_exact_distance_covers_diagonal_and_rotated_cases(self):
        transform=np.eye(4);half=np.ones(3)
        self.assertAlmostEqual(segment_box_distance(np.array([-2.,0,0]),np.array([2.,0,0]),transform,half),0.)
        self.assertAlmostEqual(segment_box_distance(np.array([2.,2,0]),np.array([3.,3,0]),transform,half),np.sqrt(2))
        transform[:3,:3]=Rotation.from_euler('xyz',[20,30,40],degrees=True).as_matrix()
        first=transform[:3,:3]@np.array([2.,2,0]);last=transform[:3,:3]@np.array([3.,3,0])
        self.assertAlmostEqual(segment_box_distance(first,last,transform,half),np.sqrt(2))

    def test_box_only_checks_base_without_any_spheres(self):
        config=empty_config();config.update(enabled=True,boxes=[box([0,0,50],[20,20,20])])
        model=RestrictionModel(MODELS,config,TOOL)
        self.assertTrue(active_config(config));self.assertEqual(model.summary()['enabled_box_count'],1)
        with self.assertRaises(RestrictionCollisionError) as caught:model.check(Q)
        self.assertEqual(caught.exception.detail['link'],'base_link')
        self.assertEqual(caught.exception.detail['kind'],'environment_box')

    def test_tool_capsule_hits_rotated_environment_box(self):
        baseline=RestrictionModel(MODELS,empty_config(),TOOL);flange=baseline.transforms(Q)[-1]
        center=(flange[:3,3]+flange[:3,:3]@np.array([0.,0.,.25]))*1000
        config=empty_config();config.update(enabled=True,boxes=[box(center,[5,5,5],[15,20,10])])
        with self.assertRaises(RestrictionCollisionError) as caught:RestrictionModel(MODELS,config,TOOL).check(Q)
        self.assertEqual(caught.exception.detail['link'],'brush_shaft')

    def test_environment_sphere_checks_camera_not_only_robot_and_brush(self):
        config=camera_config();base=RestrictionModel(MODELS,config,TOOL);flange=base.transforms(Q)[-1]
        # Far outer camera corner is separated from the shaft; disable only
        # camera self-pair loop in this fixture to isolate sphere/camera test.
        position=(flange@base.camera_origin)[:3,3]*1000
        config.update(enabled=True,points=[dict(id='C1',label='at camera',center_mm=position.tolist(),radius_mm=1.,enabled=True)])
        model=RestrictionModel(MODELS,config,TOOL);model.camera_mount_exempt_links=tuple(model.names)
        with self.assertRaises(RestrictionCollisionError) as caught:model.check(Q)
        self.assertEqual(caught.exception.detail['link'],'flange_camera')

    def test_environment_box_checks_camera(self):
        config=camera_config();base=RestrictionModel(MODELS,config,TOOL)
        position=(base.transforms(Q)[-1]@base.camera_origin)[:3,3]*1000
        config.update(enabled=True,boxes=[box(position,[1,1,1])])
        model=RestrictionModel(MODELS,config,TOOL);model.camera_mount_exempt_links=tuple(model.names)
        with self.assertRaises(RestrictionCollisionError) as caught:model.check(Q)
        self.assertEqual(caught.exception.detail['link'],'flange_camera')

    def test_camera_self_collision_remains_active_with_environment_disabled(self):
        config=camera_config();base=RestrictionModel(MODELS,config,TOOL)
        world=base.transforms(Q);idx=base.names.index('Link4')
        linkbox=world[base.slots[idx]]@base.origins[idx]
        center=linkbox[:3,3]+linkbox[:3,:3]@((base.lows[idx]+base.highs[idx])/2)
        local=world[-1][:3,:3].T@(center-world[-1][:3,3])
        config['camera']['center_mm']=(local*1000).tolist();config['camera']['size_mm']=[1,1,1]
        with self.assertRaises(RestrictionCollisionError) as caught:RestrictionModel(MODELS,config,TOOL).check(Q)
        self.assertEqual(caught.exception.detail['kind'],'camera_robot_self_collision')
        self.assertNotIn(caught.exception.detail['link'].split(' ↔ ')[-1],['Link7','Link8'])
        np.testing.assert_allclose(caught.exception.detail['center_mm'],center*1000,atol=1e-9)
        np.testing.assert_allclose(caught.exception.detail['attachment_center_flange_mm'],local*1000,atol=1e-9)
        self.assertFalse(np.allclose(caught.exception.detail['center_mm'],caught.exception.detail['attachment_center_flange_mm']))
        self.assertEqual(caught.exception.detail['frame'],'current_robot_base')
        self.assertEqual(caught.exception.detail['attachment_frame'],'flange')

    def test_box_disabled_and_camera_omitted_keeps_old_no_check_behavior(self):
        config=empty_config();config.update(enabled=False,boxes=[box([0,0,0])])
        result=RestrictionModel(MODELS,config,TOOL).check(Q)
        self.assertFalse(result['checked']);self.assertFalse(active_config(config))

    def test_cylinder_schema_and_frozen_summary_keep_historical_boxes_compatible(self):
        original=empty_config();original.update(enabled=True,boxes=[box([5000.,5000.,5000.])])
        self.assertEqual(RestrictionModel(MODELS,original,TOOL).summary()['checker'],WORKSPACE_CHECKER)
        self.assertNotIn('cylinders',normalize_config(original))
        config=dict(original,cylinders=[cylinder([5000.,5000.,5000.])])
        copy_config=copy.deepcopy(config)
        model=RestrictionModel(MODELS,config,TOOL);summary=model.summary()
        self.assertEqual(summary['checker'],CYLINDER_CHECKER)
        self.assertEqual((summary['enabled_point_count'],summary['enabled_box_count'],
            summary['enabled_cylinder_count'],summary['enabled_environment_count']),(0,1,1,2))
        self.assertEqual(summary['configured_cylinder_count'],1)
        self.assertEqual(model.check(Q)['enabled_cylinder_count'],1)
        for key,value in [('id','B1'),('center_mm',[True,0,0]),('rpy_deg',[0,float('inf'),0]),
                ('enabled',1),('radius_mm',False),('radius_mm',0.),('height_mm',-1.),('height_mm',float('nan'))]:
            invalid=copy.deepcopy(copy_config);invalid['cylinders'][0][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):normalize_config(invalid)
        config['cylinders'][0]['height_mm']=5.
        self.assertNotEqual(config_digest(config),summary['config_sha256'])
        self.assertEqual(model.config,normalize_config(copy_config))
        disabled=empty_config();disabled.update(enabled=False,cylinders=[cylinder([0,0,50])])
        self.assertFalse(active_config(disabled));self.assertFalse(RestrictionModel(MODELS,disabled,TOOL).check(Q)['checked'])
        disabled.update(enabled=True);disabled['cylinders'][0]['enabled']=False
        self.assertFalse(active_config(disabled));self.assertFalse(RestrictionModel(MODELS,disabled,TOOL).check(Q)['checked'])

    def test_circular_wall_caps_and_rotation_are_checked_as_finite_geometry(self):
        fixture=box_transform(cylinder([70,40,115],rpy=(15,89,30)))
        in_base=lambda p:fixture[:3,:3]@np.asarray(p)+fixture[:3,3]
        for a,b,expected in [
                ([0,0,-2],[0,0,2],0.),
                ([1.3,0,-2],[1.3,0,2],.3),
                ([-1,0,1.4],[1,0,1.4],.4),
                ([2,0,2],[3,0,2],np.sqrt(2))]:
            with self.subTest(a=a,b=b):
                distance=segment_cylinder_distance(in_base(a),in_base(b),fixture,1.,1.)
                self.assertLessEqual(distance,expected+1e-12)
                self.assertLessEqual(expected-distance,5e-8)
        body=fixture.copy();half=np.full(3,.05)
        body[:3,3]=in_base([.9,.9,0])
        self.assertGreater(obb_cylinder_gap(body,half,fixture,1.,1.),.20)
        body[:3,3]=in_base([0,0,1.2])
        self.assertAlmostEqual(obb_cylinder_gap(body,half,fixture,1.,1.),.15,places=8)
        body[:3,3]=in_base([0,0,1.05])
        self.assertAlmostEqual(obb_cylinder_gap(body,half,fixture,1.,1.),0.,places=8)
        body[:3,3]=in_base([.5,0,0])
        self.assertLess(obb_cylinder_gap(body,half,fixture,1.,1.),0.)

    def test_environment_cylinder_checks_base_brush_camera_and_interior(self):
        baseline=RestrictionModel(MODELS,camera_config(),TOOL)
        flange=baseline.transforms(Q)[-1]
        brush=(flange[:3,3]+flange[:3,2]*.36)*1000
        camera=(flange@baseline.camera_origin)[:3,3]*1000
        for center,link in [(np.array([0,0,50]),'base_link'),(brush,'brush_head'),(camera,'flange_camera')]:
            with self.subTest(link=link):
                config=camera_config(link=='flange_camera')
                config.update(enabled=True,cylinders=[cylinder(center,2.,5.,rpy=(45,20,80))])
                model=RestrictionModel(MODELS,config,TOOL)
                if link=='flange_camera':model.camera_mount_exempt_links=tuple(model.names)
                with self.assertRaisesRegex(RestrictionCollisionError,'限制圆柱碰撞') as caught:model.check(Q)
                detail=caught.exception.detail
                self.assertEqual((detail['kind'],detail['link'],detail['frame']),
                                 ('environment_cylinder',link,'current_robot_base'))
                self.assertEqual((detail['radius_mm'],detail['height_mm']),(2.,5.))
        first=np.array(Q);last=first.copy();first[0]-=20.;last[0]+=20.
        config=empty_config();config.update(enabled=True,cylinders=[cylinder(brush,2.,5.)])
        model=RestrictionModel(MODELS,config,TOOL)
        self.assertTrue(model.check(first)['checked'] and model.check(last)['checked'])
        with self.assertRaises(RestrictionCollisionError) as caught:model.check_edge(first,last)
        detail=caught.exception.detail
        self.assertEqual(detail['kind'],'environment_cylinder')
        self.assertGreater(detail['edge_sample_index'],0)
        self.assertLess(detail['edge_sample_index'],detail['edge_sample_count']-1)


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
