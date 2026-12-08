"""Variable TCP/body bindings and actual ground geometry; mock runtime only."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from scipy.spatial.transform import Rotation
from calib import trajectory_document as td
from cleanbot_hardware.tool_model import tool_envelope,tool_cylinders
from cleanbot_hardware.board_plan import GroundModel
from cleanbot_hardware.editor_program import export,digest
from cleanbot_hardware.client import load_program
from cleanbot_hardware.runtime_entry import audit_entry
from test_editor_handoff import fixture
from test_runtime_entry import EntryBackend


def customize(root,tool=None):
    models,path,report=fixture(root);source=Path(report['source']);doc=td.load_geometry_document(source)
    tcp=[.012,-.008,.17646,.1,-.2,.3]
    geometry=tool or dict(shaft_diameter=16.,head_diameter=40.,total_length=250.)
    doc.metadata['geometry_template']['settings'].update(tcp_pose=tcp,tool_geometry_mm=geometry)
    td.save_geometry(doc,source);report['source_sha256']=digest(source)
    report['settings'].update(tool_tcp_mm_deg=[*(np.array(tcp[:3])*1000),*np.rad2deg(tcp[3:])],tool_geometry_mm=copy.deepcopy(geometry))
    report['tool_envelope']=tool_envelope(geometry)
    path.write_text(json.dumps(report),encoding='utf-8')
    return models,path,report,doc


class Tests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def test_custom_tcp_and_body_roundtrip_to_entry_without_rewriting_joints(self):
        models,path,report,doc=customize(self.root)
        target=export(path,models);program,sha=load_program(target);captured=[]
        def factory(root,settings,cancel,**kwargs):
            captured.append(copy.deepcopy(settings));return EntryBackend()
        q=program['expected_start_joint_deg'].copy();q[0]+=.1
        audit=audit_entry(program,target,sha,q,backend_factory=factory)
        self.assertTrue(audit['passed']);self.assertEqual(captured[0]['tool_geometry_mm'],td.tool_geometry(doc))
        self.assertEqual(captured[0]['tool_tcp_mm_deg'],report['settings']['tool_tcp_mm_deg'])
        self.assertEqual(program['phases'][0]['waypoints_deg'],[r['joint_deg'] for r in report['rows']])
        project=self.root/'project.json';doc.save(project)
        self.assertEqual(td.tool_geometry(td.load_geometry_document(project)),td.tool_geometry(doc))
    def test_tcp_changes_do_not_shrink_the_body_to_the_tcp_length(self):
        models,path,report,doc=customize(self.root,dict(shaft_diameter=20.,head_diameter=50.,total_length=373.))
        target=export(path,models);program,_=load_program(target)
        self.assertEqual(program['tool_geometry_mm']['total_length'],373)
        self.assertAlmostEqual(program['tool_tcp_mm_deg'][2],176.46)
    def test_changed_source_tool_or_wrong_spheres_refused_even_with_updated_file_hash(self):
        models,path,report,doc=customize(self.root)
        report['settings']['tool_geometry_mm']['total_length']=300.
        path.write_text(json.dumps(report),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'工具实体尺寸'):export(path,models)
        report['settings']['tool_geometry_mm']=td.tool_geometry(doc)
        report['tool_envelope']['spheres'][0]['centre_flange_m'][2]+=.001
        path.write_text(json.dumps(report),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'包络'):export(path,models)
    def test_dynamic_ground_uses_new_tool_not_old_373mm_urdf_brush(self):
        origin=np.eye(4);origin[:3,:3]=Rotation.from_euler('x',180,degrees=True).as_matrix();origin[2,3]=.3
        identity=np.eye(4).tolist()
        data={'joints':[
            dict(parent='world',child='right_base_link',type='fixed',origin=identity),
            dict(parent='right_base_link',child='right_tool0',type='fixed',origin=origin.tolist()),
            dict(parent='right_tool0',child='right_brush_head',type='fixed',origin=identity)],
            'collision_bounds':[dict(link='right_brush_head',origin=identity,low=[-.025,-.025,.323],high=[.025,.025,.373])]}
        path=self.root/'bounds.json';path.write_text(json.dumps(data))
        with self.assertRaisesRegex(Exception,'Ground clearance'):GroundModel(path).check([0]*7)
        tool=dict(shaft_diameter=10.,head_diameter=20.,total_length=100.)
        clearance,lowest,_=GroundModel(path,tool_geometry_mm=tool).check([0]*7)
        self.assertAlmostEqual(clearance,200.);self.assertAlmostEqual(lowest,200.)
    def test_rotated_cylinder_ground_extent_matches_surface_samples(self):
        models,path,report,doc=customize(self.root);tool=td.tool_geometry(doc)
        model=GroundModel(models/'model_bounds.json',[0,0,2000,30,20,0],tool)
        q=report['seed_joint_deg'];clearance,_,flange=model.check(q);heights=[]
        for _,start,end,radius in tool_cylinders(tool):
            angle=np.linspace(0,2*np.pi,10001)
            for z in (start,end):
                local=np.column_stack([radius*np.cos(angle),radius*np.sin(angle),np.full(len(angle),z)])
                heights.extend((local@flange[:3,:3].T+flange[:3,3])[:,2])
        self.assertAlmostEqual(clearance,min(heights)*1000,places=5)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
