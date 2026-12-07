"""Geometry-bound editor recovery and input presets. Never stores execution permission."""
import copy
import hashlib
import json
from pathlib import Path
from calib import ik_constraints as bounds
from calib import joint_preference as joints
from cleanbot_hardware.rxr75_singularity import MAX_SEGMENT_STEP_DEG, validate_max_segment_step_deg
from trajectory_editor.core import atomic_write

SCHEMA='cleanbot.ik_editor_preferences.v1'
CACHE_SCHEMA='cleanbot.ik_constraint_cache.v1'


def spec_digest(spec):
    return hashlib.sha256(json.dumps(spec,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validate_defaults(data):
    if data.get('schema')!=SCHEMA:raise ValueError('未知IK输入偏好格式')
    scope=data.get('scope')
    if scope not in ('selected','segment','all'):raise ValueError('无效容差应用范围')
    reference=data.get('position_reference')
    if reference not in ('flange','tcp'):raise ValueError('无效XYZ容差基准')
    if type(data.get('multiple_seeds')) is not bool:raise ValueError('多种子选项须为布尔值')
    cloud_mode=data.get('point_cloud_mode','automatic')
    if cloud_mode not in ('automatic','manual','disabled'):raise ValueError('无效配准点云检查方式')
    return {'schema':SCHEMA,'tolerance':bounds.validate_tolerance(data['tolerance']),
        'scope':scope,'position_reference':reference,'budget':bounds.validate_budget(data.get('budget')),
        'multiple_seeds':data['multiple_seeds'],'point_cloud_mode':cloud_mode,
        'max_segment_step_deg':validate_max_segment_step_deg(data.get('max_segment_step_deg',MAX_SEGMENT_STEP_DEG)),
        'joint_preference':joints.validate(data.get('joint_preference'))}


class Preferences:
    def __init__(self,data_root):
        self.root=Path(data_root);self.path=self.root/'ik_editor_preferences.json'

    def defaults(self):
        if not self.path.exists():
            return {'schema':SCHEMA,'tolerance':copy.deepcopy(bounds.ZERO),'scope':'all',
                'position_reference':'flange','budget':None,'multiple_seeds':True,
                'point_cloud_mode':'automatic','max_segment_step_deg':MAX_SEGMENT_STEP_DEG,
                'joint_preference':joints.validate()}
        return validate_defaults(json.loads(self.path.read_text(encoding='utf-8')))

    def _write(self,path,data):
        text=json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        if path.exists() and path.read_text(encoding='utf-8')==text:return
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic_write(path,text)

    def save_defaults(self,data):self._write(self.path,validate_defaults(data))

    def _cache_path(self,key):
        if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):raise ValueError('非法几何指纹')
        return self.root/'ik_constraint_cache'/(key+'.json')

    def save_constraints(self,key,baseline,spec):
        checked=bounds.validate_spec(spec,spec['point_counts'])
        if checked.get('nominal_geometry_sha256')!=key:raise ValueError('缓存容差与几何指纹不同')
        self._write(self._cache_path(key),{'schema':CACHE_SCHEMA,'geometry_key':key,
            'baseline_spec_digest':baseline,'constraints':checked})

    def constraints(self,key,baseline,counts):
        path=self._cache_path(key)
        if not path.exists():return None
        data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('schema')!=CACHE_SCHEMA or data.get('geometry_key')!=key:raise ValueError('容差恢复文件与几何不同')
        # A file with explicitly different stored tolerances wins over a stale
        # recovery entry, even when the coordinates happen to be identical.
        if data.get('baseline_spec_digest')!=baseline:return None
        spec=bounds.validate_spec(data['constraints'],counts)
        if spec.get('nominal_geometry_sha256')!=key:raise ValueError('恢复容差的名义轨迹不匹配')
        return spec
