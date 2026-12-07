"""Persistent checks of exact curves; never stores start/dispatch authorization."""
import hashlib
import hmac
import importlib.util
import json
import os
from pathlib import Path
import secrets
import tempfile

SCHEMA='cleanbot.continuous_curve_cache.v1'


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def implementation_hashes():
    """Changes in checker/planner/dependencies invalidate the persistent results."""
    root=Path(__file__).resolve().parent.parent
    files=['cleanbot_hardware/continuous_curve_audit.py','cleanbot_hardware/continuous_curve_cache.py',
        'cleanbot_hardware/continuous_curve_preset.py',
        'cleanbot_hardware/continuous_joint_plan.py','cleanbot_hardware/timed_joint_plan.py',
        'cleanbot_hardware/editor_program.py','cleanbot_hardware/board_plan.py',
        'cleanbot_hardware/offline_kinematics.py','cleanbot_hardware/restriction_points.py',
        'calib/geometry_ik_audit.py','utils/transforms.py']
    hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
    spec=importlib.util.find_spec('Robotic_Arm')
    if spec is None or not spec.submodule_search_locations:raise RuntimeError('缺少官方离线SDK，不能复用缓存')
    package=Path(next(iter(spec.submodule_search_locations)))
    sdk={str(p.relative_to(package)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(package.rglob('*')) if p.is_file() and p.suffix in ('.py','.so','.dll')}
    if not sdk:raise RuntimeError('不能绑定官方SDK文件，不能复用缓存')
    return {'application':hashes,'official_sdk':sdk}


def context(digest,settings,options,models,backend,implementation):
    return canonical(dict(schema=SCHEMA,source_program_sha256=digest,settings=settings,
        options=options,model_sha256=models,backend=backend,audit_step_deg=.15,
        quantization_deg=.001,implementation=implementation))


class CurveCache:
    def __init__(self,root,context_bytes):
        self.root=Path(root);self.context=hashlib.sha256(context_bytes).hexdigest()
        self.path=self.root/(self.context+'.json');self.keys=set();self.dirty=False
        self.error=None;self.key=None;self.loaded=0
        try:
            self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
            keyfile=self.root/'key.bin'
            try:
                fd=os.open(keyfile,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            except FileExistsError:pass
            else:
                with os.fdopen(fd,'wb') as f:f.write(secrets.token_bytes(32))
            self.key=keyfile.read_bytes()
            if len(self.key)!=32:raise ValueError('缓存密钥长度错误')
            if self.path.exists():
                row=json.loads(self.path.read_text(encoding='utf-8'));signature=row.pop('hmac_sha256')
                if not hmac.compare_digest(signature,hmac.new(self.key,canonical(row),'sha256').hexdigest()):
                    raise ValueError('缓存摘要不匹配')
                if row.get('schema')!=SCHEMA or row.get('context_sha256')!=self.context:
                    raise ValueError('缓存版本/上下文不匹配')
                curves=row['passed_curve_sha256']
                if not isinstance(curves,list) or any(not isinstance(x,str) or len(x)!=64
                    or any(c not in '0123456789abcdef' for c in x) for x in curves):
                    raise ValueError('缓存曲线摘要无效')
                self.keys=set(curves);self.loaded=len(self.keys)
        except (OSError,ValueError,TypeError,KeyError) as error:
            self.error=str(error);self.keys=set()

    def contains(self,key):return (key.hex() if isinstance(key,bytes) else key) in self.keys

    def add(self,key):
        if isinstance(key,bytes):key=key.hex()
        if key not in self.keys:self.keys.add(key);self.dirty=True

    def save(self):
        if not self.dirty or self.key is None:return
        temporary=None
        try:
            row={'schema':SCHEMA,'context_sha256':self.context,'passed_curve_sha256':sorted(self.keys)}
            row['hmac_sha256']=hmac.new(self.key,canonical(row),'sha256').hexdigest()
            fd,temporary=tempfile.mkstemp(prefix='.curve-',suffix='.tmp',dir=self.root)
            with os.fdopen(fd,'wb') as f:f.write(canonical(row));f.flush();os.fsync(f.fileno())
            os.replace(temporary,self.path);self.dirty=False
        except OSError as error:self.error=str(error)
        finally:
            if temporary and Path(temporary).exists():Path(temporary).unlink()
