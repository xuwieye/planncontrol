"""One-call editor-program validation with in-memory file freshness checks.

Every ``load`` performs the complete existing loader validation. Nothing is
persisted or shared between calls. ``verify`` hashes the original bound paths
and checks the in-memory dictionaries; it never repeats FK or model checking.
Cancellation is checked around each file/hash operation and the full loader.
The existing loader's individual validation call is not interruptible here.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .client import RobotError,load_program
from .editor_program import ASSETS,SCHEMA


def _cancelled(cancel):
    if cancel is not None and cancel():raise RobotError('程序准备已取消；未下发运动')


def _json_digest(value,cancel):
    _cancelled(cancel)
    try:
        raw=json.dumps(value,ensure_ascii=False,allow_nan=False,sort_keys=True,
            separators=(',',':')).encode('utf-8')
        result=hashlib.sha256(raw).hexdigest()
    except (TypeError,ValueError,UnicodeError) as error:
        raise RobotError('已验证程序/报告的内存内容无效：'+str(error)) from error
    _cancelled(cancel)
    return result


@dataclass(frozen=True)
class _BoundFile:
    path:Path
    resolved:Path
    digest:str

    def verify(self,cancel):
        _cancelled(cancel)
        try:
            if self.path.resolve(strict=True)!=self.resolved:
                raise RobotError('已验证文件路径被重定向：'+str(self.path))
            raw=self.path.read_bytes()
            _cancelled(cancel)
            actual=hashlib.sha256(raw).hexdigest()
            _cancelled(cancel)
            if self.path.resolve(strict=True)!=self.resolved:
                raise RobotError('校验期间文件路径被重定向：'+str(self.path))
        except RobotError:raise
        except (OSError,ValueError,RuntimeError) as error:
            raise RobotError('已验证文件变化或缺失：'+str(self.path)+'；'+str(error)) from error
        if actual!=self.digest:raise RobotError('已验证文件内容变化：'+str(self.path))
        _cancelled(cancel)


def _capture(path,cancel,expected=None,*,root=None):
    """Read one original path while retaining its resolved identity."""
    _cancelled(cancel)
    path=Path(path).absolute()
    try:
        resolved=path.resolve(strict=True)
        if root is not None and not resolved.is_relative_to(root):
            raise RobotError('检查包内容越过绑定目录：'+str(path))
        raw=path.read_bytes()
        _cancelled(cancel)
        actual=hashlib.sha256(raw).hexdigest()
        _cancelled(cancel)
        if path.resolve(strict=True)!=resolved:
            raise RobotError('读取期间文件路径被重定向：'+str(path))
    except RobotError:raise
    except (OSError,ValueError,RuntimeError) as error:
        raise RobotError('检查包内容变化或缺失：'+str(path)+'；'+str(error)) from error
    if expected is not None and actual!=expected:
        raise RobotError('检查包内容变化或缺失：'+str(path))
    _cancelled(cancel)
    return _BoundFile(path,resolved,actual),raw


def _relative(root,name,expected,cancel):
    # Match editor_program._asset's original relative-path contract. Resolving
    # an allowed relative name must still remain inside this exact bundle root.
    if not isinstance(name,str):raise RobotError('检查包引用必须为相对路径字符串')
    name=Path(name)
    if name.is_absolute() or '..' in name.parts:raise RobotError('检查包不允许绝对/上级引用')
    if not isinstance(expected,str):raise RobotError('检查包缺少绑定文件哈希')
    return _capture(root/name,cancel,expected,root=root)


def _parse(raw,label):
    try:value=json.loads(raw)
    except (ValueError,UnicodeError) as error:raise RobotError(label+' JSON无效：'+str(error)) from error
    if not isinstance(value,dict):raise RobotError(label+'必须为JSON对象')
    return value


@dataclass(frozen=True)
class ValidatedEditorBundle:
    """A frozen call binding; dictionary edits are rejected by ``verify``."""
    program:dict
    digest:str
    report:dict
    path:Path
    _files:tuple
    _program_digest:str
    _report_digest:str
    _cancel:object=None

    @classmethod
    def load(cls,path,cancel=None):
        _cancelled(cancel)
        primary,raw=_capture(path,cancel)
        original=_parse(raw,'关节程序')
        if original.get('schema')!=SCHEMA:raise RobotError('首点定位只接受⑥已检查关节程序')
        root=primary.resolved.parent
        evidence=original.get('evidence')
        if not isinstance(evidence,dict):raise RobotError('⑥关节程序缺少检查包绑定')
        report_file,report_raw=_relative(root,evidence.get('report'),evidence.get('report_sha256'),cancel)
        report=_parse(report_raw,'IK报告')
        geometry_file,_=_relative(root,evidence.get('geometry'),evidence.get('geometry_sha256'),cancel)
        models=report.get('model_sha256')
        if not isinstance(models,dict) or set(models)!=set(ASSETS):raise RobotError('模型绑定不完整')
        files=[primary,report_file,geometry_file]
        if 'point_cloud' in evidence:
            cloud=evidence['point_cloud']
            if not isinstance(cloud,dict):raise RobotError('⑥点云快照绑定无效')
            scene_file,_=_relative(root,cloud.get('path'),cloud.get('sha256'),cancel)
            files.append(scene_file)
        for name in ASSETS:
            model,_=_relative(root,'models/'+name,models[name],cancel)
            files.append(model)
        original_memory_digest=_json_digest(original,cancel)
        report_memory_digest=_json_digest(report,cancel)
        # Verify all earlier reads immediately before the sole full validation,
        # then again afterward; changed files never inherit the old result.
        for bound in files:bound.verify(cancel)
        _cancelled(cancel)
        program,digest=load_program(primary.path)
        _cancelled(cancel)
        for bound in files:bound.verify(cancel)
        if digest!=primary.digest or _json_digest(program,cancel)!=original_memory_digest:
            raise RobotError('完整校验期间关节程序变化，未复用结果')
        result=cls(program,digest,report,primary.resolved,tuple(files),
            original_memory_digest,report_memory_digest,cancel)
        return result.verify()

    def verify(self,*,program=None,path=None,digest=None):
        """Check this call's content/identity, with no full loader or FK calls."""
        _cancelled(self._cancel)
        if path is not None:
            try:resolved=Path(path).resolve(strict=True)
            except (OSError,TypeError,ValueError,RuntimeError) as error:
                raise RobotError('已验证程序调用路径无效：'+str(error)) from error
            if resolved!=self.path:raise RobotError('已验证程序与调用路径不一致')
        if digest is not None and digest!=self.digest:raise RobotError('已验证程序与调用哈希不一致')
        if program is not None and _json_digest(program,self._cancel)!=self._program_digest:
            raise RobotError('已验证程序与调用内存内容不一致')
        self._verify_memory()
        for bound in self._files:bound.verify(self._cancel)
        self._verify_memory()
        _cancelled(self._cancel)
        return self

    def _verify_memory(self):
        if _json_digest(self.program,self._cancel)!=self._program_digest:
            raise RobotError('已验证程序的内存内容已更改')
        if _json_digest(self.report,self._cancel)!=self._report_digest:
            raise RobotError('已验证报告的内存内容已更改')
