"""Editable operator parameters; no controller changes or implicit approvals."""
import copy
import json
from pathlib import Path
from .client import RobotError,vector

DEFAULTS={'speed_limit_percent':100,'return_speed_percent':1,'program_speed_percent':1,
    'tool_tcp_mm_deg':[0,0,373,0,0,0],
    'tool_geometry_mm':{'shaft_diameter':20.,'head_diameter':50.,'total_length':373.},
    'base_installation_pose_mm_deg':[0,0,900,0,0,0],
    'measured_base_xyyaw_mm_deg':[-625,300,0]}


def validate(values):
    result=copy.deepcopy(values)
    if set(result)!=set(DEFAULTS):raise RobotError('Incomplete/unknown board parameter keys')
    for name in ['speed_limit_percent','return_speed_percent','program_speed_percent']:
        value=result[name]
        maximum=100
        if type(value) is not int or not 1<=value<=maximum:raise RobotError(f'速度设置必须为1～{maximum}%的整数：'+name)
    # speed_limit_percent is retained only to read older settings files.
    # Neither it nor a program's historical speed field limits API v now.
    for name,n in [('tool_tcp_mm_deg',6),('base_installation_pose_mm_deg',6),('measured_base_xyyaw_mm_deg',3)]:
        result[name]=vector(result[name],n,name)
    geometry=result['tool_geometry_mm']
    if set(geometry)!=set(DEFAULTS['tool_geometry_mm']):raise RobotError('工具几何参数不完整')
    numbers=vector([geometry[name] for name in ['shaft_diameter','head_diameter','total_length']],3,'工具尺寸mm')
    if min(numbers)<=0 or numbers[2]<max(numbers[:2]):raise RobotError('工具尺寸须为正数，且总长不小于直径')
    return result


def load(path):
    path=Path(path)
    return validate(json.loads(path.read_text(encoding='utf-8-sig'))) if path.is_file() else copy.deepcopy(DEFAULTS)


def save(path,values):
    path=Path(path);temporary=path.with_suffix('.json.pending')
    temporary.write_text(json.dumps(validate(values),ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)
