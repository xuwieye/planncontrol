"""Untrusted shape hints for previously prepared curves, never check evidence.

Every hinted control still has to match the independently signed CurveCache.
Hints only recover local tangent reductions without another full model scan.
"""
import hashlib
import json
import math
from pathlib import Path

from .continuous_curve_cache import canonical


def profile_key(context_bytes, velocity, acceleration, speed, jerk, period):
    def numbers(value):
        if isinstance(value, (int, float)):
            return [float(value)] * 7
        return [float(x) for x in value]
    return hashlib.sha256(context_bytes + canonical(dict(
        velocity=numbers(velocity), acceleration=numbers(acceleration),
        speed=speed, jerk=numbers(jerk), period=period))).hexdigest()


def read(root, key, points):
    if root is None:
        return None
    files=sorted(Path(root).glob('shape_'+key+'_*.json'),key=lambda p:p.name,reverse=True)
    for path in files[:32]:
        try:
            row=json.loads(path.read_text(encoding='utf-8'))
            values=row['tangent_scale']
            if (row.get('schema')!='cleanbot.curve_shape_hint.v1' or row.get('profile')!=key
                or not isinstance(values,list) or len(values)!=points
                or any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1 for x in values)):
                continue
            return values
        except (OSError,ValueError,TypeError,KeyError):
            continue
    return None


def save(root, key, scales):
    """Immutable hint files. Failure affects preparation speed, not cache proof."""
    if root is None:
        return None
    row=dict(schema='cleanbot.curve_shape_hint.v1',profile=key,tangent_scale=scales)
    raw=canonical(row);name='shape_'+key+'_'+hashlib.sha256(raw).hexdigest()+'.json'
    path=Path(root)/name
    try:
        with path.open('xb') as stream:
            stream.write(raw)
    except FileExistsError:
        pass
    except OSError as error:
        return str(error)
    return None
