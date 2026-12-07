"""Read PLY (ASCII/LE/BE), XYZ/CSV/TXT and NPZ without camera/3D SDK dependencies."""
from pathlib import Path
import struct
import numpy as np
from .core import xyz_array

_TYPES = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
          'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
          'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
          'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}


def read_ply(path, include_faces=False):
    vertices = colors = None
    faces = []
    with open(path, 'rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('文件不是 PLY')
        fmt, elements, total_header = '', [], 0
        while True:
            line = stream.readline(8193)
            total_header += len(line)
            if not line or len(line) > 8192 or total_header > 1024 * 1024:
                raise ValueError('PLY 头损坏或过长')
            fields = line.decode('ascii').strip().split()
            if not fields:
                continue
            if fields[0] == 'end_header':
                break
            if fields[0] == 'format':
                fmt = fields[1]
            elif fields[0] == 'element':
                count = int(fields[2])
                if count < 0 or count > 50000000:
                    raise ValueError('PLY 元素数量超出支持范围')
                elements.append([fields[1], count, []])
            elif fields[0] == 'property':
                if not elements:
                    raise ValueError('PLY property 缺少 element')
                if fields[1] == 'list':
                    elements[-1][2].append((fields[4], fields[2], fields[3]))
                else:
                    elements[-1][2].append((fields[2], fields[1]))
        if fmt not in ('ascii', 'binary_little_endian', 'binary_big_endian'):
            raise ValueError('不支持的 PLY 编码')
        endian = '<' if fmt == 'binary_little_endian' else '>'
        for name, count, props in elements:
            if name == 'vertex':
                if any(len(p) != 2 for p in props):
                    raise ValueError('不支持含列表属性的 PLY vertex')
                names = [p[0] for p in props]
                if not all(axis in names for axis in ('x', 'y', 'z')) or count == 0:
                    raise ValueError('PLY 没有有效 XYZ 顶点')
                dtype = np.dtype([(n, endian + _TYPES[t]) for n, t in props])
                if fmt == 'ascii':
                    raw = np.loadtxt(stream, dtype=float, max_rows=count, ndmin=2)
                    if raw.shape != (count, len(props)):
                        raise ValueError('PLY 顶点数据不完整')
                    values = {n: raw[:, i] for i, n in enumerate(names)}
                else:
                    raw = np.fromfile(stream, dtype=dtype, count=count)
                    if len(raw) != count:
                        raise ValueError('PLY 顶点数据被截断')
                    values = {n: raw[n] for n in names}
                xyz = np.column_stack([values[n] for n in ('x', 'y', 'z')])
                rgb = (np.column_stack([values[n] for n in ('red', 'green', 'blue')])
                       if all(n in names for n in ('red', 'green', 'blue')) else None)
                if not include_faces:
                    return xyz, rgb
                vertices, colors = xyz, rgb
                continue
            if name == 'face' and include_faces:
                if len(props) != 1 or len(props[0]) != 3:
                    raise ValueError('网格面目前支持单一 vertex_indices 列表属性')
                prop = props[0]
                for _ in range(count):
                    if fmt == 'ascii':
                        row = [int(v) for v in stream.readline().split()]
                        if not row or len(row) != row[0] + 1:
                            raise ValueError('PLY 面数据损坏')
                        ids = row[1:]
                    else:
                        count_dtype = np.dtype(endian + _TYPES[prop[1]])
                        item_dtype = np.dtype(endian + _TYPES[prop[2]])
                        raw_count = stream.read(count_dtype.itemsize)
                        if len(raw_count) != count_dtype.itemsize:
                            raise ValueError('PLY 面数据被截断')
                        n = int(np.frombuffer(raw_count, dtype=count_dtype)[0])
                        if n < 0 or n > 1000000:
                            raise ValueError('PLY 多边形点数异常')
                        raw_face = stream.read(n * item_dtype.itemsize)
                        if len(raw_face) != n * item_dtype.itemsize:
                            raise ValueError('PLY 面数据被截断')
                        ids = np.frombuffer(raw_face, dtype=item_dtype).tolist()
                    for j in range(1, len(ids) - 1):
                        faces.append([ids[0], ids[j], ids[j + 1]])
                continue
            # Skip preceding elements safely. Faces after vertex need not be read: this is a point editor.
            if fmt == 'ascii':
                for _ in range(count):
                    if not stream.readline():
                        raise ValueError('PLY 数据截断')
            else:
                for _ in range(count):
                    for prop in props:
                        dt = np.dtype(endian + _TYPES[prop[1]])
                        value = stream.read(dt.itemsize)
                        if len(value) != dt.itemsize:
                            raise ValueError('PLY 数据截断')
                        if len(prop) == 3:
                            n = int(np.frombuffer(value, dtype=dt)[0])
                            if n < 0 or n > 10000000:
                                raise ValueError('PLY list 数量异常')
                            stream.seek(n * np.dtype(_TYPES[prop[2]]).itemsize, 1)
    if vertices is None:
        raise ValueError('PLY 缺少 vertex')
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('PLY 面的顶点索引越界')
    return vertices, colors, faces


def load_geometry(path, unit='m'):
    if Path(path).suffix.lower() != '.ply':
        xyz, rgb = load_cloud(path, unit)
        return xyz, rgb, None
    if unit not in ('m', 'mm'):
        raise ValueError('请明确点云单位 m 或 mm')
    xyz, rgb, faces = read_ply(path, include_faces=True)
    xyz = xyz_array(xyz) * (.001 if unit == 'mm' else 1)
    if rgb is not None:
        rgb = np.asarray(rgb, dtype=float)
        if not np.isfinite(rgb).all():
            raise ValueError('RGB 含非有限数字')
        if rgb.max(initial=0) <= 1:
            rgb *= 255
        rgb = np.clip(rgb, 0, 255).astype('uint8')
    return xyz, rgb, faces


def load_cloud(path, unit='m'):
    if unit not in ('m', 'mm'):
        raise ValueError('请明确指定点云单位：m 或 mm，不自动猜测')
    path = Path(path)
    rgb = None
    if path.suffix.lower() == '.ply':
        xyz, rgb = read_ply(path)
    elif path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as data:
            key = next((k for k in ('xyz', 'points', 'merged_xyz') if k in data), None)
            if key is None:
                raise ValueError('NPZ 缺少 xyz/points 数组')
            xyz = data[key].copy()
            if 'rgb' in data:
                rgb = data['rgb'].copy()
    else:
        raw = np.loadtxt(path, delimiter=',' if path.suffix.lower() == '.csv' else None, ndmin=2)
        xyz = raw[:, :3]
        if raw.shape[1] >= 6:
            rgb = raw[:, 3:6]
    xyz = xyz_array(xyz)
    if not len(xyz):
        raise ValueError('点云为空')
    if unit == 'mm':
        xyz /= 1000
    if rgb is not None:
        rgb = np.asarray(rgb, dtype=float)
        if rgb.shape != xyz.shape or not np.isfinite(rgb).all():
            raise ValueError('RGB 属性不完整或含非有限数字')
        if rgb.max(initial=0) <= 1:
            rgb = rgb * 255
        rgb = np.clip(rgb, 0, 255).astype('uint8')
    return xyz, rgb


def load_poly(path, unit='m'):
    if unit not in ('m', 'mm'):
        raise ValueError('轨迹单位必须是 m 或 mm')
    segments, current = [], []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines() + ['']:
        line = line.strip()
        if not line:
            if current:
                segments.append(xyz_array(current) * (.001 if unit == 'mm' else 1))
                current = []
        elif not line.startswith('#'):
            fields = line.replace(',', ' ').split()
            if len(fields) < 3:
                raise ValueError('POLY 行必须至少包含 XYZ')
            current.append([float(v) for v in fields[:3]])
    if not segments:
        raise ValueError('POLY 没有轨迹点')
    return segments
