"""Configurable straight +flange-Z brush geometry. No device or TCP changes."""
import math
from numbers import Real

DEFAULT_TOOL_GEOMETRY = {'shaft_diameter': 20., 'head_diameter': 50., 'total_length': 373.}


def normalize_tool(tool):
    if not isinstance(tool, dict) or set(tool) != set(DEFAULT_TOOL_GEOMETRY):
        raise ValueError('工具实体尺寸须包含刷杆直径、刷头直径和总长（mm）')
    result = {}
    for name in DEFAULT_TOOL_GEOMETRY:
        value = tool[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError('刷杆/刷头直径和总长必须为大于0的有限数值（mm）')
        result[name] = float(value)
    if result['total_length'] < max(result['shaft_diameter'], result['head_diameter']):
        raise ValueError('工具总长不能小于刷杆或刷头直径')
    return result


def tool_cylinders(tool):
    """(name, start Z, end Z, radius) in flange metres, independent of TCP.

    Total length includes the head. The head's axial length equals its diameter,
    matching the existing straight-brush visualization and restriction model.
    """
    tool = normalize_tool(tool)
    length = tool['total_length'] / 1000
    head = tool['head_diameter'] / 2000
    return (('brush_shaft', 0., length - head, tool['shaft_diameter'] / 2000),
            ('brush_head', length - 2 * head, length, head))


def tool_envelope(tool):
    """Five SDK spheres conservatively contain BOTH flat-capped cylinders.

    Four equal axial shaft intervals plus one head interval. Each sphere has
    radius hypot(interval half-length, cylinder radius), enclosing every point
    in that interval, including cap rims. All centres are flange-relative.
    """
    tool = normalize_tool(tool)
    shaft, head = tool_cylinders(tool)
    spheres = []
    for body, count in ((shaft, 4), (head, 1)):
        name, start, end, radius = body
        step = (end - start) / count
        for index in range(count):
            spheres.append({'body': name, 'radius_m': math.hypot(step / 2, radius),
                'centre_flange_m': [0., 0., start + (index + .5) * step]})
    return {'model': 'straight_flange_z_two_cylinders_five_covering_spheres.v1',
        'frame': 'zero_tool_flange', 'tool_geometry_mm': tool,
        'tcp_applied_to_physical_geometry': False, 'spheres': spheres,
        'head_axial_length_mm': tool['head_diameter']}


def install_tool_envelope(algo, sphere_type, tool):
    """Configure an OFFLINE Algo instance and verify radius AND centre."""
    envelope = tool_envelope(tool)
    for index, row in enumerate(envelope['spheres']):
        sphere = sphere_type()
        sphere.radius = row['radius_m']; sphere.centrePoint[:] = row['centre_flange_m']
        status = algo.rm_algo_set_tool_envelope(index, sphere)
        if status is not None and status != 0:
            raise ValueError(f'离线工具包络设置失败：球{index}，返回码{status}')
        actual = algo.rm_algo_get_tool_envelope(index)
        readback = [float(actual.radius), *[float(v) for v in actual.centrePoint]]
        expected = [row['radius_m'], *row['centre_flange_m']]
        if len(readback) != 4 or not all(math.isfinite(v) for v in readback) or any(
                abs(a - b) > 1e-6 for a, b in zip(readback, expected)):
            raise ValueError(f'离线工具包络回读失败：球{index}，预期{expected}，回读{readback}')
    return envelope
