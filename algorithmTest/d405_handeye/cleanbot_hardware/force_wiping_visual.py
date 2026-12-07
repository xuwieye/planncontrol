"""Render payload for the original FK reference. No synthetic force data."""


def draft_view(draft):
    """Small render payload returned from worker, not logged or reimported."""
    if draft.get('schema')!='cleanbot.force_wiping_draft.v1' or draft.get('hardware_executable') is not False:
        raise ValueError('不是擦拭准备方案')
    return dict(source='draft_fk_reference_not_force_feedback',settings=draft['settings'],
        tool_tcp_mm_deg=draft['tool_tcp_mm_deg'],tool_geometry_mm=draft['tool_geometry_mm'],
        phases=[dict(name=phase['name'],contact=phase['contact'],
            tcp_matrices=[point['T_base_from_brush_tcp'] for point in phase['points']])
            for phase in draft['phases']])
