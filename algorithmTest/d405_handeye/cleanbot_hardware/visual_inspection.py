"""Passive visual evidence for ⑧. Geometry runs only after stopping the stream."""
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np


MAX_VIEWS = 8
MAX_STAT_SAMPLES = 8192
RANGE_M = (.15, 1.5)
ROI_M = .035


def _stats(values):
    if not len(values):
        return None
    q = np.percentile(values, (50, 90, 95, 100))
    return dict(zip(('median', 'p90', 'p95', 'max'), map(float, q)), count=len(values))


class Inspection:
    """One writer (depth worker), one reader after join. No reference lookup in flight."""
    def __init__(self, program, path, options, tcp):
        self.program, self.path, self.options = program, path, dict(options)
        self.flange_from_tcp = tcp
        self.poses, self.prefix = (), 0
        self.intrinsics = None
        self.last_stamp = None
        self.frames = self.paired = self.active = self.valid = self.depth_only = 0
        self.rejections, self.unpaired = Counter(), Counter()
        self.samples, self.keyframes = [], {}
        self.sample_stride = 1
        self.failure = None

    def start(self, poses, prefix):
        self.poses, self.prefix = poses, prefix

    def capture(self, row, depth, scale, measured_tcp, tcp_from_depth):
        if self.failure:
            return
        try:
            stamp = row['stamp_s']
            if not math.isfinite(stamp) or (self.last_stamp is not None and stamp <= self.last_stamp):
                return
            self.last_stamp = stamp
            self.frames += 1
            if not row.get('paired'):
                self.unpaired[row.get('reason', '时间未对齐')] += 1
                return
            self.paired += 1
            k = int(row['sample_index'])
            if not row.get('active') or not self.prefix <= k < len(self.poses)-1:
                return
            self.active += 1
            self.depth_only += int(bool(row.get('depth_only')))
            xy = row.get('offset_tool_mm') if row.get('valid') else None
            if xy is not None and len(xy) == 2 and all(map(math.isfinite, xy)):
                self.valid += 1
            else:
                xy = None
                self.rejections[row.get('reason', '未取得可信 XY')] += 1
            if (self.active - 1) % self.sample_stride == 0:
                if len(self.samples) == MAX_STAT_SAMPLES:
                    self.samples = self.samples[::2]
                    self.sample_stride *= 2
                self.samples.append((xy, row.get('residual_p90_mm'), row.get('inlier_fraction'),
                                     row.get('ring_median_z_mm'), row.get('depth_points')))
            # An unobservable XY shift (e.g. a plane) does not invalidate measured
            # depth. Keep one timed, native depth crop-free image per path interval.
            span = len(self.poses) - 1 - self.prefix
            progress = (k - self.prefix + .5) * MAX_VIEWS / span
            slot = min(MAX_VIEWS - 1, int(progress))
            score = abs(progress - slot - .5)
            if slot in self.keyframes and score >= self.keyframes[slot][0]:
                return
            step = max(1, math.ceil(depth.shape[1] / 240))
            image = depth[::step, ::step]
            if not np.any((image >= RANGE_M[0]/scale) & (image <= RANGE_M[1]/scale)):
                return
            self.keyframes[slot] = (score, k, stamp, measured_tcp @ tcp_from_depth, tcp_from_depth, step,
                                    float(scale), image.copy())
        except Exception as exc:
            self.failure = '采集报告数据失败，统计可能不完整。' + str(exc)

    def _views(self):
        from calib.reference_observations import DepthView
        views, records = [], []
        for slot, (_, k, stamp, pose, tool, step, scale, image) in sorted(self.keyframes.items()):
            depth = image.astype(np.float32) * scale
            depth[~((depth >= RANGE_M[0]) & (depth <= RANGE_M[1]))] = 0.
            intr = dict(self.intrinsics, h=depth.shape[0], w=depth.shape[1])
            for key in ('fx', 'fy', 'ppx', 'ppy'):
                intr[key] = float(intr[key]) / step
            name = f'frame_{slot+1:02d}'
            view = DepthView(name, pose, intr, depth, RANGE_M)
            # The template's z-buffer cannot account for the moving brush.
            # Mask its centre per view, allowing other angles to supply evidence.
            rows, cols = np.nonzero(depth)
            if not len(rows):
                continue
            rays = view.rays(np.column_stack((cols, rows)))
            points = rays * depth[rows, cols, None]
            if self.program.get('tool_geometry_mm'):
                from .tool_model import tool_cylinders
                flange = self.flange_from_tcp @ tool
                xyz = points @ flange[:3, :3].T + flange[:3, 3]
                r2 = np.sum(xyz[:, :2]**2, axis=1)
                mask = np.zeros(len(points), dtype=bool)
                for _, low, high, radius in tool_cylinders(self.program['tool_geometry_mm']):
                    mask |= ((xyz[:, 2] >= low-.005) & (xyz[:, 2] <= high+.005) &
                             (r2 <= (radius+.005)**2))
            else:
                tool_xy = points @ tool[:2, :3].T + tool[:2, 3]
                mask = np.sum(tool_xy**2, axis=1) < .030**2
            depth[rows[mask], cols[mask]] = 0.
            if not depth.any():
                continue
            views.append(view)
            records.append(dict(name=name, sample_index=k, stamp_s=stamp, pixel_stride=step,
                                masked_tool_pixels=int(mask.sum()),
                                valid_depth_pixels=int(np.count_nonzero(depth)),
                                T_base_from_depth=pose.tolist()))
        return views, records

    def statistics(self):
        xy = [s[0] for s in self.samples if s[0] is not None]

        def column(i, require_xy=False):
            return _stats([s[i] for s in self.samples if (not require_xy or s[0] is not None)
                           and s[i] is not None and math.isfinite(s[i])])

        return dict(frames=self.frames, paired=self.paired, active=self.active,
                    inactive=self.paired-self.active, valid_xy=self.valid, depth_only=self.depth_only,
                    xy_unobserved=self.active-self.valid, rejected=dict(self.rejections),
                    unpaired=dict(self.unpaired), sample_stride=self.sample_stride,
                    x_mm=_stats([x for x, _ in xy]), y_mm=_stats([y for _, y in xy]),
                    xy_mm=_stats([math.hypot(x, y) for x, y in xy]),
                    frame_p90_mm=column(1, True), inlier_fraction=column(2, True),
                    ring_median_z_mm=column(3), depth_points=column(4))

    def _compare(self, views, surface, result):
        from .visual_binding import resolve_reference
        trajectory = np.asarray(self.poses, dtype=float)[self.prefix:, :3]
        try:
            binding = resolve_reference(self.program, self.path, self.options)
        except ValueError as exc:
            result['warnings'].append(str(exc))
            binding = None
        if binding is not None:
            result['reference'] = {k: binding[k] for k in ('source', 'sha256', 'path')}
            transform = binding['base_from_reference']
            result['reference']['T_base_from_reference'] = transform.tolist()
            ref = binding['reference']
            if 'triangles' in ref:
                from .visual_mesh import evaluate_mesh
                return dict(evaluate_mesh(ref, transform, views, trajectory), method='point_to_mesh')
            from calib.cloud import transform as apply_transform
            cloud = apply_transform(ref['xyz'], transform)
        elif surface is not None:
            # This exact in-memory cloud was verified before starting. No unverified
            # template or transform is recovered from a changed file.
            cloud = surface._tree.data
            result['reference'] = dict(source='live_snapshot', sha256=result['session']['reference_sha256'])
        else:
            return None
        return _point_comparison(cloud, views, trajectory)

    def finish(self, folder, summary, report, surface, *, worker_alive=False):
        """Keep reporting failures local, including file and geometry errors."""
        try:
            if worker_alive:
                raise RuntimeError('视觉线程尚未释放，跳过检测报告')
            fields = ('mode', 'serial', 'handeye_sha256', 'reference_sha256', 'reference_source',
                      'pose_source', 'submitted', 'max_applied_mm', 'hardware_synchronized', 'error')
            session = {k: report.get(k) for k in fields}
            session['pose_source'] = session['pose_source'] or 'measured_tcp'
            session['registration_sha256'] = self.options.get('registration_sha256')
            completed = bool(summary.get('completed') and not summary.get('stop_errors')
                             and not summary.get('udp_restore_error'))
            session.update(phase_index=summary.get('phase_index'), program_sha256=summary.get('program_sha256'),
                           sent_samples=summary.get('sent_samples'), planned_samples=len(self.poses),
                           stop_reason=summary.get('failure_reason') or summary.get('error'),
                           tool_geometry_mm=self.program.get('tool_geometry_mm'))
            result = dict(schema='cleanbot.visual_inspection.v1', created=datetime.now().astimezone().isoformat(),
                          completed=completed, status='ready', session=session, program=str(self.path),
                          statistics=self.statistics(), keyframes=[], comparison=None, reference=None,
                          warnings=[], excluded_prefix_samples=int(self.prefix))
            for problem in (self.failure, report.get('error')):
                if problem:
                    result['status'] = 'error'
                    result['warnings'].append(problem)
            if summary.get('stop_errors') or summary.get('stop_error'):
                result['warnings'].append('设备退出异常，跳过配准。')
            elif self.keyframes:
                try:
                    views, result['keyframes'] = self._views()
                    if views:
                        result['comparison'] = self._compare(views, surface, result)
                    else:
                        result['warnings'].append('遮挡筛除后无有效深度。')
                except Exception as exc:
                    result['status'] = 'error'
                    result['warnings'].append('离线评价失败。' + str(exc))
            else:
                result['warnings'].append('执行段没有可配对的有效深度关键帧。')
            result['summary'], result['text'] = _describe(result)
            target = Path(folder).resolve() / 'visual_report.json'
            data = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
            with target.open('x', encoding='utf8') as f:
                f.write(data)
            report['inspection'] = dict(status=result['status'], summary=result['summary'],
                                        text=result['text'], path=str(target))
        except Exception as exc:
            report['inspection'] = dict(status='error', summary='未能保存检测报告',
                                        text='检测报告异常，精度未知。' + str(exc), path='')


def _point_comparison(cloud, views, trajectory):
    """Fallback only. Point fractions refer to samples, never visible surface area."""
    from scipy.spatial import cKDTree
    from calib.reference_mesh import _distances
    scene = np.vstack([v.measured() for v in views])
    path = cKDTree(trajectory)
    a = cKDTree(cloud).query(scene)[0]
    b = cKDTree(scene).query(cloud)[0]

    def evaluate(forward, reverse):
        if not len(reverse):
            return None
        d = _distances(forward[forward <= .025])
        d.update(kind='point_to_point', source_points=len(forward), evaluation_association_m=.025,
                 reference_samples=len(reverse), reference_within_10mm=float(np.mean(reverse <= .010)),
                 reverse_coverage=_distances(reverse[reverse <= .025]))
        return d

    return dict(method='point_to_point', metrics=evaluate(a, b), roi_radius_mm=35.,
                roi_metrics=evaluate(a[path.query(scene)[0] <= ROI_M], b[path.query(cloud)[0] <= ROI_M]),
                refined_metrics=None)

def _mm(value):
    return '未知' if value is None else f'{value:.2f} mm'


def _pct(value):
    return '未知' if value is None else f'{value:.1%}'


def _errors(d):
    if not d or not d.get('count'):
        return '未知（无可靠对应点）'
    values = ' / '.join(f'{d[k + "_mm"]:.2f}' for k in ('median', 'p90', 'p95', 'max'))
    return f'{values} mm（{d["count"]} 点）'


def _section(title, data):
    if not data:
        return [title + '  未知（缺少区域或模板支撑）']
    lines = [title + '  ' + _errors(data)]
    if data.get('count'):
        lines.append('  仅对应点中 ≤5 / 10 / 20 mm  ' +
                     ' / '.join(_pct(data.get(f'within_{i}mm')) for i in (5, 10, 20)))
        lines.append(f'  候选实测点 {data.get("source_points", "未知")}    关联门限 '
                     + _mm(data['evaluation_association_m']*1000))
        if data['count'] < 100:
            lines.append('  对应点少于 100 个，样本有限。')
    reverse = data.get('reverse_coverage') or {}
    if data.get('kind') == 'point_to_point':
        lines.append('  参考点中距实测云 ≤10 mm 的比例  ' + _pct(data['reference_within_10mm']))
    else:
        lines.append('  模板面积估计    理论可见 ' + _pct(reverse.get('theoretical_visible_area_fraction'))
                     + '    视野外或自遮挡 ' + _pct(reverse.get('outside_view_or_self_occluded_area_fraction')))
        lines.append('  实际观测 ' + _pct(reverse.get('observed_area_fraction'))
                     + '    未知 ' + _pct(reverse.get('unknown_area_fraction'))
                     + '    可见但缺深度 ' + _pct(reverse.get('visible_missing_depth_area_fraction'))
                     + '    深度不符 ' + _pct(reverse.get('visible_depth_disagreement_area_fraction')))
        lines.append('  理论可见面中距实测云 ≤10 mm 的比例  ' + _pct(reverse.get('visible_within_10mm')))
    lines.append('  反向距离（模板 → 实测云）  ' + _errors(reverse))
    if data.get('unavailable_reason'):
        lines.append('  ' + data['unavailable_reason'])
    return lines


def _describe(result):
    s, session = result['statistics'], result['session']
    fit, ref = result['comparison'], result['reference']
    xy = s['xy_mm'] or {}
    brief = '执行完成' if result['completed'] else '执行未完成或退出异常'
    mode = '普通 CANFD' if session['pose_source'] == 'measured_udp_joints_fk' else '力控擦拭'
    action = '仅观测' if session['mode'] == 'observe' else '视觉纠偏'
    scope = '全程序' if session['phase_index'] is None else f'第 {session["phase_index"]+1} 段'
    lines = [f'Gemini 336L 视觉检测    {mode} · {action}    {brief}', result['created'],
             f'{scope}    已发送 / 计划样本  {session["sent_samples"]} / {session["planned_samples"]}',
             '执行程序  ' + result['program'], '', '一  实时检测（按不同相机帧统计）',
             f'深度 {s["frames"]} 帧    位姿配对 {s["paired"]} 帧    非执行段或未接触 {s["inactive"]} 帧',
             f'执行段已配对 {s["active"]} 帧    有效 XY {s["valid_xy"]} 帧    XY 未知 {s["xy_unobserved"]} 帧']
    brief += f' · 有效 XY {s["valid_xy"]}/{s["active"]} 帧' if s['active'] else ' · 无执行段配对帧'
    if xy:
        lines.extend(['工具坐标系下的表面偏移    X 中位数 ' + _mm(s['x_mm']['median'])
                      + '    Y 中位数 ' + _mm(s['y_mm']['median']),
                      'XY 幅值    中位数 / P90 / P95 / 最大值  '
                      + ' / '.join(f'{xy[k]:.2f}' for k in ('median', 'p90', 'p95', 'max')) + ' mm',
                      '有效帧局部点到平面残差 P90 的中位数  ' + _mm((s['frame_p90_mm'] or {}).get('median'))
                      + '    内点率中位数 ' + _pct((s['inlier_fraction'] or {}).get('median'))])
    else:
        lines.append('实时 XY 偏移未知。')
    if s['depth_only']:
        lines.append('仅深度帧的刷头环带 Z 中位数  ' + _mm((s['ring_median_z_mm'] or {}).get('median'))
                     + '（无法据此判断接触误差）')
    if session['mode'] == 'correct':
        lines.append('已提交纠偏 ' + str(session['submitted']) + ' 次    最大已施加纠偏指令 '
                     + _mm(session['max_applied_mm']))
    if s['sample_stride'] > 1:
        lines.append(f'分位数每 {s["sample_stride"]} 帧抽样一次，帧计数使用全量。')
    for label, reasons in [('未配对', s['unpaired']), ('XY 无效', s['rejected'])]:
        for reason, count in reasons.items():
            lines.append(f'{label}  {count} 帧    {reason}')
    lines.extend(['', '二  执行后复核（实测点云固定，原配准位姿优先）',
                  f'沿计划 TCP 轨迹抽取 {len(result["keyframes"])} 个实测视角，最多 {MAX_VIEWS} 个。'
                  '相机与反馈按主机时间配对，无硬件同步。',
                  ('按工具实体尺寸外扩 5 mm，剔除刷杆和刷头点。' if session['tool_geometry_mm']
                   else '无工具实体尺寸，剔除距 TCP 轴线 30 mm 以内的点。'),
                  '覆盖率仅代表所取视角。轨迹区按所选计划范围计算，包含中止后未执行的部分。'])
    if ref:
        source = {'program_snapshot':'⑥绑定快照及原模板', 'program_geometry':'⑥轨迹几何绑定',
                  'registration':'⑤配准结果', 'registration_aligned_vertices':'旧版⑤配准结果（已核对顶点，原面拓扑无法追溯）',
                  'external_snapshot':'外选⑥快照及原模板', 'live_snapshot':'实时筛选后的参考点云（降采样和法向筛选）'}.get(ref['source'])
        lines.append('依据  ' + (source or ref['source']) + '    ' + ref.get('path', ''))
    if fit:
        mesh = fit['method'] == 'point_to_mesh'
        method = '可见区 Point-to-Mesh' if mesh else 'Point-to-Point'
        original = fit['metrics']
        brief += ' · ' + method + ' P95 ' + _mm(original.get('p95_mm'))
        if not mesh:
            lines.append('仅有点云。按 25 mm 邻域统计点到点距离，Mesh 误差及可见面积未知。')
        lines.append('距离顺序    中位数 / P90 / P95 / 最大值')
        lines.extend(_section('原始 ' + method, original))
        lines.extend(_section('原始轨迹周围 35 mm', fit.get('roi_metrics')))
        if mesh:
            roi = (fit.get('roi_metrics') or {}).get('reverse_coverage') or {}
            brief += ' · 轨迹区未知 ' + _pct(roi.get('unknown_area_fraction'))
            lines.extend(['', '三  有界精修（仅供对比）', fit['refinement_status']])
            if fit.get('refined_metrics'):
                lines.append(f'模板平移 {_mm(fit["refinement_translation_mm"])}    旋转 {fit["refinement_rotation_deg"]:.3f}°'
                             f'    轨迹最大变化 {_mm(fit["max_trajectory_shift_mm"])}')
                lines.extend(_section('精修后残差', fit['refined_metrics']))
    else:
        brief += ' · 可见区误差未知'
        lines.append('未取得可核验的模板与观测组合，Mesh 误差、覆盖率和轨迹区精度未知。')
    if session['stop_reason']:
        lines.append('执行停止原因  ' + str(session['stop_reason'])[:500])
    lines.extend(['提示  ' + warning for warning in result['warnings']])
    lines.extend(['', '以上为观测到的表面偏移与几何残差，不能证明刷头贴合或清洁达标。',
                  '未观测区域按未知处理。离线复核不改动轨迹、手眼标定、⑤配准结果或控制指令。'])
    return brief, '\n'.join(lines)
