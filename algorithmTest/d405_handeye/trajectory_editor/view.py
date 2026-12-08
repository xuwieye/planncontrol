"""Software-rendered Qt viewport. Left authors, middle orbits, right pans."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
from PyQt5.QtCore import QEvent, QLineF, QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QWidget
from . import render
from .coverage import disk_rings, preview_disks


class EditorView(QWidget):
    point_added = pyqtSignal(object)
    point_selected = pyqtSignal(int, int)
    point_moved = pyqtSignal(int, int, object)
    point_rotated = pyqtSignal(int, int, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(460, 340)
        self.points = np.empty((0, 3))
        self.colors = None
        self.mesh = None
        self.faces = None
        self.show_mesh = True
        self.segments = []
        self.selected = (0, -1)
        self.mode = 'orbit'
        self.rotation_axis = 2
        self.translation_axis = None
        self.show_frames = True
        self.frame_length = .03
        self.coordinate_frame_name = None
        self.show_coverage = self.show_sweep = False
        self.coverage_alpha = 71
        self._coverage_key = self._coverage_layer = None
        self._coverage_capped = False
        self.camera = render.OrbitCamera()
        self._display = np.empty((0, 3))
        self._display_rgb = None
        self._drag = None
        self._preview = None
        self._cache = None
        # Display-only current-Base restrictions.  Cloud and trajectory data are
        # never transformed or modified by this overlay.
        self.restriction_config = None
        self.restriction_spheres = []
        self.restriction_boxes = []
        self.restriction_cylinders = []
        self.flange_pose = None
        self.camera_box = None
        self._draft_region = self._draft_camera = None
        self._selected_restriction = None
        self._display_to_flange = None
        self._tool_body = self._draft_tool_body = None
        self.tool_wire = []
        self.ground = None
        self.setFocusPolicy(Qt.StrongFocus)

    def set_restriction_points(self, config):
        """Display canonical Base/mm forbidden regions, without device I/O.

        All three great circles show the effective radius (radius + clearance).
        Disabled entries remain gray and explicitly labelled as not checked.
        An empty/None config has no effect on the normal editor's appearance.
        """
        if config is None:
            normalized = None
            spheres,boxes,cylinders = [],[],[]
        else:
            # The collision module is offline-only; revalidate so a caller cannot
            # silently display camera/world coordinates as robot Base values.
            from cleanbot_hardware.restriction_points import normalize_config
            normalized = normalize_config(config)
            clearance=normalized['clearance_mm'];enabled=normalized['enabled']
            spheres = [self._sphere_overlay(row,clearance,enabled)
                       for row in normalized['points']]
            boxes = [dict(id=row['id'],label=row['label'],active=enabled and row['enabled'],
                         vertices=self.box_vertices(row['center_mm'],row['size_mm'],row['rpy_deg'],clearance_mm=clearance))
                     for row in normalized.get('boxes',[])]
            cylinders = [self._cylinder_overlay(row,clearance,enabled) for row in normalized.get('cylinders',[])]
        # Validation/build finishes before replacing a previously valid overlay.
        self.restriction_config = normalized
        self.restriction_spheres = spheres
        self.restriction_boxes = boxes
        self.restriction_cylinders = cylinders
        self._update_camera_box()
        self.update()

    @staticmethod
    def _sphere_overlay(row, clearance_mm, enabled):
        angle = np.linspace(0., 2 * np.pi, 49)
        circle = np.column_stack([np.cos(angle), np.sin(angle)])
        center = np.asarray(row['center_mm'], float) / 1000
        radius = (row['radius_mm'] + clearance_mm) / 1000
        rings = []
        for axes in ((0, 1), (0, 2), (1, 2)):
            ring = np.tile(center, (len(circle), 1))
            ring[:, axes] += circle * radius
            rings.append(ring)
        return dict(id=row['id'], label=row['label'], center_m=center, radius_m=radius,
                    active=enabled and row['enabled'], rings=np.asarray(rings))

    @staticmethod
    def _cylinder_overlay(row,clearance_mm,enabled):
        angle=np.linspace(0.,2*np.pi,49)
        circle=np.column_stack((np.cos(angle),np.sin(angle)))
        center=np.asarray(row['center_mm'],float)/1000
        rotation=Rotation.from_euler('xyz',row['rpy_deg'],degrees=True)
        radius=row['radius_mm']/1000
        half_height=row['height_mm']/2000

        def rings(extra):
            xy=circle*(radius+extra)
            local=[np.column_stack((xy,np.full(len(xy),side*(half_height+extra)))) for side in (-1,1)]
            return rotation.apply(np.asarray(local).reshape(-1,3)).reshape(2,len(circle),3)+center

        nominal=rings(0.)
        clearance=rings(clearance_mm/1000) if clearance_mm else None
        fit_rings=nominal if clearance is None else clearance
        return dict(id=row['id'],label=row['label'],active=enabled and row['enabled'],shape='cylinder',
                    center_m=center,radius_mm=row['radius_mm'],height_mm=row['height_mm'],rings=nominal,
                    clearance_rings=clearance,vertices=fit_rings.reshape(-1,3))

    def set_restriction_preview(self, *, region=None, camera=None, selected_id=None, clearance_mm=0.):
        """Show unsaved form values without replacing the saved collision scene."""
        self._selected_restriction = selected_id
        self._draft_camera = camera
        self._draft_region = None
        if region is not None:
            if 'size_mm' in region:
                draft = dict(id='', label='禁区草稿', active=region['enabled'],
                             vertices=self.box_vertices(region['center_mm'], region['size_mm'], region['rpy_deg'],
                                                        clearance_mm=clearance_mm))
            elif 'height_mm' in region:
                draft = self._cylinder_overlay(region,clearance_mm,True)
                draft.update(id='',label='圆柱禁区草稿')
            else:
                draft = self._sphere_overlay(region, clearance_mm, True)
                draft.update(id='', label='禁区草稿')
            self._draft_region = dict(draft, draft=True)
        self.update()

    @staticmethod
    def box_vertices(center_mm,size_mm,rpy_deg,*,clearance_mm=0.,parent=None):
        """Eight OBB vertices in Base metres; inputs are centre/full dimensions."""
        signs=np.asarray([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                          [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])
        local=signs*(np.asarray(size_mm,float)/2+clearance_mm)/1000
        rotation=Rotation.from_euler('xyz',rpy_deg,degrees=True).as_matrix()
        points=local@rotation.T+np.asarray(center_mm,float)/1000
        return points if parent is None else points@parent[:3,:3].T+parent[:3,3]

    def set_flange_pose(self,pose,*,display_to_flange=None):
        """Display attachment from an explicit zero-tool flange pose, never TCP."""
        if pose is None:self.flange_pose=None
        else:
            value=np.asarray(pose,float)
            if value.shape!=(4,4) or not np.isfinite(value).all():raise ValueError('相机显示需要有限法兰4x4位姿')
            self.flange_pose=value.copy()
        self._display_to_flange=display_to_flange
        self._update_camera_box()
        self.tool_wire=self.tool_body_wire(self._tool_body,self.flange_pose)
        self.update()

    def displayed_flange_pose(self):
        """Follow an uncommitted viewport drag in the active display coordinates."""
        if (self._preview is None or self._display_to_flange is None
                or self._preview[:2] != self.selected):
            return self.flange_pose
        _, _, point, quat = self._preview
        pose=np.eye(4);pose[:3,:3]=Rotation.from_quat(quat).as_matrix();pose[:3,3]=point
        return pose@self._display_to_flange

    @staticmethod
    def tool_body_wire(tool, flange):
        """Wire of the physical brush cylinders in Base metres."""
        if tool is None or flange is None:return []
        from cleanbot_hardware.tool_model import tool_cylinders
        lines=[]
        angle=np.linspace(0,2*np.pi,25)
        for name,start,end,radius in tool_cylinders(tool):
            rings=[]
            for z in (start,end):
                local=np.column_stack([radius*np.cos(angle),radius*np.sin(angle),np.full(len(angle),z)])
                rings.append(local@flange[:3,:3].T+flange[:3,3])
            color=(245,186,66) if name=='brush_shaft' else (78,209,180)
            for ring in rings:lines.extend((a,b,color) for a,b in zip(ring[:-1],ring[1:]))
            lines.extend((rings[0][i],rings[1][i],color) for i in (0,6,12,18))
        return lines

    def set_tool_body(self,tool,*,preview=None):
        self.tool_wire=self.tool_body_wire(tool,self.flange_pose)
        self._tool_body=tool
        self._draft_tool_body=preview if preview!=tool else None
        self.update()

    def set_ground_grid(self,lines):
        self.ground=lines
        self.update()

    def _camera_overlay(self,config,pose,*,draft=False):
        if config is None or pose is None:return None
        return dict(id='' if draft else 'camera', label='相机包络草稿' if draft else '法兰相机包络',
                    active=config['enabled'], draft=draft,
                    vertices=self.box_vertices(config['center_mm'],config['size_mm'],config['rpy_deg'],parent=pose))

    def _update_camera_box(self):
        self.camera_box=self._camera_overlay((self.restriction_config or {}).get('camera'),self.flange_pose)

    def _draw_box(self,painter,box,color):
        vertices=box['vertices'];uv,depth,valid=self.project(vertices)
        draft=box.get('draft',False)
        pen=QPen(color,3 if box['id']==self._selected_restriction else 2 if box['active'] or draft else 1)
        if not box['active'] or draft:pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        fill=QColor(color);fill.setAlpha(22 if box['active'] else 8);painter.setBrush(fill)
        faces=((0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5))
        for face in sorted(faces,key=lambda f:-float(np.mean(depth[list(f)]))):
            if valid[list(face)].all():painter.drawPolygon(QPolygonF([QPointF(*uv[i]) for i in face]))
        painter.setBrush(Qt.NoBrush)
        for i in range(8):
            for bit in (1,2,4):
                j=i^bit
                if i<j and valid[i] and valid[j]:painter.drawLine(QPointF(*uv[i]),QPointF(*uv[j]))
        center,_,shown=self.project([vertices.mean(axis=0)])
        if shown[0]:
            label=(box['label']+' '+box['id']).strip()
            if not box['active'] and not draft:label+=' · 未启用/不检查'
            painter.drawText(QPointF(center[0,0]+8,center[0,1]-10),label)

    def _draw_rings(self,painter,rings):
        uv,_,valid=self.project(rings.reshape(-1,3))
        uv=uv.reshape(*rings.shape[:2],2)
        valid=valid.reshape(rings.shape[:2])
        for line,mask in zip(uv,valid):
            if mask.all():
                painter.drawPolyline(QPolygonF([QPointF(*point) for point in line]))
            else:
                for i in np.flatnonzero(mask[:-1]&mask[1:]):
                    painter.drawLine(QPointF(*line[i]),QPointF(*line[i+1]))
        return uv,valid

    def _draw_cylinder(self,painter,cylinder):
        draft=cylinder.get('draft',False)
        selected=cylinder['id']==self._selected_restriction
        active=cylinder['active']
        color=QColor('#ffd175' if draft or selected and active else '#ff5d66' if active else '#87929e')
        pen=QPen(color,3 if selected else 2 if active or draft else 1)
        if draft or not active:pen.setStyle(Qt.DashLine)
        painter.setPen(pen);painter.setBrush(Qt.NoBrush)

        def sides(rings):
            uv,valid=self._draw_rings(painter,rings)
            for i in (0,12,24,36):
                if valid[:,i].all():painter.drawLine(QPointF(*uv[0,i]),QPointF(*uv[1,i]))

        sides(cylinder['rings'])
        if cylinder['clearance_rings'] is not None:
            painter.setPen(QPen(color,1,Qt.DotLine))
            sides(cylinder['clearance_rings'])
        center,_,valid=self.project([cylinder['center_m']])
        if valid[0]:
            name='圆柱禁区草稿' if draft else f'圆柱 {cylinder["id"]} {cylinder["label"]}'.strip()
            label=f'{name} · R {cylinder["radius_mm"]:g} / H {cylinder["height_mm"]:g} mm'
            if cylinder['clearance_rings'] is not None:label+=' · 点线为保守净空轮廓'
            if not active and not draft:label+=' · 未启用/不检查'
            painter.setPen(QPen(color,1))
            painter.drawText(QPointF(center[0,0]+8,center[0,1]-8),label)

    def _draw_restriction_points(self, painter, *, show_camera=True):
        """Reusable overlay hook for subclasses with their own paintEvent."""
        attachment=self.displayed_flange_pose()
        camera=self.camera_box
        if show_camera and attachment is not self.flange_pose:
            camera=self._camera_overlay((self.restriction_config or {}).get('camera'),attachment)
        draft_camera=self._camera_overlay(self._draft_camera,attachment,draft=True) if show_camera else None
        draft=self._draft_region or {}
        draft_cylinder=draft if draft.get('shape')=='cylinder' else None
        draft_box=draft if 'vertices' in draft and draft_cylinder is None else None
        draft_sphere=draft if 'rings' in draft and draft_cylinder is None else None
        have_regions=bool(self.restriction_spheres or self.restriction_boxes or self.restriction_cylinders)
        if not have_regions and not draft and not (show_camera and (camera or draft_camera)):
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        for sphere in self.restriction_spheres+([draft_sphere] if draft_sphere else []):
            active = sphere['active']
            draft=sphere.get('draft',False)
            selected=sphere['id']==self._selected_restriction
            color = QColor('#ffd175' if draft or selected and active else '#ff5d66' if active else '#87929e')
            pen = QPen(color, 3 if selected else 2 if active or draft else 1)
            if not active or draft:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            # Project all rings in one batch; cached Base-space vertices only
            # depend on the configuration, not the view role, world mount or TCP.
            self._draw_rings(painter,sphere['rings'])
            center, _, shown = self.project([sphere['center_m']])
            if shown[0]:
                painter.setPen(QPen(color, 1))
                painter.setBrush(color)
                painter.drawEllipse(QPointF(*center[0]), 4, 4)
                radius_mm = sphere['radius_m'] * 1000
                prefix='禁区草稿' if draft else f'限制 {sphere["id"]}'
                label = f'{prefix} · R={radius_mm:g}mm（含余量）'
                if not active and not draft:
                    label += ' · 未启用/不检查'
                painter.drawText(QPointF(center[0, 0]+8, center[0, 1]-8), label)
        for box in self.restriction_boxes:
            color='#ffd175' if box['id']==self._selected_restriction else '#ff5d66'
            self._draw_box(painter,box,QColor(color if box['active'] else '#87929e'))
        for cylinder in self.restriction_cylinders:self._draw_cylinder(painter,cylinder)
        if draft_box:self._draw_box(painter,draft_box,QColor('#ffd175'))
        if draft_cylinder:self._draw_cylinder(painter,draft_cylinder)
        if show_camera and camera:
            self._draw_box(painter,camera,QColor('#42dce8' if camera['active'] else '#87929e'))
        if draft_camera:self._draw_box(painter,draft_camera,QColor('#ffd175'))
        if have_regions and not self.restriction_config['enabled']:
            painter.setPen(QColor('#a7b1bf'))
            painter.drawText(14, self.height()-16, '环境禁区总开关关闭：灰色区域不参与检查')
        painter.restore()

    def set_cloud(self, xyz, rgb=None, fit=True, faces=None):
        self.points = np.asarray(xyz, dtype=float).reshape(-1, 3)
        self.colors = rgb
        self.faces = faces
        self.mesh = None
        if faces is not None and len(faces):
            from .mesh import MeshSurface
            self.mesh = MeshSurface(self.points, faces)
        idx = render.display_indices(len(self.points), 150000)
        self._display = self.points[idx]
        self._display_rgb = (render.height_colors(self._display[:, 2]) if rgb is None
                             else np.asarray(rgb)[idx])
        if fit:
            self.fit_view()
        self.invalidate()

    def set_segments(self, segments, selected):
        self.cancel_drag()
        self.segments, self.selected = segments, selected
        self._coverage_key = None
        self.update()

    def set_coverage_display(self,disks,sweep,opacity):
        self.show_coverage=disks
        self.show_sweep=sweep
        self.coverage_alpha=round(opacity*255)
        self.update()

    def invalidate(self):
        self._cache = None
        self.update()

    def fit_view(self):
        self.cancel_drag()
        arrays = [self.points] + [s.xyz for s in self.segments if len(s.xyz)]
        if self.coordinate_frame_name:
            arrays.append(np.vstack((np.zeros(3),np.eye(3)*.07)))
        arrays.extend(np.vstack([sphere['center_m'] + np.eye(3) * sphere['radius_m'],
                                 sphere['center_m'] - np.eye(3) * sphere['radius_m']])
                      for sphere in self.restriction_spheres)
        arrays.extend(box['vertices'] for box in self.restriction_boxes)
        arrays.extend(cylinder['vertices'] for cylinder in self.restriction_cylinders)
        if self.camera_box is not None:arrays.append(self.camera_box['vertices'])
        if self._draft_region:
            vertices=self._draft_region.get('vertices')
            if vertices is None:vertices=self._draft_region['rings'].reshape(-1,3)
            arrays.append(vertices)
        camera=self._camera_overlay(self._draft_camera,self.flange_pose,draft=True)
        if camera:arrays.append(camera['vertices'])
        for wire in (self.tool_wire,self.tool_body_wire(self._draft_tool_body,self.flange_pose)):
            if wire:arrays.append(np.asarray([(a,b) for a,b,_ in wire]).reshape(-1,3))
        points = np.vstack(arrays)
        if len(points):
            self.camera = render.fit_camera(points, percentiles=(0, 100))
        self.invalidate()

    def preset(self, name):
        self.cancel_drag()
        if name == 'top':
            self.camera.yaw_deg, self.camera.pitch_deg = -90, 89
        elif name == 'front':
            self.camera.yaw_deg, self.camera.pitch_deg = -90, 0
        elif name == 'side':
            self.camera.yaw_deg, self.camera.pitch_deg = 0, 0
        else:
            self.camera.yaw_deg, self.camera.pitch_deg = -55, 30
        self.invalidate()

    def project(self, points):
        return render.project_points(points, self.camera, (self.width(), self.height()))

    def _pick_cloud(self, pos):
        if self.mesh is not None:
            focal = render.focal_px((self.width(), self.height()), self.camera.fov_deg)
            direction = np.array([(pos.x() - self.width() / 2) / focal,
                                  (pos.y() - self.height() / 2) / focal, 1.])
            direction = self.camera.view()[:3, :3].T @ direction
            return self.mesh.ray(self.camera.eye(), direction / np.linalg.norm(direction))
        if not len(self._display):
            return None
        uv, depth, valid = self.project(self._display)
        delta = np.linalg.norm(uv - [pos.x(), pos.y()], axis=1)
        candidates = np.flatnonzero(valid & (delta <= 13))
        if not len(candidates):
            return None
        # Frontmost candidate within three pixels of the best projected point.
        candidates = candidates[delta[candidates] <= min(delta[candidates]) + 3]
        i = candidates[np.argmin(depth[candidates])]
        return self._display[i].copy()

    def _pick_path(self, pos, *, prefer_selected=False):
        sid, index = self.selected
        if prefer_selected and 0 <= sid < len(self.segments) and 0 <= index < len(self.segments[sid].xyz):
            uv, _, valid = self.project(self.segments[sid].xyz[index:index + 1])
            if valid[0] and np.linalg.norm(uv[0] - [pos.x(), pos.y()]) <= 6:
                return self.selected
        best, result = 15., None
        for sid, segment in enumerate(self.segments):
            uv, _, valid = self.project(segment.xyz)
            if len(uv):
                distance = np.linalg.norm(uv - [pos.x(), pos.y()], axis=1)
                distance[~valid] = np.inf
                i = int(np.argmin(distance))
                if distance[i] < best:
                    best, result = distance[i], (sid, i)
        return result

    def cancel_drag(self):
        active = self._drag is not None or self._preview is not None
        self._drag = self._preview = None
        if active:
            self.update()
        return active

    def _translation_frame(self, point):
        view = self.camera.view()
        camera_point = view[:3, :3] @ point + view[:3, 3]
        if camera_point[2] <= render.NEAR_PLANE:
            return None
        focal = render.focal_px((self.width(), self.height()), self.camera.fov_deg)
        if self.translation_axis is None:
            return view[:2, :3].T * (camera_point[2] / focal)
        axis = np.eye(3)[self.translation_axis]
        camera_axis = view[:3, :3] @ axis
        image_point = camera_point[:2] / camera_point[2]
        direction = camera_axis[:2] - image_point * camera_axis[2]
        norm = np.linalg.norm(direction)
        # An axis practically pointing along the view has no usable handle.
        if norm < .08:
            return None
        return axis, direction / norm, focal * norm, camera_point[2], camera_axis[2]

    def _translated_point(self, drag, point, pos):
        frame = drag['translation']
        if frame is None:
            return None
        delta = np.array([pos.x() - drag['start'].x(), pos.y() - drag['start'].y()])
        if isinstance(frame, np.ndarray):
            return point + frame @ delta
        axis, direction, scale, depth, depth_per_m = frame
        pixels = float(delta @ direction)
        denominator = scale - pixels * depth_per_m
        # Do not solve through the axis' vanishing point or behind the camera.
        if denominator < .1 * scale:
            return None
        distance = pixels * depth / denominator
        if depth + distance * depth_per_m <= render.NEAR_PLANE:
            return None
        return point + axis * distance

    def _line(self, painter, a, b, color, width=2):
        uv, _, valid = self.project(np.asarray([a, b]))
        if valid.all():
            painter.setPen(QPen(QColor(*color), width))
            painter.drawLine(QPointF(*uv[0]), QPointF(*uv[1]))

    def _draw_coordinate_axes(self,painter):
        if getattr(self,'hide_reference_gizmo',False):return
        name=self.coordinate_frame_name
        origin=np.zeros(3) if name else self.camera.target-np.array([.15,.15,.1])
        axes=np.eye(3)
        for axis,color in enumerate(((239,95,95),(95,222,135),(95,160,255))):
            self._line(painter,origin,origin+axes[axis]*.06,color,3)
            uv,_,valid=self.project([origin+axes[axis]*.07])
            if valid[0]:
                painter.setPen(QColor(*color))
                painter.drawText(QPointF(*uv[0]),'XYZ'[axis])
        if name:
            uv,_,valid=self.project([origin])
            point=QPointF(*uv[0])
            painter.setPen(QColor('#d7e0ee'))
            if valid[0] and self.rect().contains(point.toPoint()):
                painter.drawText(point+QPointF(7,16),name+' 原点 (0, 0, 0)')
            else:
                painter.drawText(14,43,name+' 原点在视野外 · 双击适应')

    def _draw_tool_body(self,painter):
        pose=self.displayed_flange_pose()
        wire=self.tool_wire if pose is self.flange_pose else self.tool_body_wire(self._tool_body,pose)
        draft=self.tool_body_wire(self._draft_tool_body,pose)
        for lines,preview in ((wire,False),(draft,True)):
            if not lines:continue
            uv,_,valid=self.project(np.asarray([(a,b) for a,b,_ in lines]).reshape(-1,3))
            groups={}
            for i,(_,_,color) in enumerate(lines):
                if valid[2*i] and valid[2*i+1]:
                    groups.setdefault((255,209,117) if preview else color,[]).append(
                        QLineF(QPointF(*uv[2*i]),QPointF(*uv[2*i+1])))
            for color,segments in groups.items():
                pen=QPen(QColor(*color),2)
                if preview:pen.setStyle(Qt.DashLine)
                painter.setPen(pen)
                painter.drawLines(segments)
        if draft:
            painter.setPen(QColor('#ffd175'))
            painter.drawText(14,self.height()-36,'工具尺寸草稿')

    def _make_coverage_layer(self,palette):
        layer=QImage(self.size(),QImage.Format_ARGB32_Premultiplied)
        layer.fill(Qt.transparent)
        combined=QPainter(layer)
        self._coverage_capped=False
        for sid,segment in enumerate(self.segments):
            if segment.radius_m is None or not np.any(segment.radius_m>0):
                continue
            color=palette[sid%len(palette)]
            if self.show_sweep:
                xyz,quats,radii,capped=preview_disks(segment)
                self._coverage_capped|=capped
                rings=disk_rings(xyz,quats,radii,vertices=32)
                # Compose each segment once so dense samples do not become darker.
                sweep=QImage(self.size(),QImage.Format_ARGB32_Premultiplied)
                sweep.fill(Qt.transparent)
                fill=QPainter(sweep)
                fill.setCompositionMode(QPainter.CompositionMode_Source)
                fill.setPen(Qt.NoPen);fill.setBrush(QColor(*color,self.coverage_alpha))
                self._draw_coverage_polygons(fill,rings,radii)
                fill.end()
                combined.drawImage(0,0,sweep)
            if self.show_coverage:
                ids=render.display_indices(len(segment.xyz),160)
                self._coverage_capped|=len(ids)<len(segment.xyz)
                radii=segment.radius_m[ids]
                rings=disk_rings(segment.xyz[ids],segment.quat[ids],radii,vertices=32)
                combined.setPen(QPen(QColor(*color,max(110,self.coverage_alpha)),1))
                combined.setBrush(QColor(*color,self.coverage_alpha) if not self.show_sweep else Qt.NoBrush)
                self._draw_coverage_polygons(combined,rings,radii)
        combined.end()
        return layer

    def _draw_coverage_polygons(self,painter,rings,radii):
        uv,_,valid=self.project(rings.reshape(-1,3))
        for ring,shown,radius in zip(uv.reshape(*rings.shape[:2],2),valid.reshape(rings.shape[:2]),radii):
            if radius>0 and shown.all():
                painter.drawPolygon(QPolygonF([QPointF(*point) for point in ring]))

    def _draw_coverage(self,painter,palette):
        if not (self.show_coverage or self.show_sweep):
            return
        key=(self.width(),self.height(),self.camera.view().tobytes(),self.camera.fov_deg,
             self.show_coverage,self.show_sweep,self.coverage_alpha)
        if key!=self._coverage_key:
            self._coverage_layer=self._make_coverage_layer(palette)
            self._coverage_key=key
        painter.drawImage(0,0,self._coverage_layer)
        sid,index=self.selected
        if 0<=sid<len(self.segments):
            segment=self.segments[sid]
            if segment.radius_m is not None and 0<=index<len(segment.xyz):
                radius=segment.radius_m[index]
                point,quat=segment.xyz[index],segment.quat[index]
                if self._preview is not None and self._preview[:2]==self.selected:
                    point,quat=self._preview[2:]
                rings=disk_rings([point],[quat],[radius])
                painter.setPen(QPen(QColor('#ff805e'),2));painter.setBrush(Qt.NoBrush)
                self._draw_coverage_polygons(painter,rings,[radius])
                uv,_,valid=self.project([point])
                if valid[0]:
                    painter.drawText(QPointF(uv[0,0]+8,uv[0,1]+18),f'R {radius*1000:g} mm / D {radius*2000:g} mm')
        painter.setPen(QColor('#d7e0ee'))
        note='TCP XY 覆盖几何预览 · 不贴面'
        if self._coverage_capped:note+=' · 已抽稀'
        painter.drawText(14,self.height()-36,note)

    def paintEvent(self, event):
        if self._cache is None:
            pixels = render.render_points(self._display, self._display_rgb, self.camera,
                                          (self.width(), self.height()), point_size=2)
            self._cache = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0],
                                 QImage.Format_RGB888).copy()
            if self.mesh is not None and self.show_mesh:
                uv, depth, valid = self.project(self.points)
                ids = self.faces[np.all(valid[self.faces], axis=1)]
                order = np.argsort(-depth[ids].mean(axis=1))
                triangles = self.points[ids]
                normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
                norms = np.linalg.norm(normals, axis=1)
                light = np.array([.3, -.6, .8]); light /= np.linalg.norm(light)
                shading = .35 + .65 * np.abs(normals @ light / np.maximum(norms, 1e-20))
                surface_painter = QPainter(self._cache)
                surface_painter.setPen(Qt.NoPen)
                for i in order:
                    shade = int(210 * shading[i])
                    surface_painter.setBrush(QColor(shade, min(255, shade + 10), min(255, shade + 18)))
                    surface_painter.drawPolygon(QPolygonF([QPointF(*v) for v in uv[ids[i]]]))
                surface_painter.end()
        painter = QPainter(self)
        painter.drawImage(0, 0, self._cache)
        painter.setRenderHint(QPainter.Antialiasing)
        if self.ground is not None:
            for a,b in self.ground:self._line(painter,a,b,(100,120,130),1)
        palette = [(255, 204, 80), (71, 217, 222), (215, 134, 255), (135, 235, 152)]
        self._draw_coverage(painter,palette)
        for sid, segment in enumerate(self.segments):
            pts = segment.xyz.copy()
            qs = segment.quat.copy()
            if self._preview is not None and sid == self._preview[0]:
                _, i, point, quat = self._preview
                pts[i], qs[i] = point, quat
            color = palette[sid % len(palette)]
            uv, _, valid = self.project(pts)
            screen = [QPointF(*v) for v in uv]
            painter.setPen(QPen(QColor(*color), 2))
            painter.drawLines([QLineF(screen[i], screen[i + 1]) for i in np.flatnonzero(valid[:-1] & valid[1:])])
            border = QPen(QColor('#10151d'), 2)
            fill = QColor(*color)
            for i in np.flatnonzero(valid):
                selected = (sid, i) == self.selected
                painter.setPen(QPen(QColor('#ffffff'), 2) if selected else border)
                painter.setBrush(QColor('#ff805e') if selected else fill)
                radius = 6 if selected else 3
                xy = screen[i]
                painter.drawEllipse(xy, radius, radius)
                if selected or len(pts) <= 35:
                    painter.setPen(QColor('#ffffff'))
                    painter.drawText(QPointF(xy.x() + 7, xy.y() - 6), f'{sid + 1}.{i + 1}')
            if self.show_frames:
                stride = max(1, int(np.ceil(len(pts) / 45)))
                indices = sorted(set(range(0, len(pts), stride)) |
                                 ({self.selected[1]} if sid == self.selected[0]
                                  and 0 <= self.selected[1] < len(pts) else set()))
                rotations = Rotation.from_quat(qs[indices]).as_matrix() if indices else []
                for i, rotation in zip(indices, rotations):
                    for axis, c in enumerate(((239, 95, 95), (95, 222, 135), (95, 160, 255))):
                        self._line(painter, pts[i], pts[i] + rotation[:, axis] * self.frame_length, c)
        self._draw_coordinate_axes(painter)
        painter.setPen(QColor('#d7e0ee'))
        translation = '沿视图平面拖动' if self.translation_axis is None else f'沿 {"XYZ"[self.translation_axis]} 轴拖动'
        mode = {'orbit': '浏览', 'add': '左键采点', 'move': '拖动轨迹点到可见表面',
                'translate': f'{translation} · Esc 取消',
                'rotate': f'选点后横拖：绕参考系 {"XYZ"[self.rotation_axis]} 转动'}[self.mode]
        painter.drawText(14, 23, f'{mode}  |  中键旋转 · 右键平移 · 滚轮缩放 · 双击适应')
        if self._preview is not None and self.mode in ('translate', 'move'):
            point = self._preview[2] * 1000
            painter.drawText(14, self.height() - 16,
                f'拖动预览：X {point[0]:.2f} · Y {point[1]:.2f} · Z {point[2]:.2f} mm')
        elif (self.mode == 'translate' and self._drag and self._drag['point'] is not None
              and self._drag['translation'] is None):
            painter.drawText(14, 48, '该轴接近视线方向，旋转视图后再拖动。')
        if not len(self.points) and not any(len(s.xyz) for s in self.segments):
            painter.drawText(20, 65, '打开 PLY/XYZ 点云，或点击“演示数据”')
        self._draw_tool_body(painter)
        self._draw_restriction_points(painter)
        painter.end()

    def resizeEvent(self, event):
        self.cancel_drag()
        self.invalidate()

    def mousePressEvent(self, event):
        self.setFocus()
        self.cancel_drag()
        pos = event.localPos()
        mode = self.mode
        if event.button() != Qt.LeftButton:
            if event.button() in (Qt.MiddleButton, Qt.RightButton):
                self._drag = {'last': pos, 'button': event.button(), 'mode': self.mode, 'point': None}
            return
        if self.mode == 'orbit':
            hit = self._pick_path(pos)
            if hit is not None:
                self.point_selected.emit(*hit)
            self._drag = {'last': pos, 'button': event.button(), 'mode': self.mode, 'point': None}
            return
        if self.mode == 'add':
            point = self._pick_cloud(pos)
            if point is not None:
                self.point_added.emit(point)
            return
        hit = self._pick_path(pos, prefer_selected=mode == 'translate')
        if hit is not None:
            self.point_selected.emit(*hit)
            sid, i = hit
            if mode != self.mode or sid >= len(self.segments) or i >= len(self.segments[sid].xyz):
                return
            point, quat = self.segments[sid].xyz[i].copy(), self.segments[sid].quat[i].copy()
            self._drag = {'start': pos, 'last': pos, 'button': event.button(), 'mode': self.mode,
                          'point': (sid, i, point, quat)}
            if self.mode == 'translate':
                self._drag['translation'] = self._translation_frame(point)
            self.update()

    def _edit_preview(self, drag, pos):
        if (drag['point'] is None or (pos - drag['start']).manhattanLength() < 3
                or not self.rect().contains(pos.toPoint())):
            return None
        sid, index, point, quat = drag['point']
        if drag['mode'] == 'move':
            target = self._pick_cloud(pos)
        elif drag['mode'] == 'translate':
            target = self._translated_point(drag, point, pos)
        elif drag['mode'] == 'rotate':
            if pos.x() == drag['start'].x():
                return None
            axis = np.eye(3)[self.rotation_axis]
            spin = Rotation.from_rotvec(axis * np.radians((pos.x() - drag['start'].x()) * .5))
            return sid, index, point, (spin * Rotation.from_quat(quat)).as_quat()
        else:
            return None
        if target is None or np.linalg.norm(target - point) < 1e-9:
            return None
        return sid, index, target, quat

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return
        drag = self._drag
        pos = event.localPos()
        dx, dy = pos.x() - drag['last'].x(), pos.y() - drag['last'].y()
        drag['last'] = pos
        if drag['button'] == Qt.RightButton:
            self.camera.pan(dx, dy, (self.width(), self.height()))
            self.invalidate()
        elif drag['button'] == Qt.MiddleButton or drag['mode'] == 'orbit':
            self.camera.orbit(dx, dy)
            self.invalidate()
        elif drag['point'] is not None:
            self._preview = self._edit_preview(drag, pos)
            self.update()

    def mouseReleaseEvent(self, event):
        drag = self._drag
        if drag is None or event.button() != drag['button']:
            return
        preview = self._edit_preview(drag, event.localPos())
        self.cancel_drag()
        if preview is not None:
            sid, i, point, quat = preview
            if drag['mode'] in ('move', 'translate'):
                self.point_moved.emit(sid, i, point)
            else:
                self.point_rotated.emit(sid, i, quat)

    def event(self, event):
        if event.type() in (QEvent.UngrabMouse, QEvent.WindowDeactivate, QEvent.FocusOut, QEvent.Hide):
            self.cancel_drag()
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.cancel_drag():
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.mode == 'orbit' or event.button() != Qt.LeftButton:
            self.fit_view()

    def wheelEvent(self, event):
        if self._drag is not None and self._drag['point'] is not None:
            event.accept()
            return
        self.camera.zoom(event.angleDelta().y() / 120)
        self.invalidate()
