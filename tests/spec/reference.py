"""A simple, slow exporter that keeps every promise.

It exists to test the checks: each one has to pass here. A check that fails on the real
exporter but passes here has found a fault in the exporter, not in the check. It must not
share its methods with the real exporter.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import vtk

from manimvtk import ManimColor, PMobject, Surface, VMobject, config

THICKNESS = 0.01  # Scene units per unit of stroke width.


class Sheet:
    """Collects coloured faces and lines."""

    def __init__(self):
        self.points = vtk.vtkPoints()
        self.faces = vtk.vtkCellArray()
        self.lines = vtk.vtkCellArray()
        self.dots = vtk.vtkCellArray()
        self.colors = vtk.vtkUnsignedCharArray()
        self.colors.SetNumberOfComponents(4)
        self.colors.SetName("Colors")
        self.widths = vtk.vtkFloatArray()
        self.widths.SetName("LineWidth")
        self.normals = vtk.vtkFloatArray()
        self.normals.SetNumberOfComponents(3)
        self.normals.SetName("Normals")
        self.sizes = vtk.vtkFloatArray()
        self.sizes.SetName("PointSize")
        # The place of each piece in the order of painting.
        self.order = vtk.vtkIntArray()
        self.order.SetName("PaintOrder")
        self.piece = 0

    def _add(self, cells, corners, colors, width=0.0, normals=None, size=0.0):
        first = self.points.GetNumberOfPoints()
        for i, (corner, color) in enumerate(zip(corners, colors)):
            self.points.InsertNextPoint(*map(float, corner))
            self.colors.InsertNextTuple4(*(round(255 * float(c)) for c in color))
            self.widths.InsertNextValue(width)
            self.sizes.InsertNextValue(size)
            self.order.InsertNextValue(self.piece)
            facing = (0, 0, 0) if normals is None else normals[i]
            self.normals.InsertNextTuple3(*map(float, facing))
        cells.InsertNextCell(len(corners), range(first, first + len(corners)))

    def face(self, corners, colors, normals=None):
        for i in range(1, len(corners) - 1):
            pick = [0, i, i + 1]
            self._add(
                self.faces,
                [corners[k] for k in pick],
                [colors[k] for k in pick],
                normals=None if normals is None else [normals[k] for k in pick],
            )

    def line(self, points, colors, width):
        self._add(self.lines, points, colors, width)

    def polydata(self):
        result = vtk.vtkPolyData()
        result.SetPoints(self.points)
        result.SetPolys(self.faces)
        result.SetLines(self.lines)
        result.SetVerts(self.dots)
        result.GetPointData().SetScalars(self.colors)
        result.GetPointData().AddArray(self.widths)
        result.GetPointData().AddArray(self.normals)
        result.GetPointData().AddArray(self.sizes)
        result.GetPointData().AddArray(self.order)
        return result


def turning(corners):
    """The direction around which a loop of corners turns, by Newell's method."""
    corners = np.asarray(corners, dtype=float)
    return np.cross(corners, np.roll(corners, -1, axis=0)).sum(axis=0)


def add_surface(sheet, surface):
    faces = [face for face in surface.get_family() if len(face.points) >= 4]
    # A patch faces the way its diagonals span. Where patches meet, the grid faces the
    # way of their sum.
    meeting = {}
    for face in faces:
        if hasattr(face, "u_index") and face.shade_in_3d:
            a, b, c, d = face.points[::4]
            for corner in (a, b, c, d):
                key = tuple(np.round(corner, 5) + 0.0)
                meeting[key] = meeting.get(key, 0) + np.cross(c - a, d - b)
    for face in faces:
        normals = None
        if hasattr(face, "u_index"):
            corners = face.points[::4]  # Four sides; each starts at a corner.
            if face.shade_in_3d:
                normals = []
                for corner in corners:
                    total = meeting[tuple(np.round(corner, 5) + 0.0)]
                    size = np.linalg.norm(total)
                    normals.append(total / size if size > 1e-12 else total)
        else:  # An end cap is a circle.
            corners = [
                face.point_from_proportion(t) for t in np.linspace(0, 1, 80)[:-1]
            ]
            if face.shade_in_3d:
                around = turning(corners)
                normals = [around / np.linalg.norm(around)] * len(corners)
        color = [*face.get_fill_color().to_rgb(), face.get_fill_opacity()]
        sheet.face(corners, [color] * len(corners), normals)


def trace(subpath):
    """Densely sampled points along one subpath."""
    t = np.linspace(0, 1, 13)[:, None]
    pieces = [subpath[:1]]
    for a, b, c, d in subpath.reshape(-1, 4, 3):
        u = 1 - t[1:]
        pieces.append(
            u**3 * a + 3 * u**2 * t[1:] * b + 3 * u * t[1:] ** 2 * c + t[1:] ** 3 * d
        )
    return np.concatenate(pieces)


def painter(mobject, rgbas):
    """A function from points to colours, following Manim's linear gradients."""
    start, end = mobject.get_gradient_start_and_end_points()
    axis = np.asarray(end) - start
    stops = np.linspace(0, 1, len(rgbas))

    def position(points):
        size = axis @ axis
        return (
            (np.asarray(points) - start) @ axis / size
            if size
            else np.zeros(len(points))
        )

    def paint(points):
        at = position(points)
        return np.stack([np.interp(at, stops, channel) for channel in rgbas.T], axis=1)

    return paint, position, stops


def add_fill(sheet, mobject):
    """Cut the shape into slabs across the gradient and fill what has winding."""
    paint, position, stops = painter(mobject, mobject.get_fill_rgbas())
    loops = [trace(path) for path in mobject.get_subpaths()]
    normals = None
    if mobject.shade_in_3d:
        around = turning(mobject.get_subpaths()[0][::4])
        normals = [around / np.linalg.norm(around)] * 4
    everything = np.concatenate(loops)
    middle = everything.mean(axis=0)
    _, _, axes = np.linalg.svd(everything - middle, full_matrices=False)
    start, end = mobject.get_gradient_start_and_end_points()
    along = (np.asarray(end) - start) @ axes[:2].T @ axes[:2]
    y_axis = along / np.linalg.norm(along) if np.linalg.norm(along) > 1e-9 else axes[0]
    x_axis = np.cross(y_axis, axes[2])
    # The third number is the height above the plane, for shapes that are bent.
    flat = [(p - middle) @ np.stack([x_axis, y_axis, axes[2]], 1) for p in loops]

    a = np.concatenate(flat)
    b = np.concatenate([np.roll(loop, -1, axis=0) for loop in flat])
    keep = np.abs(a[:, 1] - b[:, 1]) > 1e-9
    a, b = a[keep], b[keep]
    slope = (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    rise = (b[:, 2] - a[:, 2]) / (b[:, 1] - a[:, 1])

    levels = [a[:, 1], b[:, 1]]
    # Where two edges cross.
    offset = a[:, 0] - slope * a[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (offset[None] - offset[:, None]) / (slope[:, None] - slope[None])
    low, high = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    inside = (y > np.maximum(low[:, None], low[None])) & (
        y < np.minimum(high[:, None], high[None])
    )
    levels.append(y[inside])
    # Where the gradient changes colour.
    if len(stops) > 2:
        ends = position([middle, middle + y_axis])
        levels.append((stops - ends[0]) / (ends[1] - ends[0]))
    levels = np.unique(np.concatenate(levels).round(9))

    for bottom, top in zip(levels, levels[1:]):
        half = (bottom + top) / 2
        active = np.flatnonzero((low < half) & (high > half))
        active = active[np.argsort(offset[active] + slope[active] * half)]
        winding = 0
        for left, right in zip(active, active[1:]):
            winding += 1 if b[left, 1] > a[left, 1] else -1
            if winding:
                corners = [
                    middle
                    + (offset[e] + slope[e] * level) * x_axis
                    + level * y_axis
                    + (a[e, 2] + rise[e] * (level - a[e, 1])) * axes[2]
                    for e, level in (
                        (left, bottom),
                        (right, bottom),
                        (right, top),
                        (left, top),
                    )
                ]
                sheet.face(corners, paint(corners), normals)


def add_outline(sheet, mobject, background):
    width = mobject.get_stroke_width(background) * THICKNESS
    rgbas = mobject.get_stroke_rgbas(background)
    if width <= 0 or rgbas[:, 3].max() <= 0:
        return
    paint, *_ = painter(mobject, rgbas)
    for path in mobject.get_subpaths():
        points = trace(path)
        if config.vtk_outlines == "lines":
            sheet.line(points, paint(points), width)
            continue
        # A pipe between every two points and a round bead on every joint.
        closed = np.linalg.norm(points[0] - points[-1]) < 1e-6
        joints = points if closed else points[1:-1]
        for point, color in zip(joints, paint(joints)):
            bead = vtk.vtkSphereSource()
            bead.SetCenter(point)
            bead.SetRadius(width / 2)
            bead.SetThetaResolution(10)
            bead.SetPhiResolution(10)
            add_solid(sheet, bead, color)
        for start, end in zip(points, points[1:]):
            segment = vtk.vtkLineSource()
            segment.SetPoint1(start)
            segment.SetPoint2(end)
            pipe = vtk.vtkTubeFilter()
            pipe.SetInputConnection(segment.GetOutputPort())
            pipe.SetRadius(width / 2)
            pipe.SetNumberOfSides(10)
            add_solid(sheet, pipe, paint([start])[0])


def add_solid(sheet, source, color):
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(source.GetOutputPort())
    triangles.Update()
    solid = triangles.GetOutput()
    for i in range(solid.GetNumberOfCells()):
        cell = solid.GetCell(i)
        corners = [solid.GetPoint(cell.GetPointId(k)) for k in range(3)]
        sheet.face(corners, [color] * 3)


# How much of the scene the camera shows from top to bottom, in scene units.
seen_height = config.frame_height


def reference_polydata(mobject):
    sheet = Sheet()

    def visit(part):
        # Whatever Manim paints in one go is a piece, and the next one goes over it.
        if isinstance(part, Surface):
            add_surface(sheet, part)
            sheet.piece += 1
            return
        if isinstance(part, PMobject):
            # A square of whole pixels of the video, measured in scene units.
            size = int(part.stroke_width) * seen_height / config.pixel_height
            for dot, color in zip(part.points, part.rgbas):
                sheet._add(sheet.dots, [dot], [color], size=size)
            sheet.piece += 1
        elif isinstance(part, VMobject) and len(part.points) >= 4:
            add_outline(sheet, part, background=True)
            sheet.piece += 1
            if part.get_fill_rgbas()[:, 3].max() > 0:
                add_fill(sheet, part)
            sheet.piece += 1
            add_outline(sheet, part, background=False)
            sheet.piece += 1
        for child in part.submobjects:
            visit(child)

    visit(mobject)
    return sheet.polydata()


# What export_scene uses to convert objects. The checks replace it to corrupt exports.
convert = reference_polydata


def view_of(camera):
    """The camera, from its angles instead of its rotation matrix."""
    height = camera.frame_height
    center = np.array(camera.frame_center, dtype=float)
    if not hasattr(camera, "get_phi"):
        return {
            "projection": "parallel",
            "position": [*center[:2], center[2] + 10],
            "focalPoint": [*center],
            "viewUp": [0, 1, 0],
            "viewAngle": 30,
            "parallelScale": height / 2,
            "windowCenter": [0, 0],
        }
    phi, theta, gamma = camera.get_phi(), camera.get_theta(), camera.get_gamma()
    distance, zoom = camera.get_focal_distance(), camera.get_zoom()
    away = np.array(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    )
    up = np.array(
        [-np.cos(phi) * np.cos(theta), -np.cos(phi) * np.sin(theta), np.sin(phi)]
    )
    right = np.cross(up, away)
    return {
        "projection": "perspective",
        "position": [*(center + distance * away)],
        "focalPoint": [*center],
        "viewUp": [*(np.cos(gamma) * up + np.sin(gamma) * right)],
        "viewAngle": 2 * np.degrees(np.arctan2(height / 2, distance * zoom)),
        "parallelScale": height / 2 / zoom,
        # Manim moves the picture once more by the center of the frame.
        "windowCenter": [2 * center[0] / camera.frame_width, 2 * center[1] / height],
    }


def export_scene(scene, folder):
    """Write a whole scene from scratch."""
    shutil.rmtree(folder / "parts", ignore_errors=True)
    (folder / "parts").mkdir(parents=True)
    global seen_height
    camera = scene.renderer.camera
    seen_height = camera.frame_height
    pinned = getattr(camera, "fixed_in_frame_mobjects", set())
    facing = getattr(camera, "fixed_orientation_mobjects", {})

    def role(member):
        if member in pinned:
            return "screen"
        return "billboard" if member in facing else "world"

    blocks = []
    foreground = scene.foreground_mobjects
    drawn = [m for m in scene.mobjects if m not in foreground] + foreground
    for mobject in sorted(drawn, key=lambda m: m.z_index):
        members = [m for m in mobject.get_family() if len(m.points)]
        pieces = [(mobject, members[0])] if members else []
        if len({role(m) for m in members}) > 1:
            pieces = []
            for member in members:
                alone = member.copy()
                alone.submobjects = []
                pieces.append((alone, member))
        for piece, member in pieces:
            data = convert(piece)
            if not data.GetNumberOfCells():
                continue
            file = f"parts/{len(blocks)}.vtp"
            writer = vtk.vtkXMLPolyDataWriter()
            writer.SetFileName(str(folder / file))
            writer.SetInputData(data)
            writer.Write()
            block = {
                "file": file,
                "name": type(mobject).__name__,
                "space": role(member),
            }
            if block["space"] == "billboard":
                block["center"] = [*map(float, facing[member]())]
            blocks.append(block)

    listed = "".join(
        f'<DataSet index="{i}" file="{b["file"]}"/>' for i, b in enumerate(blocks)
    )
    name = type(scene).__name__
    (folder / f"{name}_final.vtm").write_text(
        '<VTKFile type="vtkMultiBlockDataSet" version="1.0">'
        f"<vtkMultiBlockDataSet>{listed}</vtkMultiBlockDataSet></VTKFile>"
    )
    center = camera.frame_center
    light = None
    if getattr(camera, "should_apply_shading", False) and hasattr(camera, "get_phi"):
        light = {"position": [*map(float, camera.light_source.get_center())]}
    view = {
        "light": light,
        "version": 1,
        "background": [*map(float, ManimColor(camera.background_color).to_rgb())],
        "frame": [camera.frame_width, camera.frame_height],
        "camera": view_of(camera),
        "screen": {"center": [float(center[0]), float(center[1])]},
        "objects": blocks,
    }
    (folder / "scene.json").write_text(json.dumps(view, default=float))


class AnimationWriter:
    """Exports every frame from scratch and then removes the copies."""

    def __init__(self, scene, folder):
        self.scene, self.folder = scene, folder
        self.frames, self.states, self.known, self.objects = [], [], {}, {}
        shutil.rmtree(folder, ignore_errors=True)
        (folder / "shared").mkdir(parents=True)
        writer = scene.renderer.file_writer
        write_frame = writer.write_frame

        def spy(frame, num_frames=1):
            self.capture(num_frames)
            write_frame(frame, num_frames=num_frames)

        writer.write_frame = spy

    def capture(self, count):
        with tempfile.TemporaryDirectory() as name:
            whole = Path(name)
            export_scene(self.scene, whole)
            state = json.loads((whole / "scene.json").read_text())
            for item in state["objects"]:
                data = (whole / item["file"]).read_bytes()
                if data not in self.objects:
                    self.objects[data] = f"shared/{len(self.objects)}.vtp"
                    (self.folder / self.objects[data]).write_bytes(data)
                item["file"] = self.objects[data]
        key = json.dumps(state)
        if key not in self.known:
            self.known[key] = len(self.states)
            state["file"] = f"state{len(self.states)}.vtm"
            listed = "".join(
                f'<DataSet index="{i}" file="{item["file"]}"/>'
                for i, item in enumerate(state["objects"])
            )
            (self.folder / state["file"]).write_text(
                '<VTKFile type="vtkMultiBlockDataSet" version="1.0">'
                f"<vtkMultiBlockDataSet>{listed}</vtkMultiBlockDataSet></VTKFile>"
            )
            self.states.append(state)
        self.frames += [self.known[key]] * count

    def finish(self):
        if not self.frames:
            self.capture(1)
        rate = config.frame_rate
        frames = [{"time": i / rate, "state": s} for i, s in enumerate(self.frames)]
        listed = "".join(
            f'<DataSet timestep="{f["time"]}" file="{self.states[f["state"]]["file"]}"/>'
            for f in frames
        )
        (self.folder / f"{type(self.scene).__name__}.pvd").write_text(
            f'<VTKFile type="Collection"><Collection>{listed}</Collection></VTKFile>'
        )
        info = {
            "version": 1,
            "frameRate": rate,
            "duration": len(frames) / rate,
            "frames": frames,
            "states": self.states,
        }
        (self.folder / "animation.json").write_text(json.dumps(info))
