"""Ways to corrupt an export on purpose.

Each one takes a correct or current export and damages it the way a regression might. The
checks are only worth trusting if they notice. Corruptions act on the result, so they keep
working when the exporter is rewritten.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
from xml.etree import ElementTree

import vtk


def _copy(polydata):
    result = vtk.vtkPolyData()
    result.DeepCopy(polydata)
    return result


def _move_points(change):
    def corrupt(polydata):
        result = _copy(polydata)
        for i in range(result.GetNumberOfPoints()):
            result.GetPoints().SetPoint(i, change(*result.GetPoint(i)))
        return result

    return corrupt


def _edit_faces(edit):
    def corrupt(polydata):
        result = _copy(polydata)
        ids = [
            [cell.GetPointId(k) for k in range(cell.GetNumberOfPoints())]
            for cell in (
                polydata.GetCell(i) for i in range(polydata.GetNumberOfCells())
            )
        ]
        faces = vtk.vtkCellArray()
        for face in edit(ids):
            faces.InsertNextCell(len(face), face)
        result.SetPolys(faces)
        return result

    return corrupt


def _edit_colors(change):
    def corrupt(polydata):
        result = _copy(polydata)
        colors = result.GetPointData().GetScalars()
        if colors is not None:
            for i in range(colors.GetNumberOfTuples()):
                colors.SetTuple4(i, *change(*colors.GetTuple4(i)))
        return result

    return corrupt


def _edit_lines(edit):
    def corrupt(polydata):
        result = _copy(polydata)
        cells = (polydata.GetCell(i) for i in range(polydata.GetNumberOfCells()))
        ids = [
            [cell.GetPointId(k) for k in range(cell.GetNumberOfPoints())]
            for cell in cells
            if cell.GetCellDimension() == 1
        ]
        lines = vtk.vtkCellArray()
        for line in edit(ids):
            lines.InsertNextCell(len(line), line)
        result.SetLines(lines)
        return result

    return corrupt


def _edit_normals(change):
    def corrupt(polydata):
        result = _copy(polydata)
        normals = result.GetPointData().GetArray("Normals")
        if normals is not None:
            for i in range(normals.GetNumberOfTuples()):
                normals.SetTuple3(i, *change(*normals.GetTuple3(i)))
        return result

    return corrupt


def _no_thickness(polydata):
    result = _copy(polydata)
    result.GetPointData().RemoveArray("LineWidth")
    return result


def _no_point_sizes(polydata):
    result = _copy(polydata)
    result.GetPointData().RemoveArray("PointSize")
    return result


def _larger_points(polydata):
    result = _copy(polydata)
    if result.GetPointData().GetArray("PointSize") is None:
        return result  # Nothing to draw, so no sizes.
    sizes = vtk.vtkFloatArray()
    sizes.DeepCopy(result.GetPointData().GetArray("PointSize"))
    for i in range(sizes.GetNumberOfTuples()):
        sizes.SetValue(i, 2 * sizes.GetValue(i))
    result.GetPointData().RemoveArray("PointSize")
    result.GetPointData().AddArray(sizes)
    return result


def _no_paint_order(polydata):
    result = _copy(polydata)
    result.GetPointData().RemoveArray("PaintOrder")
    return result


def _paint_backwards(polydata):
    result = _copy(polydata)
    order = result.GetPointData().GetArray("PaintOrder")
    if order is not None:
        last = int(order.GetRange()[1])
        for i in range(order.GetNumberOfTuples()):
            order.SetValue(i, last - int(order.GetValue(i)))
    return result


EXPORT = {
    "paint order lost": _no_paint_order,
    "paint order backwards": _paint_backwards,
    "point sizes lost": _no_point_sizes,
    "points twice as large": _larger_points,
    "all points at the origin": _move_points(lambda x, y, z: (0, 0, 0)),
    "everything ten times too big": _move_points(
        lambda x, y, z: (10 * x, 10 * y, 10 * z)
    ),
    "everything 2% too big": _move_points(
        lambda x, y, z: (1.02 * x, 1.02 * y, 1.02 * z)
    ),
    "shifted slightly to the right": _move_points(lambda x, y, z: (x + 0.05, y, z)),
    "mirrored left to right": _move_points(lambda x, y, z: (-x, y, z)),
    "flattened": _move_points(lambda x, y, z: (x, y, 0)),
    "no faces": _edit_faces(lambda faces: []),
    "one face missing": _edit_faces(lambda faces: faces[:-1]),
    "one face doubled": _edit_faces(lambda faces: faces + faces[-1:]),
    "red and blue swapped": _edit_colors(lambda r, g, b, a: (b, g, r, a)),
    "everything white": _edit_colors(lambda r, g, b, a: (255, 255, 255, a)),
    "invisible": _edit_colors(lambda r, g, b, a: (r, g, b, 0)),
    "always solid": _edit_colors(lambda r, g, b, a: (r, g, b, 255)),
    "no outlines": _edit_lines(lambda lines: []),
    "one line missing": _edit_lines(lambda lines: lines[:-1]),
    "all lines joined": _edit_lines(lambda lines: [sum(lines, [])] if lines else []),
    "outline thickness lost": _no_thickness,
    "surfaces face the wrong way": _edit_normals(lambda x, y, z: (-x, -y, -z)),
    "all surfaces face up": _edit_normals(
        lambda x, y, z: (0, 0, 1) if (x, y, z) != (0, 0, 0) else (0, 0, 0)
    ),
    "nothing is shaded": _edit_normals(lambda x, y, z: (0, 0, 0)),
    "everything is shaded": _edit_normals(
        lambda x, y, z: (x, y, z) if (x, y, z) != (0, 0, 0) else (0, 0, 1)
    ),
}

DATA = {
    "data all zero": lambda values: [0 * v for v in values],
    "data shifted by one point": lambda values: list(values[1:]) + list(values[:1]),
}


def _edit_view(edit):
    """Corrupt scene.json."""

    def corrupt(entry):
        path = entry.parent / "scene.json"
        if path.exists():
            view = json.loads(path.read_text())
            edit(view)
            path.write_text(json.dumps(view))

    return corrupt


def _edit_list(edit):
    """Corrupt the list of objects, in the entry file and in scene.json."""

    def corrupt(entry):
        if not entry.exists():
            return
        tree = ElementTree.parse(entry)
        parent = tree.getroot()[0]
        blocks = list(parent)
        for block in blocks:
            parent.remove(block)
        parent.extend(edit(blocks))
        tree.write(entry)
        _edit_view(lambda view: view.update(objects=edit(view["objects"])))(entry)

    return corrupt


def _leave_a_file(entry):
    for piece in list(entry.parent.rglob("*.vtp"))[:1]:
        shutil.copy(piece, piece.with_name("leftover_7.vtp"))


def _turn_camera(view):
    x, y, z = view["camera"]["position"]
    view["camera"]["position"] = [x + 0.03 * z - 0.03 * y, y + 0.03 * x, z - 0.03 * x]


def _look_down(view):
    view["camera"].update(position=[0, 0, 20], focalPoint=[0, 0, 0], viewUp=[0, 1, 0])


def _lose_zoom(view):
    view["camera"].update(viewAngle=22.62, parallelScale=4.0)


def _no_light(view):
    view["light"] = None


def _light_opposite(view):
    if view.get("light"):
        view["light"] = {"position": [-x for x in view["light"]["position"]]}


def _all_in_world(view):
    for item in view["objects"]:
        item["space"] = "world"


def _centers_at_origin(view):
    for item in view["objects"]:
        if "center" in item:
            item["center"] = [0, 0, 0]


# These act on the finished files of a whole scene.
SCENE = {
    "no entry file": lambda entry: entry.unlink(missing_ok=True),
    "last object not listed": _edit_list(lambda items: items[:-1]),
    "first object listed twice": _edit_list(lambda items: items[:1] + items),
    "objects listed backwards": _edit_list(lambda items: items[::-1]),
    "file left behind": _leave_a_file,
    "camera looks straight down": _edit_view(_look_down),
    "camera turned slightly": _edit_view(_turn_camera),
    "zoom lost": _edit_view(_lose_zoom),
    "pins and labels not marked": _edit_view(_all_in_world),
    "labels turn around the wrong point": _edit_view(_centers_at_origin),
    "background always black": _edit_view(
        lambda view: view.update(background=[0, 0, 0])
    ),
    "light left out": _edit_view(_no_light),
    "light on the opposite side": _edit_view(_light_opposite),
}


def _edit_frames(edit):
    """Corrupt the list of frames, in the .pvd file and in animation.json."""

    def corrupt(entry):
        if not entry.exists():
            return
        tree = ElementTree.parse(entry)
        parent = tree.getroot()[0]
        blocks = list(parent)
        for block in blocks:
            parent.remove(block)
        times = [block.get("timestep") for block in blocks]
        order = edit(list(range(len(blocks))))
        for at, index in zip(times, order):
            block = ElementTree.SubElement(parent, "DataSet", blocks[index].attrib)
            block.set("timestep", at)
        tree.write(entry)

        def same(info):
            frames = info["frames"]
            states = [frames[index]["state"] for index in order]
            info["frames"] = [
                {**frame, "state": state} for frame, state in zip(frames, states)
            ]

        _edit_animation(same)(entry)

    return corrupt


def _edit_animation(edit):
    def corrupt(entry):
        path = entry.parent / "animation.json"
        if path.exists():
            info = json.loads(path.read_text())
            edit(info)
            path.write_text(json.dumps(info))

    return corrupt


def _without_pauses(entry):
    if entry.exists():
        files = [b.get("file") for b in ElementTree.parse(entry).getroot()[0]]
        keep = [i for i, f in enumerate(files) if i == 0 or f != files[i - 1]]
        _edit_frames(lambda frames: keep)(entry)


def _late(entry):
    if entry.exists():
        tree = ElementTree.parse(entry)
        for block in tree.getroot()[0]:
            block.set("timestep", str(float(block.get("timestep")) + 0.1))
        tree.write(entry)


def _frozen_camera(info):
    for state in info["states"]:
        state["camera"] = info["states"][0]["camera"]


def _nothing_shared(entry):
    def edit(info):
        for number, state in enumerate(info["states"]):
            for item in state["objects"]:
                old = entry.parent / item["file"]
                new = old.with_name(f"{number}_{old.name}")
                shutil.copy(old, new)
                item["file"] = new.relative_to(entry.parent).as_posix()

    _edit_animation(edit)(entry)


def _all_in_world_in_frames(info):
    for state in info["states"]:
        _all_in_world(state)


# These act on the finished files of an animation.
ANIMATION = {
    "only the last frame": _edit_frames(lambda frames: frames[-1:]),
    "last frame missing": _edit_frames(lambda frames: frames[:-1]),
    "pauses left out": _without_pauses,
    "animation backwards": _edit_frames(lambda frames: frames[::-1]),
    "pictures three frames late": _edit_frames(lambda frames: [0] * 3 + frames[:-3]),
    "times one frame late": _late,
    "camera does not move": _edit_animation(_frozen_camera),
    "pins not marked in frames": _edit_animation(_all_in_world_in_frames),
    "every frame stores everything": _nothing_shared,
}


def _edit_page(edit):
    """Corrupt the scene that is packed into a web page."""

    def corrupt(page):
        text = page.read_text(encoding="utf-8")
        match = re.search(
            r'(<script id="manimvtk-data" type="application/json">)(.*?)(</script>)',
            text,
            re.DOTALL,
        )
        if match is None:
            return
        packed = json.loads(match[2])
        states = packed["data"].get("states", [packed["data"]])
        edit(packed["data"], states)
        new = json.dumps(packed).replace("<", "\\u003c")
        page.write_text(
            text[: match.start(2)] + new + text[match.end(2) :], encoding="utf-8"
        )

    return corrupt


def _each_state(edit):
    return _edit_page(lambda data, states: [edit(state) for state in states])


def _reverse_frames(data, states):
    if "frames" in data:
        order = [frame["state"] for frame in data["frames"]][::-1]
        for frame, state in zip(data["frames"], order):
            frame["state"] = state


def _half_speed(data, states):
    if "frameRate" in data:
        data["frameRate"] /= 2


def _array_times(array, factor):
    """Scale an array of the files that are packed into a web page, or take it out."""

    def corrupt(page):
        text = page.read_text(encoding="utf-8")
        match = re.search(
            r'(<script id="manimvtk-data" type="application/json">)(.*?)(</script>)',
            text,
            re.DOTALL,
        )
        if match is None:
            return
        packed = json.loads(match[2])
        for name, content in packed["files"].items():
            reader = vtk.vtkXMLPolyDataReader()
            reader.ReadFromInputStringOn()
            reader.SetInputString(base64.b64decode(content))
            reader.Update()
            data = reader.GetOutput()
            widths = data.GetPointData().GetArray(array)
            if widths is None:
                continue
            if factor is None:
                data.GetPointData().RemoveArray(array)
            for i in range(widths.GetNumberOfTuples() if factor is not None else 0):
                widths.SetValue(i, widths.GetValue(i) * factor)
            writer = vtk.vtkXMLPolyDataWriter()
            writer.WriteToOutputStringOn()
            writer.SetDataModeToAscii()
            writer.SetInputData(data)
            writer.Write()
            packed["files"][name] = base64.b64encode(
                writer.GetOutputString().encode()
            ).decode()
        new = json.dumps(packed).replace("<", "\\u003c")
        page.write_text(
            text[: match.start(2)] + new + text[match.end(2) :], encoding="utf-8"
        )

    return corrupt


# Not a sabotage: what a page of an older version of the library has.
without_paint_order = _array_times("PaintOrder", None)

# These act on the finished web page.
PAGE = {
    "page: outlines four times thinner": _array_times("LineWidth", 0.25),
    "page: outlines twice as thick": _array_times("LineWidth", 2),
    "page: points half as large": _array_times("PointSize", 0.5),
    "page: paint order lost": _array_times("PaintOrder", 0),
    "page: camera looks straight down": _each_state(_look_down),
    "page: zoom lost": _each_state(_lose_zoom),
    "page: pins and labels not marked": _each_state(_all_in_world),
    "page: labels turn around the wrong point": _each_state(_centers_at_origin),
    "page: background always white": _each_state(
        lambda state: state.update(background=[1, 1, 1])
    ),
    "page: last object missing": _each_state(
        lambda state: state.update(objects=state["objects"][:-1])
    ),
    "page: light left out": _each_state(_no_light),
    "page: light on the opposite side": _each_state(_light_opposite),
    "page: animation backwards": _edit_page(_reverse_frames),
    "page: plays at half speed": _edit_page(_half_speed),
}


def _still_draws(monkeypatch):
    from manimvtk.renderer.cairo_renderer import CairoRenderer
    from manimvtk.vtk.files_only import FilesOnlyRenderer

    monkeypatch.setattr(FilesOnlyRenderer, "update_frame", CairoRenderer.update_frame)


def _still_writes_a_video(monkeypatch):
    from manimvtk._config.utils import ManimConfig

    monkeypatch.setattr(ManimConfig, "dry_run", False)


def _skips_pauses(monkeypatch):
    from manimvtk.vtk.files_only import FilesOnlyRenderer

    monkeypatch.setattr(
        FilesOnlyRenderer, "freeze_current_frame", lambda self, duration: None
    )


def _skips_animations(monkeypatch):
    from manimvtk.vtk.files_only import FilesOnlyRenderer

    start = FilesOnlyRenderer.__init__

    def skipping(self, *args, **kwargs):
        start(self, *args, **{**kwargs, "skip_animations": True})

    monkeypatch.setattr(FilesOnlyRenderer, "__init__", skipping)


def _reuse(change):
    """Corrupt the pieces of shapes that were only moved."""

    def spoil(monkeypatch):
        from manimvtk.vtk import vtk_mobject_adapter as adapter

        move = adapter._moved_pieces

        def moved(mobj, known, outlines):
            return change(move(mobj, known, outlines), mobj, known, adapter)

        monkeypatch.setattr(adapter, "_moved_pieces", moved)

    return spoil


def _stay(pieces, mobj, known, adapter):
    return None if pieces is None else known.pieces


def _old_colors(pieces, mobj, known, adapter):
    if pieces is None:
        return None
    return [new._replace(colors=old.colors) for new, old in zip(pieces, known.pieces)]


def _anything_goes(monkeypatch):
    from manimvtk.vtk import vtk_mobject_adapter as adapter

    monkeypatch.setattr(adapter, "SAME_SHAPE_WITHIN", 1e9)


# These act on the reuse of shapes between the frames of an animation.
REUSE = {
    "reused shapes stay where they were": _reuse(_stay),
    "reused shapes keep their old color": _reuse(_old_colors),
    "changed shapes are reused": _anything_goes,
}


# These act on the command while it runs with --vtk-only.
COMMAND = {
    "vtk-only still draws": _still_draws,
    "vtk-only still writes a video": _still_writes_a_video,
    "vtk-only leaves out pauses": _skips_pauses,
    "vtk-only jumps to the end": _skips_animations,
}


NAMES = [*EXPORT, *DATA, *SCENE, *ANIMATION, *PAGE, *COMMAND, *REUSE]
