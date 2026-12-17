"""Ways to corrupt an export on purpose.

Each one takes a correct or current export and damages it the way a regression might. The
checks are only worth trusting if they notice. Corruptions act on the result, so they keep
working when the exporter is rewritten.
"""

from __future__ import annotations

import json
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


def _no_thickness(polydata):
    result = _copy(polydata)
    result.GetPointData().RemoveArray("LineWidth")
    return result


EXPORT = {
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
}

NAMES = [*EXPORT, *DATA, *SCENE]
