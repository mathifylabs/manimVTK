"""Ways to corrupt an export on purpose.

Each one takes a correct or current export and damages it the way a regression might. The
checks are only worth trusting if they notice. Corruptions act on the result, so they keep
working when the exporter is rewritten.
"""

from __future__ import annotations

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

NAMES = [*EXPORT, *DATA]
