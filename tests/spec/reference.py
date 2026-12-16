"""A simple, slow exporter for surfaces that keeps every promise.

It exists to test the checks: each one has to pass here. A check that fails on the real
exporter but passes here has found a fault in the exporter, not in the check.
"""

from __future__ import annotations

import numpy as np
import vtk


def _faces(mobject):
    return [face for face in mobject.get_family() if len(face.points) >= 4]


def _corners(face):
    if hasattr(face, "u_index"):
        # A patch is an outline of four sides; each side starts at a corner.
        return face.points[::4]
    # An end cap is a circle.
    return [face.point_from_proportion(t) for t in np.linspace(0, 1, 80)[:-1]]


def reference_polydata(mobject):
    points = vtk.vtkPoints()
    triangles = vtk.vtkCellArray()
    colors = vtk.vtkUnsignedCharArray()
    colors.SetNumberOfComponents(4)
    colors.SetName("Colors")

    for face in _faces(mobject):
        start = points.GetNumberOfPoints()
        corners = _corners(face)
        red, green, blue = face.get_fill_color().to_rgb()
        rgba = [round(255 * c) for c in (red, green, blue, face.get_fill_opacity())]
        for corner in corners:
            points.InsertNextPoint(*map(float, corner))
            colors.InsertNextTuple4(*rgba)
        for i in range(1, len(corners) - 1):
            triangles.InsertNextCell(3, [start, start + i, start + i + 1])

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(triangles)
    polydata.GetPointData().SetScalars(colors)
    return polydata
