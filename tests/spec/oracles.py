"""Independent judges of exported files.

Nothing here may import from ``manimvtk.vtk``: a judge must not share code with the
thing it judges.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import vtk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy


@dataclass
class Mesh:
    """The faces of an exported file, as plain arrays."""

    points: np.ndarray  # (P, 3)
    triangles: np.ndarray  # (T, 3) indices into points
    colors: np.ndarray | None  # (T, 4) colour of each triangle, 0-255
    point_data: dict[str, np.ndarray]

    @property
    def corners(self) -> np.ndarray:
        """Corner coordinates of each triangle, shape (T, 3, 3)."""
        return self.points[self.triangles]


def read_polydata(path: Path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def read_mesh(path: Path) -> Mesh:
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputData(read_polydata(path))
    triangulate.PassLinesOff()
    triangulate.PassVertsOff()
    triangulate.Update()
    data = triangulate.GetOutput()

    points = np.zeros((0, 3))
    if data.GetNumberOfPoints():
        points = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
    triangles = np.zeros((0, 3), dtype=int)
    if data.GetNumberOfPolys():
        triangles = vtk_to_numpy(data.GetPolys().GetConnectivityArray()).reshape(-1, 3)

    colors = None
    if data.GetCellData().GetScalars() is not None:
        colors = vtk_to_numpy(data.GetCellData().GetScalars()).astype(float)
    elif data.GetPointData().GetScalars() is not None and len(triangles):
        per_point = vtk_to_numpy(data.GetPointData().GetScalars()).astype(float)
        colors = per_point[triangles].mean(axis=1)

    arrays = data.GetPointData()
    point_data = {
        arrays.GetArrayName(i): vtk_to_numpy(arrays.GetArray(i))
        for i in range(arrays.GetNumberOfArrays())
    }
    return Mesh(points, triangles, colors, point_data)


def area(mesh: Mesh) -> float:
    a, b, c = np.moveaxis(mesh.corners, 1, 0)
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def bounds(mesh: Mesh) -> np.ndarray:
    """Lowest and highest corner of the box around the faces, shape (2, 3)."""
    used = mesh.corners.reshape(-1, 3)
    return np.array([used.min(axis=0), used.max(axis=0)])


def triangles_at(mesh: Mesh, spot: np.ndarray) -> np.ndarray:
    """Indices of the triangles that cover a spot, looking straight down the z axis."""
    a, b, c = np.moveaxis(mesh.corners[:, :, :2], 1, 0)
    p = np.asarray(spot)[:2]

    def side(start, end):
        edge, to_p = end - start, p - start
        return edge[:, 0] * to_p[:, 1] - edge[:, 1] * to_p[:, 0]

    sides = np.stack([side(a, b), side(b, c), side(c, a)])
    return np.flatnonzero((sides > 1e-9).all(axis=0) | (sides < -1e-9).all(axis=0))


def edge_use(mesh: Mesh, tolerance: float = 1e-4) -> tuple[Counter, int]:
    """How many triangles meet at each edge, and how many triangles are repeats.

    Coincident points count as one.

    Triangles that collapse to a line, as at the poles of a sphere, are ignored.
    """
    used = mesh.corners.reshape(-1, 3)
    # Merge points by distance. Rounding alone would split points near a cell border.
    tree = cKDTree(used)
    label = np.full(len(used), -1)
    for i in range(len(used)):
        if label[i] < 0:
            label[tree.query_ball_point(used[i], tolerance)] = i

    edges: Counter = Counter()
    seen: Counter = Counter()
    for a, b, c in label.reshape(-1, 3):
        if len({a, b, c}) == 3:
            seen[frozenset((a, b, c))] += 1
            edges.update([frozenset((a, b)), frozenset((b, c)), frozenset((c, a))])
    return edges, sum(seen.values()) - len(seen)


def picture(path: Path, width: int, height: int, frame_height: float) -> np.ndarray:
    """Photograph an exported file head-on, without lighting. Returns RGB pixels."""
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(read_polydata(path))
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().LightingOff()

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0, 0, 0)
    renderer.AddActor(actor)
    camera = renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    camera.SetPosition(0, 0, 100)
    camera.SetFocalPoint(0, 0, 0)
    camera.SetViewUp(0, 1, 0)
    camera.SetParallelScale(frame_height / 2)
    camera.SetClippingRange(1, 200)

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(0)
    window.SetSize(width, height)
    window.AddRenderer(renderer)
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    grab.Update()
    pixels = vtk_to_numpy(grab.GetOutput().GetPointData().GetScalars())
    return pixels.reshape(height, width, -1)[::-1, :, :3].copy()


def overlap(first: np.ndarray, second: np.ndarray) -> float:
    """Shared share of two silhouettes on black: 1 is identical, 0 is disjoint."""
    a, b = first.max(axis=2) > 40, second.max(axis=2) > 40
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0
