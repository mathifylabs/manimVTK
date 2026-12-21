"""VTK Mobject Adapter - Convert Manim mobjects to VTK data structures.

This module provides functions to convert various Manim mobject types
to VTK PolyData objects for export and visualization.
"""

from __future__ import annotations

import weakref
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from manimvtk import config, logger

from ._vtk import load_vtk_for_files
from .flat_shapes import (
    LinearGradient,
    build_tube,
    sample_subpath,
    split_at_colors,
    triangulate_fill,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from manimvtk.mobject.mobject import Mobject
    from manimvtk.mobject.three_d.three_dimensions import Surface
    from manimvtk.mobject.types.point_cloud_mobject import PMobject
    from manimvtk.mobject.types.vectorized_mobject import VMobject

__all__ = [
    "vmobject_to_vtk_polydata",
    "surface_to_vtk_polydata",
    "mobject_to_vtk_polydata",
    "add_scalar_field",
    "add_vector_field",
]

LINE_WIDTH_ARRAY = "LineWidth"
"""Name of the point data that holds the thickness of exported lines, in scene units."""

POINT_SIZE_ARRAY = "PointSize"
PAINT_ORDER_ARRAY = "PaintOrder"
"""Point data that says in which order Manim paints the pieces of an object: a piece
with a higher number is painted over a piece with a lower one that lies in the same
plane. All points of a piece have its number."""
"""Name of the point data that holds the size of the points of a point cloud.

It is the side of the square that Manim paints for each point, in scene units. It is 0
for points that are corners of faces and lines.
"""

NORMALS_ARRAY = "Normals"
"""Name of the point data that says which way a shaded surface faces.

A vector of zero length marks points that Manim does not shade, such as text and flat
shapes. It is not the active normals array of the file, because other programs would
then draw those points black.
"""

SMOOTH_UP_TO_DEGREES = 60
"""Patches that meet at a larger angle keep a sharp edge between them."""

SCENE_UNITS_PER_STROKE_WIDTH = 0.01
"""How thick Manim draws an outline with a stroke width of 1."""


def _get_vtk():
    """The parts of VTK that an export needs. Fails clearly if VTK is not installed."""
    return load_vtk_for_files()


def _make_polydata(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray | None = None,
    line: bool = False,
    line_width: float | np.ndarray = 0.0,
    normals: np.ndarray | None = None,
    point_size: float = 0.0,
    paint_order: int | np.ndarray = 0,
) -> Any:
    """Build PolyData from arrays.

    Every piece carries the same point data, because vtkAppendPolyData drops arrays that
    any of its inputs lack.

    Parameters
    ----------
    points : np.ndarray
        Coordinates with shape (N, 3).
    colors : np.ndarray
        RGBA colors from 0 to 255 with shape (N, 4).
    triangles : np.ndarray, optional
        Faces as point indices with shape (T, 3).
    line : bool
        Whether to connect all points by one line.
    line_width : float or np.ndarray
        Thickness of the line in scene units, for all points or for each one.
    normals : np.ndarray, optional
        Which way the surface faces at each point, with shape (N, 3) or (3,). If None,
        the points are not shaded.
    point_size : float
        Size of the points in scene units, if they are the points of a point cloud.
    paint_order : int or np.ndarray
        The place of the piece in the order of painting, for all points or for each one.
    """
    vtk = _get_vtk()
    numpy_to_vtk = vtk.numpy_to_vtk

    polydata = vtk.vtkPolyData()
    if len(points) == 0:
        return polydata

    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(np.asarray(points, dtype=np.float32), deep=True))
    polydata.SetPoints(vtk_points)

    if triangles is not None:
        polys = vtk.vtkCellArray()
        for triangle in triangles:
            polys.InsertNextCell(3, [int(i) for i in triangle])
        polydata.SetPolys(polys)
    if line:
        lines = vtk.vtkCellArray()
        lines.InsertNextCell(len(points), list(range(len(points))))
        polydata.SetLines(lines)

    vtk_colors = numpy_to_vtk(np.asarray(colors, dtype=np.uint8), deep=True)
    vtk_colors.SetName("Colors")
    polydata.GetPointData().SetScalars(vtk_colors)
    widths = np.array(np.broadcast_to(line_width, len(points)), dtype=np.float32)
    widths = numpy_to_vtk(widths, deep=True)
    widths.SetName(LINE_WIDTH_ARRAY)
    polydata.GetPointData().AddArray(widths)
    sizes = numpy_to_vtk(np.full(len(points), point_size, dtype=np.float32), deep=True)
    sizes.SetName(POINT_SIZE_ARRAY)
    polydata.GetPointData().AddArray(sizes)
    facing = np.zeros((len(points), 3), dtype=np.float32)
    if normals is not None:
        facing[:] = normals
    vtk_normals = numpy_to_vtk(facing, deep=True)
    vtk_normals.SetName(NORMALS_ARRAY)
    polydata.GetPointData().AddArray(vtk_normals)
    order = np.array(np.broadcast_to(paint_order, len(points)), dtype=np.int32)
    order = numpy_to_vtk(order, deep=True)
    order.SetName(PAINT_ORDER_ARRAY)
    polydata.GetPointData().AddArray(order)
    return polydata


def _corner_normals(outline: np.ndarray) -> np.ndarray:
    """Return which way an outline faces at each of its corners, as Manim sees it.

    Manim takes the cross product of the sides that leave a corner. The order of the
    corners therefore decides which of the two sides of a surface is lit.
    """
    ahead = np.roll(outline, -1, axis=0) - outline
    behind = np.roll(outline, 1, axis=0) - outline
    normals = np.cross(ahead, behind)
    lengths = np.linalg.norm(normals, axis=1)
    flat = lengths <= 1e-12 * max(float(np.abs(outline).max()), 1.0) ** 2
    if flat.all():
        return np.tile([0.0, 1.0, 0.0], (len(outline), 1))  # Manim's choice.
    normals[~flat] /= lengths[~flat, np.newaxis]
    # Corners where two sides line up, as at the pole of a sphere, take the average.
    mean = normals[~flat].sum(axis=0)
    normals[flat] = mean / max(float(np.linalg.norm(mean)), 1e-12)
    return normals


def _smooth_normals(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Average the normals of points that lie in the same place.

    Patches of a surface do not share points. Without this, each patch would be lit on
    its own and curved surfaces would look faceted. Normals that differ by more than
    SMOOTH_UP_TO_DEGREES are left alone, so that real edges stay sharp.
    """
    from scipy.spatial import cKDTree

    size = float(np.ptp(points, axis=0).max()) or 1.0
    limit = np.cos(np.radians(SMOOTH_UP_TO_DEGREES))
    result = normals.copy()
    tree = cKDTree(points)
    for index, group in enumerate(tree.query_ball_point(points, 1e-6 * size)):
        if len(group) > 1:
            close = [j for j in group if normals[j] @ normals[index] > limit]
            total = normals[close].sum(axis=0)
            result[index] = total / max(float(np.linalg.norm(total)), 1e-12)
    return result


def _append(parts: list[Any]) -> Any:
    """Combine several PolyData objects into one."""
    vtk = _get_vtk()

    parts = [part for part in parts if part.GetNumberOfPoints() > 0]
    if not parts:
        return vtk.vtkPolyData()
    append_filter = vtk.vtkAppendPolyData()
    for part in parts:
        append_filter.AddInputData(part)
    append_filter.Update()
    return append_filter.GetOutput()


class _Piece(NamedTuple):
    """One fill or one outline of a shape, as plain arrays."""

    points: np.ndarray
    colors: np.ndarray
    triangles: np.ndarray | None
    line: bool
    line_width: float
    normal: np.ndarray | None
    source: str
    """``"fill"``, ``"stroke"`` or ``"background stroke"``."""


def _fresh_pieces(mobj: VMobject, outlines: str) -> list[_Piece]:
    """Work out the fill and the outlines of one VMobject, without its submobjects."""
    subpaths = [
        np.asarray(path).reshape(-1, 4, 3)
        for path in mobj.get_subpaths()
        if len(path) >= 4
    ]
    pieces = []

    def add_outline(background: bool) -> None:
        width = mobj.get_stroke_width(background) * SCENE_UNITS_PER_STROKE_WIDTH
        rgbas = mobj.get_stroke_rgbas(background)
        if width <= 0 or np.max(rgbas[:, 3]) <= 0:
            return
        source = "background stroke" if background else "stroke"
        gradient = LinearGradient(mobj, rgbas)
        for curves in subpaths:
            # Colors change along straight sides too, so those need points in between.
            points = sample_subpath(curves, keep_straight=len(rgbas) == 1)
            if len(points) < 2:
                continue
            if outlines == "tubes":
                solid, triangles, centers = build_tube(points, width / 2)
                colors = gradient.colors(centers)
                pieces.append(
                    _Piece(solid, colors, triangles, False, 0.0, None, source)
                )
            else:
                colors = gradient.colors(points)
                pieces.append(_Piece(points, colors, None, True, width, None, source))

    # The same order in which Manim paints.
    add_outline(background=True)
    rgbas = mobj.get_fill_rgbas()
    if np.max(rgbas[:, 3]) > 0:
        gradient = LinearGradient(mobj, rgbas)
        points, triangles = triangulate_fill([sample_subpath(c) for c in subpaths])
        points, triangles = split_at_colors(points, triangles, gradient)
        colors = gradient.colors(points)
        normal = _flat_shape_normal(mobj)
        pieces.append(_Piece(points, colors, triangles, False, 0.0, normal, "fill"))
    add_outline(background=False)
    return pieces


def _flat_shape_normal(mobj: VMobject) -> np.ndarray | None:
    """Return which way a flat shape faces, or None if Manim does not shade it."""
    if not mobj.shade_in_3d:
        return None
    for path in mobj.get_subpaths():
        if len(path) >= 12:
            # Manim shades a flat shape by the direction at its first corner.
            return _corner_normals(np.asarray(path).reshape(-1, 4, 3)[:, 0])[0]
        if len(path) >= 4:
            break
    return None


class _Remembered:
    """The pieces of a shape as they were worked out, and what they were worked out from."""

    def __init__(self, mobj: VMobject, look: tuple, pieces: list[_Piece]) -> None:
        self.shape = weakref.ref(mobj)
        self.look = look
        self.pieces = pieces
        self.points = np.array(mobj.points, dtype=float)
        self.center = self.points.mean(axis=0)
        self.offsets = self.points - self.center
        self.size = float(np.abs(self.offsets).max())
        self.solve = np.linalg.pinv(self.offsets, rcond=1e-9)
        self.rank = int(np.linalg.matrix_rank(self.offsets, tol=1e-9 * self.size))


_remembered: dict[int, _Remembered] | None = None
SAME_SHAPE_WITHIN = 1e-9
"""How far a shape may be from a moved copy of its former self, relative to its size."""


@contextmanager
def reusing_shapes(memory: dict) -> Iterator[None]:
    """Let conversions reuse the work on shapes that have only moved since last time.

    Sampling the curves of a shape and filling it is most of the work of an export. A
    shape that was moved, turned, resized, stretched or recolored still has the same
    curves and the same fill, so its points only need to be moved along.

    Parameters
    ----------
    memory : dict
        Where the shapes are remembered. Pass the same one for every frame.
    """
    global _remembered
    before, _remembered = _remembered, memory
    try:
        yield
    finally:
        _remembered = before


def _look(mobj: VMobject, outlines: str) -> tuple | None:
    """Describe what decides the pieces of a shape besides its points and its colors.

    Returns None for a shape whose pieces also depend on where it is, as with a
    gradient, which follows the frame around the shape.
    """
    look: list = [outlines]
    for rgbas, width in (
        (mobj.get_stroke_rgbas(True), mobj.get_stroke_width(True)),
        (mobj.get_fill_rgbas(), 1.0),
        (mobj.get_stroke_rgbas(False), mobj.get_stroke_width(False)),
    ):
        visible = bool(width > 0 and np.max(rgbas[:, 3]) > 0)
        if visible and len(rgbas) != 1:
            return None
        # A tube is as thick as the outline, a line only says how thick it is.
        look.append((visible, float(width) if outlines == "tubes" else None))
    return tuple(look)


def _moved_pieces(mobj: VMobject, known: _Remembered, outlines: str) -> list | None:
    """Move the remembered pieces of a shape to where it is now, if that is exact."""
    points = np.asarray(mobj.points, dtype=float)
    if points.shape != known.points.shape:
        return None
    center = points.mean(axis=0)
    offsets = points - center
    within = SAME_SHAPE_WITHIN * max(known.size, float(np.abs(offsets).max()))

    if np.abs(offsets - known.offsets).max() <= within:
        move = None  # Only shifted.
    else:
        move = known.solve @ offsets
        if np.abs(known.offsets @ move - offsets).max() > within:
            return None  # The shape itself changed.
        stretch = np.linalg.svd(move, compute_uv=False)[: known.rank]
        if known.rank == 0 or stretch[-1] < 1e-3 * stretch[0]:
            return None  # Squashed flat. A fresh look decides what is left of it.
        if outlines == "tubes":
            # The corners of a tube depend on how its path lies in space, so a tube
            # that was turned or resized is not the same as a new one.
            return None

    colors = {
        "background stroke": mobj.get_stroke_rgbas(True)[0],
        "fill": mobj.get_fill_rgbas()[0],
        "stroke": mobj.get_stroke_rgbas(False)[0],
    }
    widths = {
        "background stroke": mobj.get_stroke_width(True),
        "stroke": mobj.get_stroke_width(False),
    }
    normal = _flat_shape_normal(mobj)
    pieces = []
    for piece in known.pieces:
        moved = piece.points - known.center
        moved = (moved if move is None else moved @ move) + center
        color = np.rint(255 * np.asarray(colors[piece.source], dtype=float))
        pieces.append(
            piece._replace(
                points=moved,
                colors=np.tile(color.astype(np.uint8), (len(moved), 1)),
                line_width=(
                    widths[piece.source] * SCENE_UNITS_PER_STROKE_WIDTH
                    if piece.line
                    else 0.0
                ),
                normal=normal if piece.source == "fill" else None,
            )
        )
    return pieces


def _flat_shape_pieces(mobj: VMobject, outlines: str) -> list[_Piece]:
    """Return the fill and the outlines of one VMobject, without its submobjects."""
    if _remembered is None:
        return _fresh_pieces(mobj, outlines)
    look = _look(mobj, outlines)
    known = _remembered.get(id(mobj))
    if (
        look is not None
        and known is not None
        and known.shape() is mobj
        and known.look == look
    ):
        pieces = _moved_pieces(mobj, known, outlines)
        if pieces is not None:
            return pieces
    pieces = _fresh_pieces(mobj, outlines)
    if look is not None:
        _remembered[id(mobj)] = _Remembered(mobj, look, pieces)
    else:
        _remembered.pop(id(mobj), None)
    return pieces


def _pieces_to_polydata(pieces: list[_Piece], first: int = 0) -> Any:
    """Build one PolyData from pieces, with their points and cells in the given order.

    That is the order in which Manim paints them. ``first`` is the number of the first
    piece in it.
    """
    vtk = _get_vtk()
    pieces = [piece for piece in pieces if len(piece.points) > 0]
    if not pieces:
        return vtk.vtkPolyData()

    counts = [len(piece.points) for piece in pieces]
    starts = np.concatenate([[0], np.cumsum(counts)])
    normals = np.zeros((starts[-1], 3), dtype=np.float32)
    widths = np.zeros(starts[-1], dtype=np.float32)
    faces, line_ends, line_points = [], [0], []
    for piece, start, count in zip(pieces, starts, counts):
        if piece.normal is not None:
            normals[start : start + count] = piece.normal
        if piece.line:
            widths[start : start + count] = piece.line_width
            line_points.append(np.arange(start, start + count))
            line_ends.append(line_ends[-1] + count)
        if piece.triangles is not None and len(piece.triangles) > 0:
            faces.append(np.asarray(piece.triangles, dtype=np.int64) + start)

    polydata = _make_polydata(
        np.concatenate([piece.points for piece in pieces]),
        np.concatenate([piece.colors for piece in pieces]),
        line_width=widths,
        normals=normals,
        paint_order=first + np.repeat(np.arange(len(pieces)), counts),
    )
    if faces:
        corners = np.concatenate(faces).reshape(-1)
        polydata.SetPolys(_cells(np.arange(0, len(corners) + 1, 3), corners))
    if line_points:
        polydata.SetLines(_cells(np.array(line_ends), np.concatenate(line_points)))
    return polydata


def _cells(ends: np.ndarray, corners: np.ndarray) -> Any:
    """Build cells from the indices of their points. Cell ``i`` has ``corners[ends[i]:ends[i + 1]]``."""
    vtk = _get_vtk()
    cells = vtk.vtkCellArray()
    cells.SetData(
        vtk.numpy_to_vtkIdTypeArray(np.asarray(ends, dtype=np.int64), deep=True),
        vtk.numpy_to_vtkIdTypeArray(np.asarray(corners, dtype=np.int64), deep=True),
    )
    return cells


def vmobject_to_vtk_polydata(mobj: VMobject, outlines: str | None = None) -> Any:
    """Convert a VMobject and all its submobjects to VTK PolyData.

    See :func:`mobject_to_vtk_polydata`, which does the same for any mobject.
    """
    return mobject_to_vtk_polydata(mobj, outlines)


_seen_height: float | None = None


@contextmanager
def seen_by(camera: Any) -> Iterator[None]:
    """Convert point clouds for the picture that a camera takes.

    Manim paints each point of a point cloud as a number of pixels. How large that is in
    the scene depends on how much of the scene the camera shows.

    Parameters
    ----------
    camera : Camera, optional
        The camera of the scene. If None, uses Manim's default view.
    """
    global _seen_height
    before = _seen_height
    _seen_height = float(camera.frame_height) if camera is not None else None
    try:
        yield
    finally:
        _seen_height = before


def point_size_in_scene_units(stroke_width: float) -> float:
    """Return the side of the square that Manim paints for a point of a point cloud."""
    height = config.frame_height if _seen_height is None else _seen_height
    # Manim paints every point as a square of whole pixels of the video.
    return float(int(stroke_width) * height / config.pixel_height)


def _point_cloud_to_vtk_polydata(mobj: PMobject, paint_order: int = 0) -> Any:
    """Convert the dots of a point cloud, without its submobjects."""
    vtk = _get_vtk()

    size = point_size_in_scene_units(mobj.stroke_width)
    polydata = _make_polydata(
        mobj.points,
        np.rint(255 * mobj.rgbas),
        point_size=float(size),
        paint_order=paint_order,
    )
    dots = vtk.vtkCellArray()
    for i in range(len(mobj.points)):
        dots.InsertNextCell(1, [i])
    polydata.SetVerts(dots)
    return polydata


def surface_to_vtk_polydata(
    surface: Surface,
    u_range: tuple[float, float] | None = None,
    v_range: tuple[float, float] | None = None,
    resolution: tuple[int, int] = (50, 50),
    paint_order: int = 0,
) -> Any:
    """Convert a Surface mobject to VTK PolyData.

    Parameters
    ----------
    surface : Surface
        The Surface mobject to convert.
    u_range : tuple[float, float], optional
        The range of the u parameter. If None, uses surface's default.
    v_range : tuple[float, float], optional
        The range of the v parameter. If None, uses surface's default.
    resolution : tuple[int, int]
        The number of points in (u, v) directions.
    paint_order : int
        The place of the surface in the order of painting. All its faces share it,
        because they are sorted by how far away they are, not by this order.

    Returns
    -------
    vtkPolyData
        A VTK PolyData object containing the surface mesh.
    """
    vtk = _get_vtk()

    points: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    triangles: list[list[int]] = []
    patch_points: list[int] = []
    count = 0

    # A Surface is a group of patches on a (u, v) grid. Each has its own color, so they
    # do not share points. Subclasses such as Cylinder also contain circles as end caps.
    for face in surface.family_members_with_points():
        if face.get_num_curves() == 0:
            continue  # A lone helper point, as at the tip of a Cone.
        if hasattr(face, "u_index"):
            # The edges of a patch bulge a little. Connecting its corners with straight
            # lines instead keeps neighbors joined and free of overlaps.
            outline = face.get_start_anchors()
        else:
            outline = sample_subpath(face.points.reshape(-1, 4, 3))[:-1]

        facing = np.zeros((len(outline), 3))
        if face.shade_in_3d:
            if hasattr(face, "u_index"):
                facing = _corner_normals(outline)
                patch_points += range(count, count + len(outline))
            else:
                facing[:] = _corner_normals(face.get_start_anchors())[0]
        normals.append(facing)

        rgba = [*face.get_fill_color().to_rgb(), face.get_fill_opacity()]
        points.append(outline)
        colors.append(np.tile(np.rint(255 * np.array(rgba)), (len(outline), 1)))
        triangles += [
            [count, count + i, count + i + 1] for i in range(1, len(outline) - 1)
        ]
        count += len(outline)

    if not points:
        return vtk.vtkPolyData()
    all_points, all_normals = np.concatenate(points), np.concatenate(normals)
    if patch_points:
        # Only the patches of the grid are smoothed, not the end caps against them.
        all_normals[patch_points] = _smooth_normals(
            all_points[patch_points], all_normals[patch_points]
        )
    return _make_polydata(
        all_points,
        np.concatenate(colors),
        triangles,
        normals=all_normals,
        paint_order=paint_order,
    )


def mobject_to_vtk_polydata(mobj: Mobject, outlines: str | None = None) -> Any:
    """Convert a mobject and all its submobjects to VTK PolyData.

    Fills become triangles, outlines become lines or tubes, and the dots of point clouds
    become vertices. What Manim does not draw is left out: parts that are fully
    transparent or have no width, and helpers such as a ValueTracker. Images are not
    supported and cause a warning.

    Parameters
    ----------
    mobj : Mobject
        The mobject to convert.
    outlines : str, optional
        ``"lines"`` for lines that carry their thickness as ``LineWidth`` point data, in
        scene units, or ``"tubes"`` for solid tubes of that thickness. If None, uses
        ``config.vtk_outlines``.

    Returns
    -------
    vtkPolyData
        A VTK PolyData object containing the mobject geometry.
    """
    from manimvtk.mobject.three_d.three_dimensions import Surface
    from manimvtk.mobject.types.image_mobject import AbstractImageMobject
    from manimvtk.mobject.types.point_cloud_mobject import PMobject
    from manimvtk.mobject.types.vectorized_mobject import VMobject

    outlines = outlines or config.vtk_outlines
    parts: list[Any] = []
    pieces: list[_Piece] = []
    painted = 0  # How many pieces are in the parts so far.

    def finish_pieces() -> None:
        # Flat shapes that follow each other become one part, in a single step.
        nonlocal painted
        if pieces:
            parts.append(_pieces_to_polydata(pieces, painted))
            painted += len(pieces)
            pieces.clear()

    def collect(member: Mobject) -> None:
        nonlocal painted
        if isinstance(member, Surface):
            # A Surface converts its own faces.
            finish_pieces()
            parts.append(surface_to_vtk_polydata(member, paint_order=painted))
            painted += 1
            return
        if isinstance(member, AbstractImageMobject):
            logger.warning("VTK export does not support images. Leaving one out.")
        elif len(member.points) > 0:
            if isinstance(member, VMobject):
                pieces.extend(_flat_shape_pieces(member, outlines))
            elif isinstance(member, PMobject):
                finish_pieces()
                parts.append(_point_cloud_to_vtk_polydata(member, painted))
                painted += 1
        for submobject in member.submobjects:
            collect(submobject)

    collect(mobj)
    finish_pieces()
    return _append(parts)


def add_scalar_field(polydata: Any, name: str, values: np.ndarray) -> None:
    """Add a scalar field to VTK PolyData for visualization.

    Parameters
    ----------
    polydata : vtkPolyData
        The VTK PolyData to add the scalar field to.
    name : str
        The name of the scalar field (e.g., "pressure", "temperature").
    values : np.ndarray
        Array of scalar values, one per point.
    """
    vtk = _get_vtk()

    arr = vtk.vtkFloatArray()
    arr.SetName(name)
    arr.SetNumberOfComponents(1)

    for val in values:
        arr.InsertNextValue(float(val))

    polydata.GetPointData().AddArray(arr)


def add_vector_field(polydata: Any, name: str, vectors: np.ndarray) -> None:
    """Add a vector field to VTK PolyData for visualization.

    Parameters
    ----------
    polydata : vtkPolyData
        The VTK PolyData to add the vector field to.
    name : str
        The name of the vector field (e.g., "velocity").
    vectors : np.ndarray
        Array of vectors with shape (N, 3), one per point.
    """
    vtk = _get_vtk()

    arr = vtk.vtkFloatArray()
    arr.SetName(name)
    arr.SetNumberOfComponents(3)

    for vec in vectors:
        arr.InsertNextTuple3(float(vec[0]), float(vec[1]), float(vec[2]))

    polydata.GetPointData().SetVectors(arr)
