"""VTK Mobject Adapter - Convert Manim mobjects to VTK data structures.

This module provides functions to convert various Manim mobject types
to VTK PolyData objects for export and visualization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from manimvtk import config, logger

from .flat_shapes import (
    LinearGradient,
    build_tube,
    sample_subpath,
    split_at_colors,
    triangulate_fill,
)

if TYPE_CHECKING:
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
    """Lazy import of VTK to avoid import errors when VTK is not installed."""
    try:
        import vtk

        return vtk
    except ImportError as e:
        raise ImportError(
            "VTK is required for the VTK renderer. Install it with: pip install vtk"
        ) from e


def _make_polydata(
    points: np.ndarray,
    colors: np.ndarray,
    triangles: np.ndarray | None = None,
    line: bool = False,
    line_width: float = 0.0,
    normals: np.ndarray | None = None,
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
    line_width : float
        Thickness of the line in scene units.
    normals : np.ndarray, optional
        Which way the surface faces at each point, with shape (N, 3) or (3,). If None,
        the points are not shaded.
    """
    vtk = _get_vtk()
    from vtk.util.numpy_support import numpy_to_vtk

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
    widths = numpy_to_vtk(np.full(len(points), line_width, dtype=np.float32), deep=True)
    widths.SetName(LINE_WIDTH_ARRAY)
    polydata.GetPointData().AddArray(widths)
    facing = np.zeros((len(points), 3), dtype=np.float32)
    if normals is not None:
        facing[:] = normals
    vtk_normals = numpy_to_vtk(facing, deep=True)
    vtk_normals.SetName(NORMALS_ARRAY)
    polydata.GetPointData().AddArray(vtk_normals)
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


def _flat_shape_parts(mobj: VMobject, outlines: str) -> list[Any]:
    """Convert the fill and the outlines of one VMobject, without its submobjects."""
    subpaths = [
        np.asarray(path).reshape(-1, 4, 3)
        for path in mobj.get_subpaths()
        if len(path) >= 4
    ]
    parts = []

    def add_outline(background: bool) -> None:
        width = mobj.get_stroke_width(background) * SCENE_UNITS_PER_STROKE_WIDTH
        rgbas = mobj.get_stroke_rgbas(background)
        if width <= 0 or np.max(rgbas[:, 3]) <= 0:
            return
        gradient = LinearGradient(mobj, rgbas)
        for curves in subpaths:
            # Colors change along straight sides too, so those need points in between.
            points = sample_subpath(curves, keep_straight=len(rgbas) == 1)
            if len(points) < 2:
                continue
            if outlines == "tubes":
                solid, triangles, centers = build_tube(points, width / 2)
                parts.append(_make_polydata(solid, gradient.colors(centers), triangles))
            else:
                colors = gradient.colors(points)
                parts.append(
                    _make_polydata(points, colors, line=True, line_width=width)
                )

    # The same order in which Manim paints.
    add_outline(background=True)
    rgbas = mobj.get_fill_rgbas()
    if np.max(rgbas[:, 3]) > 0:
        gradient = LinearGradient(mobj, rgbas)
        points, triangles = triangulate_fill([sample_subpath(c) for c in subpaths])
        points, triangles = split_at_colors(points, triangles, gradient)
        normal = None
        if mobj.shade_in_3d and len(subpaths[0]) > 2:
            # Manim shades a flat shape by the direction at its first corner.
            normal = _corner_normals(subpaths[0][:, 0])[0]
        parts.append(
            _make_polydata(points, gradient.colors(points), triangles, normals=normal)
        )
    add_outline(background=False)
    return parts


def vmobject_to_vtk_polydata(mobj: VMobject, outlines: str | None = None) -> Any:
    """Convert a VMobject and all its submobjects to VTK PolyData.

    See :func:`mobject_to_vtk_polydata`, which does the same for any mobject.
    """
    return mobject_to_vtk_polydata(mobj, outlines)


def _point_cloud_to_vtk_polydata(mobj: PMobject) -> Any:
    """Convert the dots of a point cloud, without its submobjects."""
    vtk = _get_vtk()

    polydata = _make_polydata(mobj.points, np.rint(255 * mobj.rgbas))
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
        all_points, np.concatenate(colors), triangles, normals=all_normals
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
    parts = []

    def collect(member: Mobject) -> None:
        if isinstance(member, Surface):
            # A Surface converts its own faces.
            parts.append(surface_to_vtk_polydata(member))
            return
        if isinstance(member, AbstractImageMobject):
            logger.warning("VTK export does not support images. Leaving one out.")
        elif len(member.points) > 0:
            if isinstance(member, VMobject):
                parts.extend(_flat_shape_parts(member, outlines))
            elif isinstance(member, PMobject):
                parts.append(_point_cloud_to_vtk_polydata(member))
        for submobject in member.submobjects:
            collect(submobject)

    collect(mobj)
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
