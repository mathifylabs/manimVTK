"""VTK Mobject Adapter - Convert Manim mobjects to VTK data structures.

This module provides functions to convert various Manim mobject types
to VTK PolyData objects for export and visualization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from manimvtk.mobject.mobject import Mobject
    from manimvtk.mobject.three_d.three_dimensions import Surface
    from manimvtk.mobject.types.vectorized_mobject import VMobject

__all__ = [
    "vmobject_to_vtk_polydata",
    "surface_to_vtk_polydata",
    "mobject_to_vtk_polydata",
    "add_scalar_field",
    "add_vector_field",
]

# Constants for stroke/fill detection
MIN_VISIBLE_OPACITY = 0.01
"""Minimum opacity threshold for considering a stroke or fill as visible."""

SAMPLES_PER_BEZIER_CURVE = 10
"""Number of sample points per bezier curve segment when exporting as lines."""


def _get_vtk():
    """Lazy import of VTK to avoid import errors when VTK is not installed."""
    try:
        import vtk

        return vtk
    except ImportError as e:
        raise ImportError(
            "VTK is required for the VTK renderer. "
            "Install it with: pip install vtk"
        ) from e


def _should_export_as_lines(mobj: VMobject) -> bool:
    """Check if mobject should be exported as VTK lines rather than polygons.

    Mobjects with visible stroke but no/low fill are better represented as
    polylines in VTK for proper visualization of axes, lines, and curves.

    Parameters
    ----------
    mobj : VMobject
        The VMobject to check.

    Returns
    -------
    bool
        True if the mobject should be exported as lines, False otherwise.
    """
    try:
        stroke_opacity = mobj.get_stroke_opacity()
        fill_opacity = mobj.get_fill_opacity()
        stroke_width = mobj.get_stroke_width()

        # If has visible stroke but no/low fill, export as lines
        has_visible_stroke = stroke_opacity > MIN_VISIBLE_OPACITY and stroke_width > 0
        has_visible_fill = fill_opacity > MIN_VISIBLE_OPACITY

        return has_visible_stroke and not has_visible_fill
    except (AttributeError, TypeError):
        return False


def _sample_bezier_curves(
    mobj: VMobject, samples_per_curve: int = SAMPLES_PER_BEZIER_CURVE
) -> list[np.ndarray]:
    """Sample points along the bezier curves of a VMobject.

    Parameters
    ----------
    mobj : VMobject
        The VMobject to sample.
    samples_per_curve : int
        Number of sample points per bezier curve segment.

    Returns
    -------
    list[np.ndarray]
        List of sampled points along the curves.
    """
    try:
        num_curves = mobj.get_num_curves()
        if num_curves == 0:
            # Return the raw points if no curves defined
            return list(mobj.points)

        total_samples = samples_per_curve * num_curves + 1
        t_values = np.linspace(0, 1, total_samples)
        return [mobj.point_from_proportion(t) for t in t_values]
    except (AttributeError, TypeError, ZeroDivisionError):
        # Fallback to raw points
        return list(mobj.points)


def vmobject_to_vtk_polydata(mobj: VMobject) -> Any:
    """Convert a VMobject (2D shape) to VTK PolyData.

    This function handles both filled shapes (exported as polygons) and
    stroke-based shapes like lines and axes (exported as polylines).

    Parameters
    ----------
    mobj : VMobject
        The VMobject to convert.

    Returns
    -------
    vtkPolyData
        A VTK PolyData object containing the mobject geometry.
    """
    vtk = _get_vtk()

    points = vtk.vtkPoints()
    polys = vtk.vtkCellArray()
    lines = vtk.vtkCellArray()
    colors = vtk.vtkUnsignedCharArray()
    colors.SetNumberOfComponents(4)
    colors.SetName("Colors")

    # Get points from the mobject
    pts = mobj.points  # Shape: (N, 3)

    # If the mobject has no direct points but has submobjects (like VGroup),
    # collect geometry from all child mobjects with points
    submobjects = getattr(mobj, "submobjects", [])
    if len(pts) == 0 and len(submobjects) > 0:
        return _vgroup_to_vtk_polydata(mobj)

    if len(pts) == 0:
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        return polydata

    # Determine if this should be exported as lines (stroke-based) or polygons (fill-based)
    export_as_lines = _should_export_as_lines(mobj)

    if export_as_lines:
        # Sample bezier curves for smooth line representation
        sampled_pts = _sample_bezier_curves(mobj)

        # Add sampled points to vtkPoints
        for p in sampled_pts:
            points.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))

        # Create a polyline from all sampled points
        if len(sampled_pts) >= 2:
            polyline = vtk.vtkPolyLine()
            polyline.GetPointIds().SetNumberOfIds(len(sampled_pts))
            for i in range(len(sampled_pts)):
                polyline.GetPointIds().SetId(i, i)
            lines.InsertNextCell(polyline)

        # Get stroke color for lines
        try:
            color = mobj.get_stroke_color()
            rgba = color.to_rgba() if hasattr(color, "to_rgba") else [1.0, 1.0, 1.0, 1.0]
            stroke_opacity = mobj.get_stroke_opacity() if hasattr(mobj, "get_stroke_opacity") else 1.0
            # Combine color's alpha with stroke opacity
            combined_opacity = rgba[3] * stroke_opacity if len(rgba) > 3 else stroke_opacity
            rgba_int = [int(c * 255) for c in rgba[:3]] + [int(combined_opacity * 255)]
        except Exception:
            rgba_int = [255, 255, 255, 255]

        # Add colors for each sampled point
        for _ in range(len(sampled_pts)):
            colors.InsertNextTuple4(*rgba_int)

    else:
        # Export as polygons (filled shapes)
        # Add points to vtkPoints
        for p in pts:
            points.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))

        # Try to get triangulation if available
        try:
            triangulation = mobj.get_triangulation()
            if triangulation is not None and len(triangulation) > 0:
                # Use triangulation indices
                for i in range(0, len(triangulation), 3):
                    if i + 2 < len(triangulation):
                        triangle = vtk.vtkTriangle()
                        triangle.GetPointIds().SetId(0, int(triangulation[i]))
                        triangle.GetPointIds().SetId(1, int(triangulation[i + 1]))
                        triangle.GetPointIds().SetId(2, int(triangulation[i + 2]))
                        polys.InsertNextCell(triangle)
            else:
                # Fallback: create polygon from points
                _create_polygon_from_points(vtk, polys, len(pts))
        except (AttributeError, TypeError):
            # No triangulation available, create simple polygon
            _create_polygon_from_points(vtk, polys, len(pts))

        # Get fill color information
        try:
            color = mobj.get_color()
            rgba = color.to_rgba() if hasattr(color, "to_rgba") else [1.0, 1.0, 1.0, 1.0]
            rgba_int = [int(c * 255) for c in rgba[:3]] + [
                int(mobj.get_fill_opacity() * 255 if hasattr(mobj, "get_fill_opacity") else 255)
            ]
        except Exception:
            rgba_int = [255, 255, 255, 255]

        # Add colors for each point
        for _ in range(len(pts)):
            colors.InsertNextTuple4(*rgba_int)

    # Create PolyData
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    if polys.GetNumberOfCells() > 0:
        polydata.SetPolys(polys)
    if lines.GetNumberOfCells() > 0:
        polydata.SetLines(lines)
    polydata.GetPointData().SetScalars(colors)

    return polydata


def _create_polygon_from_points(vtk: Any, polys: Any, num_points: int) -> None:
    """Create a polygon cell from sequential points."""
    if num_points < 3:
        return

    polygon = vtk.vtkPolygon()
    polygon.GetPointIds().SetNumberOfIds(num_points)
    for i in range(num_points):
        polygon.GetPointIds().SetId(i, i)
    polys.InsertNextCell(polygon)


def _vgroup_to_vtk_polydata(mobj: VMobject) -> Any:
    """Convert a VGroup (container of VMobjects) to VTK PolyData.

    This function handles VGroups by recursively collecting geometry from
    all child mobjects that have points, and combining them into a single
    PolyData using vtkAppendPolyData.

    Parameters
    ----------
    mobj : VMobject
        The VGroup or container mobject to convert.

    Returns
    -------
    vtkPolyData
        A VTK PolyData object containing the combined geometry of all children.
    """
    vtk = _get_vtk()

    from manimvtk.mobject.three_d.three_dimensions import Surface

    # Use vtkAppendPolyData to combine all child geometries
    append_filter = vtk.vtkAppendPolyData()

    def collect(member: Mobject) -> None:
        # A Surface converts its own faces, so that it exports the same in a group.
        is_surface = isinstance(member, Surface)
        if is_surface or len(member.points) > 0:
            convert = surface_to_vtk_polydata if is_surface else vmobject_to_vtk_polydata
            polydata = convert(member)
            if polydata.GetNumberOfPoints() > 0:
                append_filter.AddInputData(polydata)
        if not is_surface:
            for submobject in member.submobjects:
                collect(submobject)

    collect(mobj)

    if append_filter.GetNumberOfInputConnections(0) == 0:
        # No valid geometry was added
        return vtk.vtkPolyData()

    append_filter.Update()
    return append_filter.GetOutput()


def _sample_outline(
    mobj: VMobject, samples_per_curve: int = SAMPLES_PER_BEZIER_CURVE
) -> np.ndarray:
    """Return points along a closed outline of cubic bezier curves.

    Parameters
    ----------
    mobj : VMobject
        The VMobject to sample.
    samples_per_curve : int
        Number of sample points per curve.

    Returns
    -------
    np.ndarray
        The points in order, with shape (N, 3). The first point is not repeated.
    """
    t = np.linspace(0, 1, samples_per_curve, endpoint=False)[:, np.newaxis]
    return np.concatenate(
        [
            (1 - t) ** 3 * start
            + 3 * (1 - t) ** 2 * t * handle1
            + 3 * (1 - t) * t**2 * handle2
            + t**3 * end
            for start, handle1, handle2, end in mobj.get_cubic_bezier_tuples()
        ]
    )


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

    points = vtk.vtkPoints()
    polys = vtk.vtkCellArray()
    colors = vtk.vtkUnsignedCharArray()
    colors.SetNumberOfComponents(4)
    colors.SetName("Colors")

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
            outline = _sample_outline(face)

        rgba = [*face.get_fill_color().to_rgb(), face.get_fill_opacity()]
        rgba_int = [round(255 * float(c)) for c in rgba]

        first = points.GetNumberOfPoints()
        for p in outline:
            points.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
            colors.InsertNextTuple4(*rgba_int)
        for i in range(1, len(outline) - 1):
            polys.InsertNextCell(3, [first, first + i, first + i + 1])

    polydata = vtk.vtkPolyData()
    if points.GetNumberOfPoints() == 0:
        return polydata

    polydata.SetPoints(points)
    polydata.SetPolys(polys)
    polydata.GetPointData().SetScalars(colors)

    return polydata


def mobject_to_vtk_polydata(mobj: Mobject) -> Any:
    """Convert any Mobject to VTK PolyData.

    This is a dispatcher that selects the appropriate conversion
    function based on the mobject type.

    Parameters
    ----------
    mobj : Mobject
        The mobject to convert.

    Returns
    -------
    vtkPolyData
        A VTK PolyData object containing the mobject geometry.
    """
    vtk = _get_vtk()

    # Try to import types for checking
    try:
        from manimvtk.mobject.three_d.three_dimensions import Surface

        if isinstance(mobj, Surface):
            return surface_to_vtk_polydata(mobj)
    except ImportError:
        pass

    try:
        from manimvtk.mobject.types.vectorized_mobject import VMobject

        if isinstance(mobj, VMobject):
            return vmobject_to_vtk_polydata(mobj)
    except ImportError:
        pass

    # Generic fallback: just use points
    points = vtk.vtkPoints()
    pts = mobj.points if hasattr(mobj, "points") else []

    for p in pts:
        points.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)

    return polydata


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
