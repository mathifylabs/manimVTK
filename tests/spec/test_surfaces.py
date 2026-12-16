"""Checks for the SURF promises. See promises.toml for what each one means."""

from __future__ import annotations

import numpy as np
import pytest
import vtk
from hypothesis import example, given
from hypothesis import strategies as st

from manimvtk import PI, Cone, Cylinder, Sphere, Surface, Torus, VGroup, tempconfig
from manimvtk.camera.three_d_camera import ThreeDCamera
from manimvtk.vtk import vtk_mobject_adapter

from . import oracles
from .strategies import Sheet, colors, flat_sheets, number, sheets

SIMPLE = Sheet((0.0, 1.0), (0.0, 1.0), (1, 1))


def spots_in_each_cell(sheet: Sheet):
    """Two spots per grid cell of a flat sheet, one on each side of both diagonals."""
    grid = sheet.grid()
    for i in range(sheet.resolution[0]):
        for j in range(sheet.resolution[1]):
            low, high = grid[i, j], grid[i + 1, j + 1]
            for du, dv in ((0.21, 0.33), (0.79, 0.67)):
                yield (i, j), low + (high - low) * [du, dv, 0]


# SURF-1: no holes, no double layers


@pytest.mark.promise("SURF-1")
@given(sheet=flat_sheets)
@example(sheet=SIMPLE)
def test_every_spot_is_covered_once(export, sheet):
    mesh = oracles.read_mesh(export(sheet.build()))
    for cell, spot in spots_in_each_cell(sheet):
        layers = len(oracles.triangles_at(mesh, spot))
        assert layers == 1, f"cell {cell} has {layers} layers at {spot}, not 1"


@pytest.mark.promise("SURF-1")
@pytest.mark.parametrize("shape", [Sphere, Torus])
def test_closed_shapes_are_watertight(export, shape):
    edges, doubled = oracles.edge_use(
        oracles.read_mesh(export(shape(resolution=(12, 12))))
    )
    assert edges, "no faces were exported"
    # Doubled faces would hide a hole, because their edges still come in pairs.
    assert not doubled, f"{doubled} faces are doubled"
    leaks = [uses for uses in edges.values() if uses != 2]
    assert not leaks, f"{len(leaks)} of {len(edges)} edges do not join two faces"


# SURF-2: right place, right size


@pytest.mark.promise("SURF-2")
@given(sheet=sheets)
def test_faces_span_the_formula(export, sheet):
    corners = oracles.read_mesh(export(sheet.build())).corners.reshape(-1, 3)
    expected = sheet.grid().reshape(-1, 3)
    assert len(corners), "no faces were exported"
    # Every face corner is a point of the formula's grid.
    gaps = np.linalg.norm(corners[:, None] - expected[None], axis=2).min(axis=1)
    assert gaps.max() < 1e-4
    # And the faces reach every side of it.
    np.testing.assert_allclose(corners.min(axis=0), expected.min(axis=0), atol=1e-4)
    np.testing.assert_allclose(corners.max(axis=0), expected.max(axis=0), atol=1e-4)


@pytest.mark.promise("SURF-2")
@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (lambda: Sphere(radius=1.5, resolution=(40, 40)), 4 * PI * 1.5**2),
        (
            lambda: Torus(major_radius=2, minor_radius=0.5, resolution=(40, 40)),
            4 * PI**2 * 2 * 0.5,
        ),
        (
            lambda: Surface(
                lambda u, v: np.array([u, v, u]), u_range=[0, 2], v_range=[0, 3]
            ),
            6 * 2**0.5,
        ),
        (lambda: Cylinder(radius=1, height=2, resolution=(40, 40)), 6 * PI),
        (
            lambda: Cone(base_radius=1, height=1, show_base=True, resolution=(40, 40)),
            PI * (1 + 2**0.5),
        ),
    ],
    ids=["sphere", "torus", "slope", "cylinder", "cone"],
)
def test_area_matches_the_textbook(export, make, expected):
    assert oracles.area(oracles.read_mesh(export(make()))) == pytest.approx(
        expected, rel=0.01
    )


# SURF-3: moves with the scene


@pytest.mark.promise("SURF-3")
@given(
    sheet=sheets,
    shift=st.tuples(*[number(-5, 5)] * 3),
    angle=number(-3, 3),
    factor=number(0.2, 4),
)
def test_export_follows_the_surface(export, sheet, shift, angle, factor):
    still = oracles.read_mesh(export(sheet.build(), "still"))
    moved = sheet.build()
    moved.scale(factor, about_point=np.zeros(3))
    moved.rotate(angle, about_point=np.zeros(3))
    moved.shift(np.array(shift))
    result = oracles.read_mesh(export(moved, "moved"))

    cos, sin = np.cos(angle), np.sin(angle)
    turn = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    expected = factor * still.corners @ turn.T + np.array(shift)
    assert len(expected), "no faces were exported"
    np.testing.assert_allclose(result.corners, expected, atol=1e-3)


# SURF-4 and SURF-5: colours and transparency


def exported_colors(export, sheet, **style):
    mesh = oracles.read_mesh(export(sheet.build(**style)))
    found = [
        (cell, mesh.colors[k])
        for cell, spot in spots_in_each_cell(sheet)
        for k in oracles.triangles_at(mesh, spot)
    ]
    assert found, "no faces were exported"
    return found


@pytest.mark.promise("SURF-4")
@given(sheet=flat_sheets, color=colors)
def test_single_color(export, sheet, color):
    style = {"checkerboard_colors": False, "fill_color": color}
    for _, rgba in exported_colors(export, sheet, **style):
        np.testing.assert_allclose(rgba[:3], color.to_int_rgb(), atol=1.01)


@pytest.mark.promise("SURF-4")
@given(sheet=flat_sheets, first=colors, second=colors)
def test_checkerboard_colors(export, sheet, first, second):
    style = {"checkerboard_colors": [first, second]}
    for (i, j), rgba in exported_colors(export, sheet, **style):
        expected = [first, second][(i + j) % 2]
        np.testing.assert_allclose(rgba[:3], expected.to_int_rgb(), atol=1.01)


@pytest.mark.promise("SURF-5")
@given(sheet=flat_sheets, opacity=number(0.05, 1))
@example(sheet=SIMPLE, opacity=0.5)
def test_transparency(export, sheet, opacity):
    for _, rgba in exported_colors(export, sheet, fill_opacity=opacity):
        assert rgba[3] == pytest.approx(255 * opacity, abs=1.01)


# SURF-6: data stays attached


@pytest.mark.promise("SURF-6")
@given(sheet=sheets)
def test_data_survives_the_file(tmp_path, sheet):
    # Not through the export fixture: users attach data between converting and saving.
    data = vtk_mobject_adapter.mobject_to_vtk_polydata(sheet.build())
    spots = np.array([data.GetPoint(i) for i in range(data.GetNumberOfPoints())])
    pressure = spots @ [1.0, 10.0, 100.0]
    velocity = np.stack([pressure, -spots[:, 1], spots[:, 0]], axis=1)
    vtk_mobject_adapter.add_scalar_field(data, "pressure", pressure)
    vtk_mobject_adapter.add_vector_field(data, "velocity", velocity)

    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(tmp_path / "data.vtp"))
    writer.SetInputData(data)
    writer.Write()

    mesh = oracles.read_mesh(tmp_path / "data.vtp")
    expected = mesh.points @ [1.0, 10.0, 100.0]
    np.testing.assert_allclose(mesh.point_data["pressure"], expected, atol=1e-2)
    np.testing.assert_allclose(mesh.point_data["velocity"][:, 0], expected, atol=1e-2)
    np.testing.assert_allclose(
        mesh.point_data["velocity"][:, 1:],
        np.stack([-mesh.points[:, 1], mesh.points[:, 0]], 1),
        atol=1e-4,
    )


# SURF-7: grouping changes nothing


@pytest.mark.promise("SURF-7")
@given(sheet=sheets)
@example(sheet=SIMPLE)
def test_grouping_does_not_change_the_export(export, sheet):
    alone = oracles.read_mesh(export(sheet.build(), "alone"))
    grouped = oracles.read_mesh(export(VGroup(sheet.build()), "grouped"))
    assert len(alone.triangles), "no faces were exported"

    def covered(mesh):
        return {tuple(sorted(map(tuple, t.round(3) + 0.0))) for t in mesh.corners}

    np.testing.assert_allclose(
        oracles.bounds(alone), oracles.bounds(grouped), atol=1e-4
    )
    assert len(covered(alone)) == len(alone.triangles), "some faces are doubled"
    assert len(covered(alone)) == len(covered(grouped))
    assert oracles.area(alone) == pytest.approx(oracles.area(grouped), rel=1e-3)


# SURF-8: looks like Manim


def manim_picture(mobject) -> np.ndarray:
    """Draw a mobject head-on with Manim's original renderer, without shading."""
    camera = ThreeDCamera(
        phi=0, theta=-PI / 2, focal_distance=1e6, should_apply_shading=False
    )
    camera.capture_mobjects([mobject])
    return camera.pixel_array[:, :, :3].copy()


PICTURES = {
    "wavy flag": lambda: Surface(
        lambda u, v: np.array([u, v + 0.4 * np.sin(2 * u), 0]),
        u_range=[-3, 3],
        v_range=[-1, 1],
        resolution=(16, 8),
        stroke_width=0,
    ),
    "tilted saddle": lambda: Surface(
        lambda u, v: np.array([u, v, 0.4 * (u * u - v * v)]),
        u_range=[-1.5, 1.5],
        v_range=[-1.5, 1.5],
        resolution=(16, 16),
        stroke_width=0,
    ).rotate(0.9, axis=np.array([1.0, 0.4, 0.0])),
    "tilted torus": lambda: Torus(
        major_radius=2, minor_radius=0.7, resolution=(32, 16), stroke_width=0
    ).rotate(0.8, axis=np.array([1.0, 0.0, 0.0])),
}


def both_pictures(export, name):
    with tempconfig(
        {
            "pixel_width": 640,
            "pixel_height": 360,
            "frame_height": 8.0,
            "frame_width": 128 / 9,
        }
    ):
        drawn = manim_picture(PICTURES[name]())
        exported = oracles.picture(export(PICTURES[name]()), 640, 360, 8.0)
    return drawn, exported


@pytest.mark.promise("SURF-8")
@pytest.mark.parametrize("name", PICTURES)
def test_picture_matches_manim(export, name):
    drawn, exported = both_pictures(export, name)
    assert oracles.overlap(drawn, exported) > 0.97
    both = (drawn.max(axis=2) > 40) & (exported.max(axis=2) > 40)
    difference = np.abs(drawn[both].astype(float) - exported[both]).mean()
    assert difference < 8, f"colours differ by {difference:.0f} of 255 on average"
