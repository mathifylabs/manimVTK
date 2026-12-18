"""Checks for the SHADE promises. See promises.toml for what each one means."""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.spatial import cKDTree

from manimvtk import (
    BLUE,
    DEGREES,
    GREEN,
    LEFT,
    RED,
    RIGHT,
    UP,
    Cube,
    Cylinder,
    Scene,
    Sphere,
    Square,
    Surface,
    Text,
    ThreeDScene,
    Torus,
)
from manimvtk.mobject.three_d.three_d_utils import (
    get_3d_vmob_start_corner_unit_normal,
)

from . import oracles
from .browsers import ENGINES
from .pictures import compare, last_frame
from .strategies import number


def facing(path):
    """The points of a file that belong to faces, and which way the surface faces there."""
    data = oracles.read_polydata(path)
    array = data.GetPointData().GetArray("Normals")
    assert array is not None, "the file does not say how its surfaces face"
    mesh = oracles.read_mesh(path)
    used = np.unique(mesh.triangles)
    return mesh.points[used], mesh.point_data["Normals"][used].astype(float)


def agreement(normals, expected):
    """How well directions agree, from -1 (opposite) to 1 (the same), for each point."""
    expected = expected / np.linalg.norm(expected, axis=1)[:, None]
    return (normals * expected).sum(axis=1)


# SHADE-1: knows how surfaces face


@pytest.mark.promise("SHADE-1")
@given(
    stretch=st.tuples(number(0.5, 2), number(0.5, 2), number(0.5, 2)),
    shift=st.tuples(*[number(-3, 3)] * 3),
    angle=number(-3, 3),
)
@example(stretch=(1, 1, 1), shift=(0, 0, 0), angle=0)
@example(stretch=(2, 1, 0.5), shift=(1, -2, 0.5), angle=1.1)
def test_a_ball_faces_outward_however_it_is_moved(export, stretch, shift, angle):
    ball = Sphere(radius=1, resolution=(24, 24))
    ball.apply_matrix(np.diag(stretch)).rotate(angle, axis=UP).shift(np.array(shift))
    points, normals = facing(export(ball))
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-3)
    # An ellipsoid x²/a² + y²/b² + z²/c² = 1 faces along (x/a², y/b², z/c²).
    cos, sin = np.cos(angle), np.sin(angle)
    turn = np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]])
    local = (points - shift) @ turn
    outward = (local / np.square(stretch)) @ turn.T
    assert agreement(normals, outward).min() > 0.97


@pytest.mark.promise("SHADE-1")
@given(height=number(-1.5, 1.5), wave_u=number(0.3, 1.5), wave_v=number(0.3, 1.5))
@example(height=1.0, wave_u=1.0, wave_v=1.0)
def test_a_wavy_sheet_faces_the_way_its_formula_says(export, height, wave_u, wave_v):
    sheet = Surface(
        lambda u, v: np.array([u, v, height * np.sin(wave_u * u) * np.cos(wave_v * v)]),
        u_range=[-2, 2],
        v_range=[-2, 2],
        resolution=(32, 32),
    )
    points, normals = facing(export(sheet))
    u, v = points[:, 0], points[:, 1]
    slope_u = height * wave_u * np.cos(wave_u * u) * np.cos(wave_v * v)
    slope_v = -height * wave_v * np.sin(wave_u * u) * np.sin(wave_v * v)
    upward = np.stack([-slope_u, -slope_v, np.ones_like(u)], axis=1)
    found = agreement(normals, upward)
    # Manim decides which of the two sides is lit. All of the sheet has to agree with it.
    side = np.sign(get_3d_vmob_start_corner_unit_normal(sheet[0]) @ upward[0])
    assert (side * found).min() > 0.97


# SHADE-2: knows the light


@pytest.mark.promise("SHADE-2")
@given(position=st.tuples(*[number(-20, 20)] * 3), moved=st.booleans())
@example(position=(0, 0, 0), moved=False)
def test_the_light_is_exported(export_scene, position, moved):
    class Example(ThreeDScene):
        def construct(self):
            if moved:
                self.camera.light_source.move_to(position)
            self.add(Sphere(resolution=4))

    scene, entry = export_scene(Example)
    view = oracles.open_scene(entry).view
    assert view is not None, "there is no scene.json"
    wanted = position if moved else scene.camera.light_source_start_point
    assert view["light"] is not None, "the light is missing"
    np.testing.assert_allclose(view["light"]["position"], wanted, atol=1e-6)


class Unshaded(ThreeDScene):
    def construct(self):
        self.camera.should_apply_shading = False
        self.add(Sphere(resolution=4))


class Flat(Scene):
    def construct(self):
        self.add(Square())


@pytest.mark.promise("SHADE-2")
@pytest.mark.parametrize("scene_class", [Unshaded, Flat])
def test_scenes_without_shading_say_so(export_scene, scene_class):
    _, entry = export_scene(scene_class)
    view = oracles.open_scene(entry).view
    assert view is not None, "there is no scene.json"
    assert "light" in view, "the file does not say whether the scene is shaded"
    assert view["light"] is None


@pytest.mark.promise("SHADE-2")
def test_every_frame_of_an_animation_knows_the_light(export_animation):
    class Example(ThreeDScene):
        def construct(self):
            ball = Sphere(resolution=4)
            self.add(ball)
            self.play(ball.animate.shift(RIGHT), run_time=0.3)

    _, entry = export_animation(Example)
    animation = oracles.open_animation(entry)
    for index in range(len(animation.times)):
        assert animation.frame(index).view["light"]["position"] == [-7, -9, 10]


# SHADE-3 and SHADE-4: shaded like the video, also when the scene is turned


def camera_at(phi, theta):
    def construct(self):
        self.set_camera_orientation(phi=phi * DEGREES, theta=theta * DEGREES)
        self.build()

    return construct


class Ball(ThreeDScene):
    """One plain color: without shading it would be a flat disc."""

    construct = camera_at(60, -50)

    def build(self):
        plain = {"checkerboard_colors": False, "fill_color": BLUE, "stroke_width": 0}
        self.add(Sphere(radius=2, resolution=(32, 32), **plain))


class Box(ThreeDScene):
    construct = camera_at(65, -35)

    def build(self):
        self.add(Cube(side_length=3, fill_color=RED, fill_opacity=1, stroke_width=0))


class Ring(ThreeDScene):
    construct = camera_at(70, 30)

    def build(self):
        self.add(
            Torus(2, 0.7, resolution=(32, 16), stroke_width=0),
            Cylinder(0.4, 3, fill_color=GREEN, stroke_width=0, resolution=(24, 24)),
        )


SHADED = {scene.__name__: scene for scene in (Ball, Box, Ring)}


def seen_from(scene_class, phi, theta):
    """The same scene, looked at from somewhere else."""
    name = f"{scene_class.__name__}From{phi}And{theta % 360}"
    return type(name, (scene_class,), {"construct": camera_at(phi, theta)})


@pytest.mark.promise("SHADE-3")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", SHADED)
def test_page_is_shaded_like_the_video(browsers, export_page, name, engine):
    scene, _, page = export_page(SHADED[name])
    with browsers.open(engine, page.as_uri()) as opened:
        # Manim shades patch by patch and the page shades smoothly, so the colors may
        # differ a little more than elsewhere. Without shading they differ by 20 or more.
        compare(
            last_frame(scene), opened.picture(), f"shaded {name} {engine}", 0.97, 12
        )


@pytest.mark.promise("SHADE-3")
@pytest.mark.parametrize("name", SHADED)
def test_exported_shading_matches_the_video(export_scene, name):
    """The same, without a browser: from the files alone."""
    scene, entry = export_scene(SHADED[name])
    opened = oracles.scene_picture(oracles.open_scene(entry), 640, 360)
    compare(last_frame(scene), opened, f"shaded files {name}", 0.97, 12)


@pytest.mark.promise("SHADE-4")
@pytest.mark.parametrize("name", SHADED)
@pytest.mark.parametrize("view", [(110, 140), (30, 200)])
def test_shading_stays_right_when_the_scene_is_turned(
    browsers, export_page, export_scene, name, view
):
    # What Manim shows from the other side.
    elsewhere, entry = export_scene(seen_from(SHADED[name], *view))
    camera = json.loads((entry.parent / "scene.json").read_text())["camera"]
    _, _, page = export_page(SHADED[name])
    with browsers.open("chromium", page.as_uri()) as opened:
        opened.call(f"setCamera({json.dumps(camera)})")
        compare(
            last_frame(elsewhere), opened.picture(), f"turned {name} {view}", 0.97, 12
        )


# SHADE-5: only 3D objects are shaded


class Mixed(ThreeDScene):
    construct = camera_at(0, -90)

    def build(self):
        self.add(Sphere(radius=1, resolution=(16, 16)).shift(3 * LEFT))
        self.add(Square(2, color=RED, fill_opacity=1).shift(3 * RIGHT))
        self.add(Text("Flat", font_size=120))
        self.add_fixed_in_frame_mobjects(Text("Title", font_size=80).to_edge(UP))


@pytest.mark.promise("SHADE-5")
@pytest.mark.parametrize(
    "make",
    [lambda: Text("Flat"), lambda: Square(fill_opacity=1), lambda: Square()],
    ids=["text", "filled square", "outline"],
)
def test_flat_shapes_have_no_direction(export, make):
    data = oracles.read_polydata(export(make()))
    normals = data.GetPointData().GetArray("Normals")
    assert normals is not None, "the file does not say how its surfaces face"
    assert np.abs(oracles.vtk_to_numpy(normals)).max() == 0


@pytest.mark.promise("SHADE-5")
def test_flat_things_are_not_shaded(export_scene, browsers, export_page):
    scene, entry = export_scene(Mixed)
    opened = oracles.open_scene(entry)
    shaded = []
    for item in opened.objects():
        data = oracles.read_polydata(entry.parent / item["file"])
        normals = oracles.vtk_to_numpy(data.GetPointData().GetArray("Normals"))
        shaded.append(bool(np.abs(normals).max() > 0))
    assert shaded == [True, False, False, False], "sphere, square, text, title"

    scene, _, page = export_page(Mixed)
    with browsers.open("chromium", page.as_uri()) as page_opened:
        picture = page_opened.picture()
    compare(last_frame(scene), picture, "flat things", 0.97, 8)
    # The square is the plain red that it was given.
    np.testing.assert_allclose(picture[180, 455], RED.to_int_rgb(), atol=4)


# SHADE-6: smooth curves, sharp edges


@pytest.mark.promise("SHADE-6")
@pytest.mark.parametrize(
    "make",
    [lambda: Sphere(resolution=(16, 16)), lambda: Torus(resolution=(16, 16))],
    ids=["sphere", "torus"],
)
def test_curved_surfaces_have_no_seams(export, make):
    points, normals = facing(export(make()))
    pairs = cKDTree(points).query_pairs(1e-5, output_type="ndarray")
    assert len(pairs), "the patches do not touch"
    together = (normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(axis=1)
    assert together.min() > 0.999, "neighbouring patches are lit differently"


@pytest.mark.promise("SHADE-6")
def test_a_cube_keeps_its_edges(export):
    points, normals = facing(export(Cube(side_length=2, fill_opacity=1)))
    sides = {tuple(np.round(normal).astype(int)) for normal in normals}
    assert len(sides) == 6, "the six sides do not face six ways"
    for point, normal in zip(points, normals):
        axis = np.flatnonzero(np.round(normal))
        assert len(axis) == 1, "a side does not face straight along an axis"
        assert abs(point[axis[0]]) == pytest.approx(1, abs=1e-4)


@pytest.mark.promise("SHADE-6")
def test_a_cylinder_keeps_its_rim(export):
    points, normals = facing(export(Cylinder(radius=1, height=2, resolution=(24, 24))))
    rim = np.abs(points[:, 2]) > 0.999
    caps = rim & (np.abs(normals[:, 2]) > 0.99)
    side = np.abs(normals[:, 2]) < 0.01
    assert caps.sum() > 20, "the end caps do not face along the axis"
    assert (caps | side).all(), "the rim is rounded off"
    radial = agreement(normals[side][:, :2], points[side][:, :2])
    assert np.abs(radial).min() > 0.99
