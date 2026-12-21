"""Checks for the FILE and VIEW promises. See promises.toml for what each one means."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from vtkmodules.util.numpy_support import vtk_to_numpy

from manimvtk import (
    RED,
    RIGHT,
    UP,
    Circle,
    Dot,
    FadeOut,
    Group,
    ManimColor,
    MovingCameraScene,
    PMobject,
    PointCloudDot,
    Scene,
    Sphere,
    Square,
    Text,
    ThreeDScene,
    Triangle,
    ValueTracker,
    VGroup,
    tempconfig,
)

from . import oracles
from .pictures import HEIGHT, SCENES, WIDTH, compare, last_frame
from .strategies import colors, number


def scene_with(*make, name="Example", base=Scene):
    """A scene class that adds what the given functions return."""

    def construct(self):
        for one in make:
            self.add(one())

    return type(name, (base,), {"construct": construct})


class Faded(Scene):
    def construct(self):
        circle = Circle()
        self.add(circle)
        self.play(FadeOut(circle), run_time=0.1)


class OnlyForeground(Scene):
    def construct(self):
        self.add_foreground_mobjects(Circle())


CONTENTS = {
    "none": (scene_with(), 0),
    "faded out": (Faded, 0),
    "one": (scene_with(Circle), 1),
    "three": (scene_with(Circle, Square, Triangle), 3),
    "group": (scene_with(lambda: VGroup(Circle(), Square())), 1),
    "foreground": (OnlyForeground, 1),
}


# FILE-1: one entry file


@pytest.mark.promise("FILE-1")
@pytest.mark.parametrize("renderer", ["cairo", "vtk"])
@pytest.mark.parametrize("name", CONTENTS)
def test_one_entry_file(export_scene, name, renderer):
    scene_class, count = CONTENTS[name]
    _, entry = export_scene(scene_class, renderer)
    assert [path.name for path in entry.parent.rglob("*.vtm")] == [entry.name]
    scene = oracles.open_scene(entry)
    assert len(scene.files) == count
    on_disk = {
        p.relative_to(entry.parent).as_posix() for p in entry.parent.rglob("*.vtp")
    }
    assert on_disk == set(scene.files), "files on disk and in the entry file differ"


# FILE-2: every object once, in order


things = st.lists(
    st.tuples(
        st.sampled_from([0, 0, 1, 2]),  # z index
        st.booleans(),  # in the foreground
        st.sampled_from(["shown", "shown", "transparent", "empty"]),
    ),
    max_size=6,
)


@pytest.mark.promise("FILE-2")
@given(things=things)
@example(things=[(0, True, "shown"), (0, False, "shown")])
@example(things=[(2, False, "shown"), (0, False, "shown"), (1, False, "shown")])
def test_every_visible_object_once_in_order(export_scene, things):
    class Example(Scene):
        def construct(self):
            for i, (z_index, foreground, kind) in enumerate(things):
                mobject = {
                    "shown": lambda: Square(0.5, fill_opacity=1),
                    "transparent": lambda: Square(
                        0.5, fill_opacity=0, stroke_opacity=0
                    ),
                    "empty": VGroup,
                }[kind]()
                # The position tells objects apart.
                mobject.shift(i * RIGHT).set_z_index(z_index)
                add = self.add_foreground_mobjects if foreground else self.add
                add(mobject)
            self.add(ValueTracker(3))

    _, entry = export_scene(Example)
    scene = oracles.open_scene(entry)
    found = []
    for file in scene.files:
        low, high = oracles.bounds(oracles.read_mesh(entry.parent / file))
        found.append(round((low[0] + high[0]) / 2))
    shown = [i for i, thing in enumerate(things) if thing[2] == "shown"]
    # Manim draws the foreground after the rest, and higher z indices after lower ones.
    assert found == sorted(shown, key=lambda i: (things[i][0], things[i][1], i))
    if scene.view is not None:
        assert [item["file"] for item in scene.objects()] == scene.files


KINDS = {
    "plain group": (lambda: Group(Circle(color=RED), Group(Square())), 2),
    "point cloud": (lambda: PointCloudDot(radius=0.5, color=RED), 1),
    "points in a group": (lambda: Group(PointCloudDot(radius=0.5), Square()), 2),
}


@pytest.mark.promise("FILE-2")
@pytest.mark.parametrize("name", KINDS)
def test_every_kind_of_object_is_listed(export_scene, name):
    make, parts = KINDS[name]
    _, entry = export_scene(scene_with(lambda: ValueTracker(1), make))
    scene = oracles.open_scene(entry)
    assert len(scene.files) == 1
    data = oracles.read_polydata(entry.parent / scene.files[0])
    drawn = data.GetNumberOfLines() + (data.GetNumberOfVerts() > 0)
    assert drawn == parts, "part of it cannot be seen"
    assert data.GetPointData().GetArray("Colors") is not None
    assert data.GetBounds()[:4] == pytest.approx(
        np.ravel(
            [
                [make().get_left()[0], make().get_right()[0]],
                [make().get_bottom()[1], make().get_top()[1]],
            ]
        ),
        abs=0.01,
    )


# FILE-3: no leftovers


@pytest.mark.promise("FILE-3")
@pytest.mark.parametrize("later", [0, 1, 2])
def test_exporting_again_leaves_nothing_behind(export_scene, later):
    shapes = [Circle, Square, Triangle, Dot]
    _, entry = export_scene(scene_with(*shapes))
    (entry.parent / "my notes.txt").write_text("keep")
    (entry.parent / "my mesh.vtp").write_text("keep")
    export_scene(scene_with(*shapes[:later]))
    scene = oracles.open_scene(entry)
    assert len(scene.files) == later
    page = "Example_viewer.html"  # The web page that comes with every export.
    kept = {"my notes.txt", "my mesh.vtp", entry.name, "scene.json", page, *scene.files}
    files = (path for path in entry.parent.rglob("*") if path.is_file())
    assert {path.relative_to(entry.parent).as_posix() for path in files} <= kept
    assert (entry.parent / "my mesh.vtp").read_text() == "keep"


# VIEW-1: opens from the right angle


SPOTS = np.random.default_rng(2).uniform(-2, 2, (20, 3))


@pytest.mark.promise("VIEW-1")
@given(
    phi=number(0, 3.1),
    theta=number(-6, 6),
    gamma=number(-3, 3),
    zoom=number(0.3, 3),
    distance=number(8, 40),
    center=st.tuples(*[number(-2, 2)] * 3),
)
@example(phi=0, theta=-1.5708, gamma=0, zoom=1, distance=20, center=(0, 0, 0))
@example(phi=1.2, theta=0.5, gamma=0, zoom=1, distance=20, center=(0, 0, 0))
def test_3d_camera(export_scene, phi, theta, gamma, zoom, distance, center):
    class Example(ThreeDScene):
        def construct(self):
            self.set_camera_orientation(
                phi=phi,
                theta=theta,
                gamma=gamma,
                zoom=zoom,
                focal_distance=distance,
                frame_center=center,
            )
            self.add(Dot())

    scene, entry = export_scene(Example)
    view = oracles.open_scene(entry).view
    assert view is not None, "there is no scene.json"
    camera = scene.renderer.camera
    camera.reset_rotation_matrix()
    # Manim projects and then moves the picture by the center of the frame once more.
    drawn = camera.project_points(SPOTS.copy())[:, :2] - camera.frame_center[:2]
    half = np.array([camera.frame_width, camera.frame_height]) / 2
    np.testing.assert_allclose(oracles.project(view, SPOTS), drawn / half, atol=1e-4)


@pytest.mark.promise("VIEW-1")
@given(factor=number(0.2, 3), center=st.tuples(number(-5, 5), number(-5, 5)))
def test_2d_camera(export_scene, factor, center):
    class Example(MovingCameraScene):
        def construct(self):
            self.camera.frame.scale(factor).move_to([*center, 0])
            self.add(Dot())

    scene, entry = export_scene(Example)
    view = oracles.open_scene(entry).view
    assert view is not None, "there is no scene.json"
    frame = scene.camera.frame
    flat = SPOTS * [1, 1, 0]
    drawn = (flat - frame.get_center())[:, :2] / [frame.width / 2, frame.height / 2]
    np.testing.assert_allclose(oracles.project(view, flat), drawn, atol=1e-4)


@pytest.mark.promise("VIEW-1")
@pytest.mark.parametrize("name", SCENES)
@pytest.mark.parametrize("renderer", ["cairo", "vtk"])
def test_opens_like_the_last_frame(export_scene, name, renderer):
    scene, entry = export_scene(SCENES[name], renderer)
    drawn = last_frame(scene)
    opened = oracles.scene_picture(oracles.open_scene(entry), WIDTH, HEIGHT)
    compare(drawn, opened, f"{name} {renderer}", 0.97, 10)


# VIEW-2 and VIEW-3: pinned titles and labels that face the viewer


class Pinned(ThreeDScene):
    grouped = False

    def construct(self):
        title, ball = Text("Title").to_edge(UP), Sphere(resolution=4)
        self.set_camera_orientation(phi=1, theta=0.5)
        self.add(VGroup(ball, title) if self.grouped else ball)
        self.camera.add_fixed_in_frame_mobjects(title)
        if not self.grouped:
            self.add(title)


class PinnedInGroup(Pinned):
    grouped = True


def places(entry, space):
    """The boxes around everything that is marked in one way."""
    marked = [i for i in oracles.open_scene(entry).objects() if i["space"] == space]
    corners = [
        oracles.bounds(oracles.read_mesh(entry.parent / i["file"])) for i in marked
    ]
    assert corners, f"nothing is marked as {space}"
    return (
        marked,
        np.array([c[0] for c in corners]).min(0),
        np.max([c[1] for c in corners], 0),
    )


@pytest.mark.promise("VIEW-2")
@pytest.mark.parametrize("scene_class", [Pinned, PinnedInGroup])
def test_pinned_objects_are_marked(export_scene, scene_class):
    _, entry = export_scene(scene_class)
    _, low, high = places(entry, "screen")
    title = Text("Title").to_edge(UP)
    np.testing.assert_allclose(low[:2], title.get_corner([-1, -1, 0])[:2], atol=0.01)
    np.testing.assert_allclose(high[:2], title.get_corner([1, 1, 0])[:2], atol=0.01)
    _, low, high = places(entry, "world")
    assert (low, high) == (
        pytest.approx([-1] * 3, abs=0.3),
        pytest.approx([1] * 3, abs=0.3),
    )


@pytest.mark.promise("VIEW-3")
@given(spot=st.tuples(*[number(-3, 3)] * 3), own_center=st.booleans())
def test_facing_labels_are_marked(export_scene, spot, own_center):
    class Example(ThreeDScene):
        def construct(self):
            label = Text("R = 2").move_to(spot)
            options = (
                {} if own_center else {"center_func": lambda: np.array([1.0, 2, 3])}
            )
            self.add(Sphere(resolution=2))
            self.add_fixed_orientation_mobjects(label, **options)

    _, entry = export_scene(Example)
    marked, low, high = places(entry, "billboard")
    np.testing.assert_allclose((low + high) / 2, spot, atol=0.01)
    for item in marked:
        wanted = spot if own_center else [1, 2, 3]
        np.testing.assert_allclose(item["center"], wanted, atol=0.01)
    places(entry, "world")


# VIEW-4: background colour


@pytest.mark.promise("VIEW-4")
@given(color=colors)
@example(color=ManimColor("#123456"))
@pytest.mark.parametrize("where", ["config", "camera"])
def test_background_color(export_scene, color, where):
    class Example(Scene):
        def construct(self):
            if where == "camera":
                self.camera.background_color = color
            self.add(Dot())

    with tempconfig({"background_color": color} if where == "config" else {}):
        _, entry = export_scene(Example)
    view = oracles.open_scene(entry).view
    assert view is not None, "there is no scene.json"
    np.testing.assert_allclose(view["background"], color.to_rgb(), atol=1e-3)


# FILE-4: says how large points are


@pytest.mark.promise("FILE-4")
@pytest.mark.parametrize("width", [1, 4, 9.7, 20])
def test_points_of_a_cloud_say_how_large_they_are(export_scene, width):
    def lone_point():
        cloud = PMobject(stroke_width=width)
        cloud.add_points([[3, 0.5, 0]], color="#FF0000")
        return Group(cloud, Square(color="#0000FF"))

    scene, entry = export_scene(scene_with(lone_point))
    # Manim paints a point as a square. Its side in the picture is the judge.
    picture = last_frame(scene)
    red = (picture[:, :, 0] > 128) & (picture[:, :, 2] < 128)
    side = np.sqrt(red.sum()) * 8 / HEIGHT

    data = oracles.read_polydata(entry.parent / oracles.open_scene(entry).files[0])
    sizes = data.GetPointData().GetArray("PointSize")
    assert sizes is not None, "the size of the points is missing"
    assert data.GetNumberOfVerts() == 1
    point = data.GetVerts().GetData().GetValue(1)
    assert sizes.GetValue(point) == pytest.approx(side, rel=1e-3)
    others = [sizes.GetValue(i) for i in range(sizes.GetNumberOfTuples()) if i != point]
    assert others, "the square is missing"
    assert max(others) == 0, "corners of lines are not points of a cloud"


# FILE-5: says the order of painting


def overlapping():
    """Shapes of one group that lie over each other, each piece in a color of its own."""
    red = Square(3, fill_color="#FF0000", fill_opacity=1, stroke_color="#FFFFFF")
    green = Circle(1.5, fill_color="#00FF00", fill_opacity=1, stroke_width=0)
    blue = Square(2, fill_color="#0000FF", fill_opacity=1, stroke_width=0)
    blue.set_stroke("#FFFF00", width=40, background=True)
    return Group(
        red.set_stroke(width=30),
        green.shift(1.5 * RIGHT),
        blue.shift(1.5 * RIGHT + 1.5 * UP),
    )


def pieces_at(data, spot):
    """The paint order and the color of every piece of a file that covers a spot."""
    points = vtk_to_numpy(data.GetPoints().GetData())[:, :2]
    colors = vtk_to_numpy(data.GetPointData().GetScalars())[:, :3]
    order = vtk_to_numpy(data.GetPointData().GetArray("PaintOrder"))
    widths = vtk_to_numpy(data.GetPointData().GetArray("LineWidth"))
    found = []
    for cells, is_line in ((data.GetPolys(), False), (data.GetLines(), True)):
        starts = vtk_to_numpy(cells.GetOffsetsArray())
        ids = vtk_to_numpy(cells.GetConnectivityArray())
        for cell in (ids[a:b] for a, b in zip(starts, starts[1:])):
            assert len(set(order[cell])) == 1, "a piece has more than one number"
            if is_line:
                a, b = points[cell][:-1], points[cell][1:]
                along = np.clip(
                    ((spot - a) * (b - a)).sum(axis=1)
                    / np.maximum(((b - a) ** 2).sum(axis=1), 1e-12),
                    0,
                    1,
                )
                away = np.linalg.norm(a + along[:, None] * (b - a) - spot, axis=1)
                covers = away.min() < widths[cell[0]] / 2
            else:
                a, b, c = points[cell]
                sides = [
                    (q[0] - p[0]) * (spot[1] - p[1]) - (q[1] - p[1]) * (spot[0] - p[0])
                    for p, q in ((a, b), (b, c), (c, a))
                ]
                covers = all(s > 0 for s in sides) or all(s < 0 for s in sides)
            if covers:
                found.append((int(order[cell[0]]), tuple(colors[cell[0]])))
    return found


@pytest.mark.promise("FILE-5")
def test_pieces_say_in_which_order_they_are_painted(export_scene):
    scene, entry = export_scene(scene_with(overlapping))
    picture = last_frame(scene)
    data = oracles.read_polydata(entry.parent / oracles.open_scene(entry).files[0])
    assert data.GetPointData().GetArray("PaintOrder") is not None, (
        "the order of painting is missing"
    )
    # The spots are off the middle lines, where faces of an export can meet.
    spots = {
        "the inside of the first square": (-1.03, 0.07),
        "the outline around its inside": (-1.5, 0.07),
        "the circle over the square": (1.03, 0.07),
        "the circle over the outline of the square": (1.5, -0.53),
        "the second square over the circle": (1.53, 1.23),
        "the outline behind the second square, over the circle": (1.53, 0.4),
        "the second square over its own outline": (1.53, 0.6),
    }
    for name, (x, y) in spots.items():
        # Manim's picture is the judge of which piece shows.
        row, column = (
            round(HEIGHT / 2 - y * HEIGHT / 8),
            round(WIDTH / 2 + x * HEIGHT / 8),
        )
        shows = picture[row, column]
        found = pieces_at(data, np.array([x, y]))
        assert found, f"nothing covers {name}"
        _, on_top = max(found)
        np.testing.assert_allclose(on_top, shows, atol=40, err_msg=name)


@pytest.mark.promise("FILE-5")
def test_a_surface_is_one_piece(export_scene):
    def ball_and_square():
        return Group(Sphere(radius=1, resolution=6), Square())

    _, entry = export_scene(scene_with(ball_and_square, base=ThreeDScene))
    data = oracles.read_polydata(entry.parent / oracles.open_scene(entry).files[0])
    order = vtk_to_numpy(data.GetPointData().GetArray("PaintOrder"))
    faces = vtk_to_numpy(data.GetPolys().GetConnectivityArray())
    # Manim sorts the faces of a surface by how far away they are, not by their order.
    assert len(set(order[faces])) == 1, "the faces of a surface are painted in an order"
    lines = vtk_to_numpy(data.GetLines().GetConnectivityArray())
    assert order[lines].min() > order[faces].max(), "the square comes after the ball"
