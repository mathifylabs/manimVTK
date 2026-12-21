"""Checks for the VIEWER promises. See promises.toml for what each one means.

Real browsers open the exported page. Their pictures are compared with Manim's.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from manimvtk import (
    DEGREES,
    DOWN,
    LEFT,
    ORIGIN,
    OUT,
    RIGHT,
    UP,
    YELLOW,
    Circle,
    Line,
    MovingCameraScene,
    ParametricFunction,
    PMobject,
    Rectangle,
    Scene,
    Sphere,
    Square,
    Star,
    Text,
    ThreeDScene,
    VGroup,
    config,
)
from manimvtk.vtk import VTKExporter

from . import oracles, sabotage
from .browsers import ENGINES, served
from .pictures import ANIMATIONS, HEIGHT, SCENES, WIDTH, compare, last_frame

ROOT = Path(__file__).parents[2]
every_engine = pytest.mark.parametrize("engine", ENGINES)


class BigLabel(ThreeDScene):
    """A label that faces the viewer and fills much of the picture."""

    def construct(self):
        self.camera.should_apply_shading = False
        self.set_camera_orientation(phi=70 * DEGREES, theta=20 * DEGREES)
        self.add(Sphere(radius=0.3, resolution=4))
        label = Text("Label", color=YELLOW, font_size=160).move_to([0, 1, 1])
        self.add_fixed_orientation_mobjects(label)


RED, GREEN, BLUE, WHITE = "#FF0000", "#00FF00", "#0000FF", "#FFFFFF"


class ThickOutlines(Scene):
    """Outlines from very thick to very thin, with corners, over and under insides."""

    def construct(self):
        self.add(Line(6 * LEFT + 3.3 * UP, 6 * RIGHT + 3.3 * UP, stroke_width=30))
        self.add(Line(6 * LEFT + 2.6 * UP, 6 * RIGHT + 2.6 * UP, stroke_width=2))
        self.add(Circle(1.2, color=RED, stroke_width=24).move_to(5 * LEFT + 0.6 * UP))
        self.add(Star(5, outer_radius=1.4, color=YELLOW, stroke_width=14).shift(UP))
        corner = Line(ORIGIN, 2 * RIGHT, color=GREEN, stroke_width=20)
        corner.add_line_to(2 * RIGHT + 0.5 * UP).add_line_to(0.3 * UP)
        self.add(corner.move_to(4.5 * RIGHT + 0.8 * UP))
        # An inside that comes later covers an outline, an own inside does not.
        self.add(
            Line(6 * LEFT + 2 * DOWN, 1 * LEFT + 2 * DOWN, color=RED).set_stroke(
                width=40
            )
        )
        self.add(
            Square(1.8, color=GREEN, fill_opacity=1, stroke_width=0).move_to(
                3.5 * LEFT + 2 * DOWN
            )
        )
        self.add(
            Square(1.8, fill_color=BLUE, fill_opacity=1, stroke_color=YELLOW)
            .set_stroke(width=20)
            .move_to(3.5 * RIGHT + 2 * DOWN)
        )


class OutlinesInSpace(ThreeDScene):
    """Outlines seen from the side: on the floor, upright, curved, pinned and facing."""

    def construct(self):
        self.camera.should_apply_shading = False
        self.set_camera_orientation(phi=70 * DEGREES, theta=-50 * DEGREES, zoom=0.8)
        self.add(
            Circle(2.5, fill_color=BLUE, fill_opacity=1, stroke_color=RED).set_stroke(
                width=16
            )
        )
        self.add(
            Line(4 * LEFT, 4 * RIGHT, color=GREEN, stroke_width=10).shift(3 * DOWN)
        )
        self.add(Line(ORIGIN, 3 * OUT, color=YELLOW, stroke_width=16))
        self.add(
            ParametricFunction(
                lambda t: [3.5 * np.cos(t), 3.5 * np.sin(t), t / 3],
                t_range=[0, 6],
                color=WHITE,
                stroke_width=10,
            )
        )
        pinned = Rectangle(width=3, height=1.2, color=GREEN, stroke_width=14)
        self.add_fixed_in_frame_mobjects(pinned.to_corner(UP + LEFT))
        facing = Circle(0.6, color=YELLOW, stroke_width=14).move_to([0, 4, 2])
        self.add_fixed_orientation_mobjects(facing)


class OutlinesFilmed(ThreeDScene):
    """A camera that moves around outlines."""

    def construct(self):
        self.camera.should_apply_shading = False
        self.set_camera_orientation(phi=20 * DEGREES, theta=-90 * DEGREES)
        self.add(Circle(2.5, color=RED, stroke_width=20))
        self.add(Line(ORIGIN, 3 * OUT, color=YELLOW, stroke_width=20))
        self.add(Line(3 * LEFT, 3 * RIGHT, color=GREEN, stroke_width=20))
        self.move_camera(phi=75 * DEGREES, theta=-30 * DEGREES, zoom=1.2, run_time=0.6)


class Bands(Scene):
    """Thick outlines whose thickness can be measured in a picture."""

    def construct(self):
        self.add(Line(6 * LEFT, ORIGIN, color=RED, stroke_width=30))
        self.add(Square(2, color=GREEN, fill_opacity=1, stroke_width=0))
        self.add(
            Square(2, fill_color=BLUE, fill_opacity=1, stroke_color=YELLOW)
            .set_stroke(width=20)
            .move_to(4 * RIGHT)
        )
        # Seen from its end at first.
        self.add(
            Line(ORIGIN, 2 * OUT, color=WHITE, stroke_width=30).shift(5 * LEFT + 2 * UP)
        )


def assert_shows_a_scene(opened):
    state = opened.state()
    assert state["ready"], f"the page says: {state['text'] or opened.errors}"
    assert not opened.errors, opened.errors
    assert not state["loading"], "it still says that it is loading"
    assert not state["message"], state["text"]
    assert state["stage"], "the scene is hidden"


def assert_shows_a_message(opened, *words):
    state = opened.state()
    assert state["message"], "there is no message"
    assert not state["loading"], "it still says that it is loading"
    assert not state["stage"], "the empty scene is still shown"
    for word in words:
        assert word.lower() in state["text"].lower(), state["text"]


def yellow(picture):
    """Where a picture is yellow, and the box around it."""
    red, green, blue = (picture[:, :, i].astype(int) for i in range(3))
    found = (red > 150) & (green > 150) & (blue < 90)
    ys, xs = np.nonzero(found)
    assert len(xs) > 50, "the label is not visible"
    return found, (xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)


# VIEWER-1: opens by double-click


@pytest.mark.promise("VIEWER-1")
@every_engine
def test_opens_as_a_file_without_internet(browsers, export_page, engine):
    _, _, page = export_page(SCENES["TiltedTorus"])
    with browsers.open(engine, page.as_uri()) as opened:
        assert_shows_a_scene(opened)
        assert not opened.network, f"it asked the internet for {opened.network}"
        assert (opened.picture().max(axis=2) > 40).mean() > 0.02, "nothing is drawn"


@pytest.mark.promise("VIEWER-1")
def test_page_is_a_single_file(export_page):
    _, _, page = export_page(SCENES["TiltedTorus"])
    text = page.read_text(encoding="utf-8")
    before_scripts = text.split("<script")[0]
    assert not re.search(r"(src|href)\s*=", before_scripts), "it refers to other files"
    assert page.stat().st_size < 3_000_000


@pytest.mark.promise("VIEWER-1")
def test_every_export_has_a_page(export_page):
    _, _, page = export_page(SCENES["CloseUp"])
    assert page.exists()
    _, _, page = export_page(ANIMATIONS["Shapes"], animated=True)
    assert page.exists()
    assert config.vtk_viewer == "embedded"


# VIEWER-2: opens like the last frame


@pytest.mark.promise("VIEWER-2")
@every_engine
@pytest.mark.parametrize("name", [*SCENES, "BigLabel"])
def test_opens_like_the_last_frame(browsers, export_page, name, engine):
    scene, _, page = export_page({**SCENES, "BigLabel": BigLabel}[name])
    with browsers.open(engine, page.as_uri()) as opened:
        assert_shows_a_scene(opened)
        compare(last_frame(scene), opened.picture(), f"page {name} {engine}", 0.97, 10)


@pytest.mark.promise("VIEWER-2")
def test_background_color(browsers, export_page):
    class Colored(Scene):
        def construct(self):
            self.camera.background_color = "#204060"
            self.add(Text("x"))

    _, _, page = export_page(Colored)
    with browsers.open("chromium", page.as_uri()) as opened:
        corner = opened.picture()[5, 5]
    np.testing.assert_allclose(corner, [0x20, 0x40, 0x60], atol=3)


# VIEWER-3: turn, move and zoom


@pytest.mark.promise("VIEWER-3")
@every_engine
def test_turning_and_resetting(browsers, export_page, engine):
    _, _, page = export_page(SCENES["TiltedTorus"])
    with browsers.open(engine, page.as_uri()) as opened:
        before = opened.picture()
        _, label = yellow(before)
        opened.drag(140, 60)
        turned = opened.picture()

        assert not opened.state()["following"]
        assert opened.page.inner_text("#reset") == "Reset view"
        blue = lambda p: (p[:, :, 2] > 120) & (p[:, :, 0] < 120)  # noqa: E731
        both = (blue(before) & blue(turned)).sum() / (blue(before) | blue(turned)).sum()
        assert both < 0.9, "the scene did not turn"
        # The title is pinned to the top left corner.
        np.testing.assert_allclose(turned[:70, :160], before[:70, :160], atol=40)
        assert np.abs(turned[:70, :160].astype(int) - before[:70, :160]).mean() < 1
        # The label still faces the viewer: same shape, although it has moved.
        _, now = yellow(turned)
        assert now == pytest.approx(label, rel=0.15), "the label is distorted"

        opened.page.click("#reset")
        compare(before, opened.picture(), f"reset {engine}", 0.995, 2)
        assert opened.state()["following"]
        assert not opened.page.is_visible("#reset"), "there is nothing to reset now"


@pytest.mark.promise("VIEWER-3")
@every_engine
def test_zooming(browsers, export_page, engine):
    _, _, page = export_page(SCENES["TiltedTorus"])
    with browsers.open(engine, page.as_uri()) as opened:
        before = opened.picture()
        box = opened.page.locator("#view").bounding_box()
        opened.page.mouse.move(
            box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        )
        opened.page.mouse.wheel(0, -400)
        opened.page.wait_for_timeout(400)
        after = opened.picture()
        blue = lambda p: ((p[:, :, 2] > 120) & (p[:, :, 0] < 120)).sum()  # noqa: E731
        assert blue(after) != pytest.approx(blue(before), rel=0.1), "nothing got larger"
        assert np.abs(after[:70, :160].astype(int) - before[:70, :160]).mean() < 1


# VIEWER-4: plays animations


@pytest.mark.promise("VIEWER-4")
@every_engine
@pytest.mark.parametrize("name", ["Shapes", "Orbit"])
def test_frames_match_the_video(browsers, export_page, name, engine):
    _, video, page = export_page(ANIMATIONS[name], animated=True)
    filmed = oracles.video_frames(video)
    with browsers.open(engine, page.as_uri()) as opened:
        assert_shows_a_scene(opened)
        state = opened.state()
        assert state["controls"], "there are no controls"
        assert state["frameCount"] == len(filmed)
        for index in sorted(
            {0, len(filmed) // 3, 2 * len(filmed) // 3, len(filmed) - 1}
        ):
            opened.call(f"showFrame({index})")
            if (filmed[index].max(axis=2) > 40).sum() < 50:
                continue
            compare(
                filmed[index],
                opened.picture(),
                f"page {name} {index} {engine}",
                0.93,
                14,
            )


@pytest.mark.promise("VIEWER-4")
@every_engine
def test_plays_at_the_speed_of_the_video(browsers, export_page, engine):
    _, video, page = export_page(ANIMATIONS["Shapes"], animated=True)
    frames = len(oracles.video_frames(video))
    with browsers.open(engine, page.as_uri()) as opened:
        rate = opened.state()["frameRate"]
        opened.page.evaluate("window.started = performance.now()")
        opened.page.click("#play")
        assert opened.state()["playing"]
        opened.page.wait_for_timeout(1000)
        frame, elapsed = opened.page.evaluate(
            "[window.manimvtkViewer.frame(), (performance.now() - window.started) / 1000]"
        )
        assert frame == pytest.approx(elapsed * rate, abs=2.5), "wrong speed"

        opened.page.click("#play")  # Pause.
        paused = opened.state()
        assert not paused["playing"]
        opened.page.wait_for_timeout(300)
        assert opened.state()["frame"] == paused["frame"], "it went on after pausing"

        opened.page.click("#play")
        opened.page.wait_for_function(
            "!window.manimvtkViewer.isPlaying()", timeout=15000
        )
        total = opened.page.evaluate("(performance.now() - window.started) / 1000")
        assert opened.state()["frame"] == frames - 1, (
            "it did not stop on the last frame"
        )
        assert total == pytest.approx(frames / rate + 0.3, rel=0.3)


@pytest.mark.promise("VIEWER-4")
@every_engine
def test_scrubbing(browsers, export_page, engine):
    _, _, page = export_page(ANIMATIONS["Shapes"], animated=True)
    with browsers.open(engine, page.as_uri()) as opened:
        opened.page.focus("#slider")
        for _ in range(3):
            opened.page.keyboard.press("ArrowRight")
        assert opened.state()["frame"] == 3
        assert "0:00.3" in opened.page.inner_text("#time")
        opened.page.evaluate(
            """() => {
                const slider = document.getElementById('slider');
                slider.value = '12';
                slider.dispatchEvent(new Event('input', { bubbles: true }));
            }"""
        )
        assert opened.state()["frame"] == 12


@pytest.mark.promise("VIEWER-4")
@every_engine
def test_playing_follows_the_camera_again(browsers, export_page, engine):
    """Pause, turn the scene, play: the animation of the camera has to be visible."""
    _, video, page = export_page(ANIMATIONS["Orbit"], animated=True)
    filmed = oracles.video_frames(video)
    with browsers.open(engine, page.as_uri()) as opened:
        assert not opened.page.is_visible("#reset")
        opened.drag(150, 40)
        assert not opened.state()["following"]
        # The page has to say whose view this is, or playing seems to do nothing.
        assert opened.page.inner_text("#reset") == "Follow animation camera"
        opened.page.click("#play")
        assert opened.state()["following"], "playing did not give the camera back"
        assert not opened.page.is_visible("#reset")
        opened.page.wait_for_function(
            "!window.manimvtkViewer.isPlaying()", timeout=15000
        )
        compare(filmed[-1], opened.picture(), f"after playing {engine}", 0.93, 14)

        # Whoever turns the scene while it plays keeps control, and it keeps playing.
        opened.page.click("#play")
        opened.drag(-120, 30)
        state = opened.state()
        assert not state["following"]
        assert state["playing"], "turning the scene stopped the animation"
        assert opened.page.is_visible("#reset")
        opened.page.click("#reset")
        assert opened.state()["following"]


# VIEWER-8: outlines as thick as in the video

PIXELS = HEIGHT / 8  # One scene unit in a picture of a scene that was not zoomed.


def painted(picture, color):
    """Where a picture has one of the pure colors."""
    wanted = np.array([int(color[i : i + 2], 16) > 128 for i in (1, 3, 5)])
    return ((picture > 128) == wanted).all(axis=2)


def column(x):
    return int(round(WIDTH / 2 + x * PIXELS))


def from_the_side(camera, tilt):
    """The camera of a flat scene, turned around the horizontal line through its middle."""
    away = np.linalg.norm(np.subtract(camera["position"], camera["focalPoint"]))
    direction = np.array([0, -np.sin(tilt), np.cos(tilt)])
    return {
        **camera,
        "position": list(np.array(camera["focalPoint"]) + away * direction),
        "viewUp": [0, float(np.cos(tilt)), float(np.sin(tilt))],
    }


def zoom_in_by_hand(opened):
    box = opened.page.locator("#view").bounding_box()
    opened.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    for _ in range(3):
        opened.page.mouse.wheel(0, -400)
        opened.page.wait_for_timeout(200)


@pytest.mark.promise("VIEWER-8")
@every_engine
@pytest.mark.parametrize("name", ["ThickOutlines", "OutlinesInSpace"])
def test_outlines_are_as_thick_as_manim_draws_them(browsers, export_page, name, engine):
    scene, _, page = export_page(
        {"ThickOutlines": ThickOutlines, "OutlinesInSpace": OutlinesInSpace}[name]
    )
    with browsers.open(engine, page.as_uri()) as opened:
        assert_shows_a_scene(opened)
        compare(last_frame(scene), opened.picture(), f"page {name} {engine}", 0.93, 12)


@pytest.mark.promise("VIEWER-8")
@every_engine
def test_outlines_follow_the_camera_of_an_animation(browsers, export_page, engine):
    _, video, page = export_page(OutlinesFilmed, animated=True)
    filmed = oracles.video_frames(video)
    with browsers.open(engine, page.as_uri()) as opened:
        assert_shows_a_scene(opened)
        for index in (0, len(filmed) // 2, len(filmed) - 1):
            opened.call(f"showFrame({index})")
            compare(
                filmed[index],
                opened.picture(),
                f"page OutlinesFilmed {index} {engine}",
                0.9,
                14,
            )


@pytest.mark.promise("VIEWER-8")
@every_engine
def test_outlines_stay_thick_from_the_side(browsers, export_page, engine):
    _, _, page = export_page(Bands)
    camera = json.loads((page.parent / "scene.json").read_text())["camera"]
    with browsers.open(engine, page.as_uri()) as opened:

        def measure():
            picture = opened.picture()
            return {
                "the line": painted(picture, RED)[:, column(-3.5)].sum(),
                "the line under the square": painted(picture, RED)[
                    :, column(-0.5)
                ].sum(),
                "the outline around its inside": painted(picture, "#FFFF00")[
                    :, column(4)
                ].sum(),
                "the square": painted(picture, GREEN)[:, column(0)].sum(),
            }

        front = measure()
        assert front["the line"] == pytest.approx(0.3 * PIXELS, abs=1.5)
        assert front["the line under the square"] == 0
        assert front["the outline around its inside"] == pytest.approx(
            0.4 * PIXELS, abs=2.5
        )
        assert front["the square"] == pytest.approx(2 * PIXELS, abs=2)

        # Look from 60 degrees to the side, turning around the red line.
        tilt = np.radians(60)
        opened.call(f"setCamera({json.dumps(from_the_side(camera, tilt))})")
        turned = measure()
        assert turned["the square"] == pytest.approx(PIXELS, abs=2), (
            "the view did not turn"
        )
        assert turned["the line"] == pytest.approx(0.3 * PIXELS, abs=1.5)
        assert turned["the line under the square"] == 0
        assert turned["the outline around its inside"] == pytest.approx(
            0.4 * PIXELS, abs=2.5
        )
        # The line that points up from the scene is now seen from its side.
        row = int(round(HEIGHT / 2 - (2 * np.cos(tilt) + 1 * np.sin(tilt)) * PIXELS))
        upright = painted(opened.picture(), WHITE)[row].sum()
        assert upright == pytest.approx(0.3 * PIXELS, abs=1.5)

        # Zooming in by hand makes outlines thicker, like everything else.
        opened.call("resetView()")
        zoom_in_by_hand(opened)
        closer = measure()
        grown = closer["the square"] / front["the square"]
        assert grown > 1.15, "nothing got larger"
        assert closer["the line"] == pytest.approx(grown * front["the line"], abs=2)


class DarkEdge(Scene):
    """A shape with an outline that Manim paints behind its inside."""

    def construct(self):
        self.add(Rectangle(width=8, height=6, color=GREEN, fill_opacity=1))
        square = Square(2, color=WHITE, fill_opacity=1, stroke_width=0)
        self.add(square.set_stroke("#000000", width=40, background=True))


@pytest.mark.promise("VIEWER-8")
@every_engine
def test_an_outline_behind_its_shape_stays_behind_it(browsers, export_page, engine):
    scene, _, page = export_page(DarkEdge)
    with browsers.open(engine, page.as_uri()) as opened:
        picture = opened.picture()
    inside = painted(picture, WHITE)[:, column(0)].sum()
    assert inside == pytest.approx(2 * PIXELS, abs=2), "the outline covers the inside"
    # Half of the outline shows around the square.
    green = painted(picture, GREEN)[:, column(0)].sum()
    assert 6 * PIXELS - green - inside == pytest.approx(0.4 * PIXELS, abs=3)
    compare(last_frame(scene), picture, f"page DarkEdge {engine}", 0.97, 10)


@every_engine
def test_files_without_a_paint_order_keep_outlines_in_place(
    browsers, export_page, engine
):
    """Exports from before 0.23 have no PaintOrder. The page guesses it for outlines."""
    scene, _, page = export_page(DarkEdge)
    sabotage.without_paint_order(page)
    with browsers.open(engine, page.as_uri()) as opened:
        assert_shows_a_scene(opened)
        picture = opened.picture()
    compare(last_frame(scene), picture, f"old file DarkEdge {engine}", 0.97, 10)


# VIEWER-9: points as large as in the video


def cloud(places, color, width):
    points = PMobject(stroke_width=width)
    points.add_points(places, color=color)
    return points


class Cloud(Scene):
    """Point clouds with large and small points, and a square to see the view turn."""

    def construct(self):
        self.add(Square(2, color=GREEN, fill_opacity=1, stroke_width=0).shift(4 * LEFT))
        self.add(cloud([ORIGIN, 3 * RIGHT + UP, 2 * RIGHT + 2 * DOWN + OUT], RED, 12))
        spread = np.random.default_rng(1).uniform(-1, 1, (300, 3)) * [1.5, 1, 1]
        self.add(cloud(spread + 4 * RIGHT + 2 * UP, BLUE, 4))


class CloudInSpace(ThreeDScene):
    """Point clouds near and far, seen from the side by a camera that is zoomed out."""

    def construct(self):
        self.set_camera_orientation(phi=70 * DEGREES, theta=-50 * DEGREES, zoom=0.8)
        ring = [[3 * np.cos(t), 3 * np.sin(t), 0] for t in np.linspace(0, 6, 24)]
        self.add(cloud(ring, RED, 10))
        self.add(cloud([[0, 0, z] for z in np.linspace(0, 3, 12)], "#FFFF00", 6))


class CloudCloseUp(MovingCameraScene):
    """A point cloud seen through a frame that is half as large."""

    def construct(self):
        self.camera.frame.scale(0.5)
        self.add(cloud([ORIGIN, RIGHT + UP, 2 * LEFT + DOWN], RED, 12))
        self.add(
            Square(1, color=GREEN, fill_opacity=1, stroke_width=0).shift(2 * RIGHT)
        )


CLOUDS = {scene.__name__: scene for scene in (Cloud, CloudInSpace, CloudCloseUp)}


@pytest.mark.promise("VIEWER-9")
@every_engine
@pytest.mark.parametrize("name", CLOUDS)
def test_points_are_as_large_as_manim_draws_them(browsers, export_page, name, engine):
    scene, _, page = export_page(CLOUDS[name])
    with browsers.open(engine, page.as_uri()) as opened:
        assert_shows_a_scene(opened)
        compare(last_frame(scene), opened.picture(), f"page {name} {engine}", 0.7, 12)
        if name == "CloudCloseUp":
            # The point in the middle is as large as without the close-up.
            manim = painted(last_frame(scene), RED)[:, column(0)].sum()
            assert manim == 12
            assert painted(opened.picture(), RED)[:, column(0)].sum() == pytest.approx(
                manim, abs=1.5
            )


@pytest.mark.promise("VIEWER-9")
@every_engine
def test_points_stay_large_from_the_side(browsers, export_page, engine):
    scene, _, page = export_page(Cloud)
    camera = json.loads((page.parent / "scene.json").read_text())["camera"]
    # The point in the middle of the picture, as Manim paints it.
    manim = painted(last_frame(scene), RED)[:, column(0)].sum()
    assert manim == 12
    with browsers.open(engine, page.as_uri()) as opened:

        def measure():
            picture = opened.picture()
            return (
                painted(picture, RED)[:, column(0)].sum(),
                painted(picture, RED)[HEIGHT // 2, column(-1) : column(1)].sum(),
                np.sqrt(painted(picture, GREEN).sum()),
            )

        high, wide, square = measure()
        assert (high, wide) == pytest.approx((manim, manim), abs=1.5)
        assert square == pytest.approx(2 * PIXELS, abs=2)

        opened.call(f"setCamera({json.dumps(from_the_side(camera, np.radians(60)))})")
        high, wide, turned = measure()
        # The square is half as high from there.
        assert turned == pytest.approx(np.sqrt(2) * PIXELS, abs=2), (
            "the view did not turn"
        )
        assert (high, wide) == pytest.approx((manim, manim), abs=1.5)

        # Zooming in by hand makes points larger, like everything else.
        opened.call("resetView()")
        zoom_in_by_hand(opened)
        high, wide, closer = measure()
        assert closer / square > 1.15, "nothing got larger"
        assert high == pytest.approx(manim * closer / square, abs=2)


# VIEWER-10: painted in order from every side


class Layers(Scene):
    """Shapes in one plane that lie over each other, inside one group and after it."""

    def construct(self):
        box = Rectangle(width=6, height=3, fill_color=BLUE, fill_opacity=1)
        box.set_stroke(WHITE, width=12)
        label = Text("Lo", color=YELLOW, font_size=260)
        disc = Circle(1.3, fill_color=RED, fill_opacity=1, stroke_width=0)
        self.add(VGroup(box, label, disc.move_to(3 * RIGHT + 1.5 * DOWN)).shift(LEFT))
        later = Square(1.6, fill_color=GREEN, fill_opacity=1, stroke_width=0)
        self.add(later.set_stroke(WHITE, width=12).move_to(2.8 * RIGHT + 2 * DOWN))


def plain_spots(picture, margin=4, step=3):
    """Places of a head-on picture well inside an area of one color, in scene units."""
    spots, colors = [], []
    for row in range(margin, HEIGHT - margin, step):
        for col in range(margin, WIDTH - margin, step):
            around = picture[
                row - margin : row + margin + 1, col - margin : col + margin + 1
            ]
            if np.ptp(around.reshape(-1, 3), axis=0).max() < 12 and around.max() > 40:
                spots.append(
                    [(col - WIDTH / 2) / PIXELS, (HEIGHT / 2 - row) / PIXELS, 0]
                )
                colors.append(picture[row, col])
    return np.array(spots), np.array(colors, dtype=int)


def share_that_shows(picture, view, spots, colors):
    """How many of the spots of a flat scene have their color in a turned picture."""
    seen = oracles.project(view, spots)
    cols = np.rint(WIDTH / 2 * (1 + seen[:, 0])).astype(int)
    rows = np.rint(HEIGHT / 2 * (1 - seen[:, 1])).astype(int)
    inside = (cols >= 0) & (cols < WIDTH) & (rows >= 0) & (rows < HEIGHT)
    assert inside.mean() > 0.9, "most of the scene is outside the picture"
    shown = picture[rows[inside], cols[inside]].astype(int)
    return (np.abs(shown - colors[inside]).max(axis=1) < 60).mean()


def turned_cameras(camera):
    """Cameras that look at a flat scene from the side, from below and from behind."""
    away = np.linalg.norm(np.subtract(camera["position"], camera["focalPoint"]))
    focus = np.array(camera["focalPoint"])
    slanted = np.array([0.5, -0.6, 0.62]) / np.linalg.norm([0.5, -0.6, 0.62])
    return {
        "from above": from_the_side(camera, np.radians(55)),
        "from below": from_the_side(camera, np.radians(-55)),
        "from a corner": {
            **camera,
            "position": list(focus + away * slanted),
            "viewUp": [0, 0, 1],
        },
        "from behind": from_the_side(camera, np.radians(140)),
    }


@pytest.mark.promise("VIEWER-10")
@every_engine
def test_shapes_in_a_plane_cover_each_other_from_every_side(
    browsers, export_page, engine
):
    scene, _, page = export_page(Layers)
    view = json.loads((page.parent / "scene.json").read_text())
    # Manim's picture says which shape shows at every place of the plane.
    front = last_frame(scene)
    spots, colors = plain_spots(front)
    assert len({tuple(c) for c in colors}) >= 4, "the scene has too few colors"
    with browsers.open(engine, page.as_uri()) as opened:
        compare(front, opened.picture(), f"page Layers {engine}", 0.97, 10)
        for name, camera in turned_cameras(view["camera"]).items():
            opened.call(f"setCamera({json.dumps(camera)})")
            share = share_that_shows(
                opened.picture(), {**view, "camera": camera}, spots, colors
            )
            assert share > 0.985, (
                f"{name}, {100 * (1 - share):.1f}% of the scene shows the wrong shape"
            )


# VIEWER-11: solid stays solid


class Glass(Scene):
    """Solid and see-through shapes in one group, in both orders, and a solid one alone."""

    def construct(self):
        glass = Circle(1.6, fill_color=BLUE, fill_opacity=0.3, stroke_width=0)
        solid = Square(1.2, fill_color=WHITE, fill_opacity=1, stroke_width=0)
        self.add(VGroup(glass, solid).shift(4 * LEFT))
        under = Square(1.2, fill_color=WHITE, fill_opacity=1, stroke_width=0)
        tint = Circle(1.6, fill_color=RED, fill_opacity=0.5, stroke_width=0)
        self.add(VGroup(under, tint))
        self.add(
            Square(1.2, fill_color=WHITE, fill_opacity=1, stroke_width=0).shift(
                4 * RIGHT
            )
        )


@pytest.mark.promise("VIEWER-11")
@every_engine
def test_solid_shapes_keep_their_color_next_to_see_through_ones(
    browsers, export_page, engine
):
    scene, _, page = export_page(Glass)
    view = json.loads((page.parent / "scene.json").read_text())
    front = last_frame(scene)
    spots = {
        "the solid square on the glass": [-4, 0, 0],
        "the glass": [-4, 1.2, 0],
        "the solid square under the glass": [0, 0, 0],
        "the glass next to the square": [0, 1.2, 0],
        "the solid square alone": [4, 0, 0],
    }
    places = np.array(list(spots.values()), dtype=float)
    with browsers.open(engine, page.as_uri()) as opened:
        cameras = {"from the front": view["camera"]}
        cameras["from the side"] = from_the_side(view["camera"], np.radians(50))
        for side, camera in cameras.items():
            opened.call(f"setCamera({json.dumps(camera)})")
            picture = opened.picture()
            seen = oracles.project({**view, "camera": camera}, places)
            for (name, (x, y, _)), (sx, sy) in zip(spots.items(), seen):
                # Manim's picture from the front says what color each shape has.
                wanted = front[
                    round(HEIGHT / 2 - y * PIXELS), round(WIDTH / 2 + x * PIXELS)
                ]
                shown = picture[
                    round(HEIGHT / 2 * (1 - sy)), round(WIDTH / 2 * (1 + sx))
                ]
                np.testing.assert_allclose(
                    shown, wanted, atol=14, err_msg=f"{name} {side}"
                )


# VIEWER-12: can be closed

COUNT_LISTENERS = """
window.listeners = new Map();
for (const [name, step] of [['addEventListener', 1], ['removeEventListener', -1]]) {
  const real = EventTarget.prototype[name];
  EventTarget.prototype[name] = function (type, ...rest) {
    if (this instanceof Element && this.closest('#view')) {
      window.listeners.set(type, (window.listeners.get(type) || 0) + step);
    }
    return real.call(this, type, ...rest);
  };
}
"""


@pytest.mark.promise("VIEWER-12")
@every_engine
def test_closing_gives_everything_back(browsers, export_page, engine):
    _, _, page = export_page(ANIMATIONS["Shapes"], animated=True)
    with browsers.open(engine, page.as_uri(), before=COUNT_LISTENERS) as opened:
        assert_shows_a_scene(opened)
        listening = opened.page.evaluate(
            "[...window.listeners.values()].some(n => n > 0)"
        )
        assert listening, "the check does not see the listeners of the viewer"
        opened.page.evaluate(
            "window.context = document.querySelector('#view canvas').getContext('webgl2')"
        )
        opened.page.click("#play")
        opened.page.evaluate("window.manimvtkViewer.close()")
        opened.page.wait_for_timeout(200)

        left = opened.page.evaluate(
            "[...window.listeners].filter(([, n]) => n !== 0).map(([type]) => type)"
        )
        assert not left, f"it still listens to {left}"
        assert opened.page.locator("#view canvas").count() == 0, "its picture is left"
        assert opened.page.evaluate("window.context.isContextLost()"), (
            "it keeps its 3D drawing context"
        )

        # Whatever happens next, a closed viewer does nothing and does not fail.
        opened.page.evaluate(
            "window.manimvtkViewer.close(); window.manimvtkViewer.showFrame(1);"
            "window.manimvtkViewer.resetView(); window.dispatchEvent(new Event('resize'))"
        )
        opened.drag(80, 40)
        opened.page.wait_for_timeout(200)
        assert not opened.errors, opened.errors


# VIEWER-5: every browser, and phones


@pytest.mark.promise("VIEWER-5")
@pytest.mark.parametrize(
    ("engine", "device"),
    [
        ("webkit", "iPhone 13"),
        ("chromium", "Pixel 7"),
        ("webkit", "iPhone 13 landscape"),
    ],
)
def test_fits_a_phone(browsers, export_page, engine, device):
    _, _, page = export_page(ANIMATIONS["Orbit"], animated=True)
    phone = dict(browsers.devices[device])
    phone.pop("default_browser_type", None)
    with browsers.open(engine, page.as_uri(), **phone) as opened:
        assert_shows_a_scene(opened)
        opened.page.tap("#view")  # Take the view over, so that the button shows.
        layout = opened.page.evaluate(
            """() => {
                const box = (id) => document.getElementById(id).getBoundingClientRect();
                return {
                    wide: document.documentElement.scrollWidth, tall: document.documentElement.scrollHeight,
                    width: innerWidth, height: innerHeight,
                    stage: box('stage').toJSON(), play: box('play').toJSON(),
                    slider: box('slider').toJSON(), reset: box('reset').toJSON(),
                };
            }"""
        )
        assert layout["wide"] <= layout["width"], "it scrolls sideways"
        assert layout["tall"] <= layout["height"], "it scrolls up and down"
        stage = layout["stage"]
        assert stage["width"] > 0.5 * min(layout["width"], layout["height"] * 16 / 9)
        assert stage["right"] <= layout["width"] + 1, "the scene is cut off"
        assert stage["bottom"] <= layout["height"] + 1, "the scene is cut off"
        for name in ("play", "reset"):
            assert layout[name]["height"] >= 44, f"{name} is too low to tap"
            assert layout[name]["width"] >= 44, f"{name} is too narrow to tap"
        assert layout["reset"]["right"] <= layout["width"], "the button is cut off"
        assert layout["play"]["bottom"] <= layout["height"] + 1, (
            "the controls are cut off"
        )
        assert layout["slider"]["width"] > 80

        opened.page.tap("#play")
        assert opened.state()["playing"]


@pytest.mark.promise("VIEWER-5")
def test_a_finger_turns_the_scene(browsers, export_page):
    _, _, page = export_page(SCENES["TiltedTorus"])
    phone = dict(browsers.devices["Pixel 7"])
    phone.pop("default_browser_type", None)
    with browsers.open("chromium", page.as_uri(), **phone) as opened:
        before = opened.picture()
        box = opened.page.locator("#view").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        # Real touch input, as from a finger. Made-up events are not treated the same.
        touch = opened.page.context.new_cdp_session(opened.page)
        finger = lambda dx: [{"x": x + dx, "y": y + dx / 3, "id": 1}]  # noqa: E731
        touch.send(
            "Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": finger(0)}
        )
        for step in range(1, 9):
            touch.send(
                "Input.dispatchTouchEvent",
                {"type": "touchMove", "touchPoints": finger(12 * step)},
            )
            opened.settle()
        touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        opened.settle()

        assert not opened.state()["following"], "the touch was ignored"
        blue = lambda p: (p[:, :, 2] > 120) & (p[:, :, 0] < 120)  # noqa: E731
        after = opened.picture()
        both = (blue(before) & blue(after)).sum() / (blue(before) | blue(after)).sum()
        assert both < 0.95, "the scene did not turn"
        scroll = opened.page.evaluate("[scrollX, scrollY, visualViewport.scale]")
        assert scroll == [0, 0, 1], "the page moved instead of the scene"


# VIEWER-6: says what is wrong


@pytest.mark.promise("VIEWER-6")
@every_engine
def test_linked_page_opened_as_a_file_works_or_explains_itself(
    browsers, export_page, engine
):
    """Most browsers do not let a page that was opened as a file read other files."""
    scene, _, page = export_page(SCENES["CloseUp"], embed=False)
    with browsers.open(engine, page.as_uri()) as opened:
        if opened.state()["ready"]:  # Firefox allows it.
            compare(last_frame(scene), opened.picture(), f"file {engine}", 0.97, 10)
        else:
            assert_shows_a_message(
                opened, "scene.json", "web server", "--vtk-viewer embedded"
            )


@pytest.mark.promise("VIEWER-6")
@every_engine
def test_linked_page_works_on_a_server(browsers, export_page, engine):
    scene, _, page = export_page(SCENES["CloseUp"], embed=False)
    assert page.stat().st_size < 2_000_000
    with (
        served(page.parent) as address,
        browsers.open(engine, f"{address}/{page.name}") as opened,
    ):
        assert_shows_a_scene(opened)
        compare(last_frame(scene), opened.picture(), f"linked {engine}", 0.97, 10)


@pytest.mark.promise("VIEWER-6")
def test_missing_file_is_named(browsers, export_page):
    _, _, page = export_page(SCENES["CloseUp"], embed=False)
    view = json.loads((page.parent / "scene.json").read_text())
    lost = view["objects"][0]["file"]
    (page.parent / lost).unlink()
    with (
        served(page.parent) as address,
        browsers.open("chromium", f"{address}/{page.name}") as opened,
    ):
        assert_shows_a_message(opened, lost, "404")


DAMAGE = {
    "newer format": (
        lambda text: text.replace('"version":1', '"version":99', 1),
        ["version 99", "Export"],
    ),
    "cut off": (lambda text: text.replace('{"data":', '{"data"', 1), ["damaged"]),
    "broken object": (
        lambda text: re.sub(
            r'("files":\{"[^"]+":")[A-Za-z0-9+/]{40}', r"\1" + "A" * 40, text, count=1
        ),
        ["not a valid VTK file"],
    ),
    "no frames": (
        lambda text: re.sub(r'"frames":\[.*?\]', '"frames":[]', text, count=1),
        ["no frames"],
    ),
}


@pytest.mark.promise("VIEWER-6")
@pytest.mark.parametrize("name", DAMAGE)
def test_damaged_pages_say_so(browsers, export_page, name):
    damage, words = DAMAGE[name]
    _, _, page = export_page(ANIMATIONS["Shapes"], animated=True)
    text = page.read_text(encoding="utf-8")
    damaged = damage(text)
    assert damaged != text, "the damage did not apply"
    page.write_text(damaged, encoding="utf-8")
    with browsers.open("chromium", page.as_uri()) as opened:
        assert_shows_a_message(opened, *words)


@pytest.mark.promise("VIEWER-6")
@every_engine
def test_browser_without_3d_graphics(browsers, export_page, engine):
    _, _, page = export_page(SCENES["CloseUp"])
    no_webgl = (
        "const real = HTMLCanvasElement.prototype.getContext;"
        "HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {"
        "  return /webgl/.test(kind) ? null : real.call(this, kind, ...rest); };"
    )
    with browsers.open(engine, page.as_uri(), before=no_webgl) as opened:
        assert_shows_a_message(opened, "WebGL")


# VIEWER-7: promises only what works


@pytest.mark.promise("VIEWER-7")
def test_docs_mention_only_what_exists():
    pages = [ROOT / "README.md", *(ROOT / "docs").rglob("*.mdx")]
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for gone in (".vtkjs", "export_to_vtkjs", "viewer template"):
            assert gone not in text, f"{page.relative_to(ROOT)} mentions {gone}"
    assert not hasattr(VTKExporter, "export_to_vtkjs")
    assert "--vtk-viewer" in (ROOT / "docs/vtk/export.mdx").read_text(encoding="utf-8")


@pytest.mark.promise("VIEWER-7")
def test_packaged_page_is_built_from_the_current_source():
    digest = hashlib.sha256()
    for name in ("src/page.html", "src/page.js", "src/viewer.js", "package-lock.json"):
        source = (ROOT / "viewer" / name).read_text(encoding="utf-8")
        digest.update(source.replace("\r\n", "\n").encode())
    built = (ROOT / "manimvtk/vtk/viewer/SOURCE_HASH").read_text().strip()
    assert built == digest.hexdigest(), (
        "run `npm run build` in viewer/ and commit the result"
    )
    notices = (ROOT / "manimvtk/vtk/viewer/THIRD_PARTY_LICENSES.txt").read_text(
        encoding="utf-8"
    )
    assert "@kitware/vtk.js" in notices
