"""Scenes that are drawn both by Manim and from the exported file."""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

from manimvtk import (
    BLUE,
    DEGREES,
    DOWN,
    GREEN,
    LEFT,
    PI,
    RED,
    RIGHT,
    TEAL,
    UP,
    YELLOW,
    Annulus,
    Arrow,
    Circle,
    FadeIn,
    FadeOut,
    MovingCameraScene,
    NumberLine,
    Rectangle,
    Scene,
    Square,
    Surface,
    Text,
    ThreeDScene,
    Torus,
    Transform,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    always_redraw,
    config,
    tempconfig,
)
from manimvtk.camera.three_d_camera import ThreeDCamera
from manimvtk.cli.render import commands
from manimvtk.utils.iterables import list_update
from manimvtk.vtk import VTKRenderer

from . import oracles

WIDTH, HEIGHT = 640, 360


def manim_picture(mobject) -> np.ndarray:
    """Draw a mobject head-on with Manim's original renderer, without shading."""
    camera = ThreeDCamera(
        phi=0, theta=-PI / 2, focal_distance=1e6, should_apply_shading=False
    )
    camera.capture_mobjects([mobject])
    return camera.pixel_array[:, :, :3].copy()


def photograph(export, make, outlines="lines", thick=True):
    """The same mobject, drawn by Manim and photographed from its exported file."""
    frame = {"frame_height": 8.0, "frame_width": 8.0 * WIDTH / HEIGHT}
    with tempconfig({"pixel_width": WIDTH, "pixel_height": HEIGHT, **frame}):
        drawn = manim_picture(make())
        path = export(make(), "picture", outlines=outlines)
        return drawn, oracles.picture(path, WIDTH, HEIGHT, 8.0, thick=thick)


SURFACES = {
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


def pentagram():
    """A star drawn in one stroke, so that its outline crosses itself."""
    tips = [
        2.5 * np.array([np.sin(a), np.cos(a), 0]) for a in 4 * PI / 5 * np.arange(6)
    ]
    star = VMobject(fill_color=YELLOW, fill_opacity=1, stroke_width=0)
    return star.set_points_as_corners(tips)


SHAPES = {
    "circle and ring": lambda: VGroup(
        Circle(1.8, color=RED, fill_opacity=1, stroke_width=0).shift(3 * LEFT),
        Annulus(0.8, 1.8, color=TEAL, fill_opacity=1).shift(3 * RIGHT),
    ),
    "letters": lambda: Text("Bag 8%", font_size=160),
    "arrows": lambda: VGroup(
        Arrow(4 * LEFT, 4 * RIGHT, color=YELLOW, stroke_width=20).shift(UP),
        Arrow(4 * RIGHT, 4 * LEFT, color=GREEN, stroke_width=20).shift(DOWN),
    ),
    "number line": lambda: NumberLine([-5, 5, 1], stroke_width=12, tick_size=0.4),
    "outlined square": lambda: Square(
        4, fill_color=RED, fill_opacity=0.5, stroke_color=BLUE, stroke_width=20
    ),
    "gradient": lambda: Square(4, stroke_width=0).set_fill(
        [RED, YELLOW, BLUE], opacity=1
    ),
    "self-crossing star": pentagram,
}


def export_like_a_user(scene_class, media_dir, renderer="cairo", write=None):
    """Render a scene and export it as ``--vtk-export`` does.

    Returns the scene and the path where its entry file should be. ``write`` replaces
    the exporter of the library.
    """
    settings = {"media_dir": str(media_dir), "dry_run": True}
    settings |= {"pixel_width": WIDTH, "pixel_height": HEIGHT}
    name = scene_class.__name__
    folder = Path(media_dir) / "vtk" / name
    with tempconfig(settings):
        if renderer == "vtk" and write is None:
            config.renderer = "vtk"
            try:
                scene = scene_class(renderer=VTKRenderer(vtk_export=True))
                scene.render()
            finally:
                config.renderer = "cairo"
        else:
            scene = scene_class()
            scene.render()
            if write is None:
                commands._export_vtk_files(scene, True, False)
            else:
                write(scene, folder)
    return scene, folder / f"{name}_final.vtm"


def compare(drawn, exported, name, overlap, color) -> None:
    """Assert that two pictures match. If not, keep them in the SPEC_PICTURES folder.

    The third picture shows what only the first one has in red, and what only the second
    one has in green.
    """
    shared = oracles.overlap(drawn, exported)
    difference = oracles.color_difference(drawn, exported)
    if shared > overlap and difference < color:
        return
    if folder := os.environ.get("SPEC_PICTURES"):
        one, other = drawn.max(axis=2) > 40, exported.max(axis=2) > 40
        third = np.zeros_like(drawn)
        third[one & other] = 90
        third[one & ~other] = [255, 60, 60]
        third[other & ~one] = [60, 255, 60]
        Path(folder).mkdir(parents=True, exist_ok=True)
        sheet = Image.fromarray(np.hstack([drawn, exported, third]))
        sheet.save(Path(folder) / f"{re.sub(r'[^a-zA-Z0-9]+', '-', name)}.png")
    raise AssertionError(
        f"{name}: overlap {shared:.3f}, has to be over {overlap}; "
        f"colour difference {difference:.1f}, has to be under {color}"
    )


FRAME_RATE = 10


def animate_like_a_user(
    scene_class, media_dir, renderer="cairo", write=None, **options
):
    """Run the command line on a scene with ``--vtk-time-series``.

    Returns the paths of the video and of the .pvd file. ``write`` replaces the exporter
    of the library.
    """
    name = scene_class.__name__
    size = {"pixel_width": WIDTH, "pixel_height": HEIGHT}
    if renderer == "vtk":
        size = {"pixel_width": 64, "pixel_height": 36}  # It is very slow.
    settings = {
        "media_dir": str(media_dir),
        "frame_rate": FRAME_RATE,
        "write_to_movie": True,
        "dry_run": False,
        **size,
        **options,
    }
    folder = Path(media_dir) / "vtk" / name
    with tempconfig(settings):
        if write is not None:
            config.disable_caching = True
            scene = scene_class()
            writer = write(scene, folder)
            scene.render()
            writer.finish()
        else:
            config.renderer = renderer
            try:
                scene = commands._render_scene(scene_class, False, True)
            finally:
                config.renderer = "cairo"
        video = Path(scene.renderer.file_writer.movie_file_path)
    return video, folder / f"{name}.pvd"


def run_the_command(scene_class, media_dir, time_series=False, **options):
    """Render a scene as the command line does, with a video, and export it.

    ``time_series`` chooses between ``--vtk-export`` and ``--vtk-time-series``. Other
    options go to the command, such as ``vtk_only=True``. Returns the scene.
    """
    settings = {
        "media_dir": str(media_dir),
        "frame_rate": FRAME_RATE,
        "write_to_movie": True,
        "dry_run": False,
        "disable_caching": True,
        "pixel_width": WIDTH,
        "pixel_height": HEIGHT,
    }
    with tempconfig(settings):
        return commands._render_scene(
            scene_class, not time_series, time_series, **options
        )


def last_frame(scene) -> np.ndarray:
    """The last frame of a rendered scene, as Manim draws it."""
    camera = scene.renderer.camera
    size = {"pixel_width": WIDTH, "pixel_height": HEIGHT}
    with tempconfig(size):
        camera.reset()
        camera.capture_mobjects(list_update(scene.mobjects, scene.foreground_mobjects))
    return camera.pixel_array[:, :, :3].copy()


class TiltedTorus(ThreeDScene):
    """A title pinned to the screen and a label that faces the viewer."""

    def construct(self):
        self.set_camera_orientation(phi=65 * DEGREES, theta=-40 * DEGREES, zoom=0.9)
        self.add(
            Torus(major_radius=2, minor_radius=0.7, resolution=(32, 16), stroke_width=0)
        )
        self.add_fixed_in_frame_mobjects(Text("Torus").to_corner(UP + LEFT))
        label = Text("R = 2", color=YELLOW).move_to([3.2, 0, 1])
        self.add_fixed_orientation_mobjects(label)


class RolledView(ThreeDScene):
    """A camera that is rolled, zoomed and moved."""

    def construct(self):
        self.set_camera_orientation(
            phi=50 * DEGREES,
            theta=30 * DEGREES,
            gamma=20 * DEGREES,
            zoom=1.3,
            frame_center=[0.5, -0.4, 0.3],
        )
        self.add(SURFACES["tilted saddle"]())
        self.add_fixed_in_frame_mobjects(Text("Saddle").to_corner(DOWN + LEFT))


class CloseUp(MovingCameraScene):
    """A flat scene seen through a smaller frame that has moved."""

    def construct(self):
        self.camera.frame.scale(0.6).shift(RIGHT + 0.5 * UP)
        self.add(Circle(color=RED, fill_opacity=1), SHAPES["letters"]())


SCENES = {scene.__name__: scene for scene in (TiltedTorus, RolledView, CloseUp)}


class Shapes(Scene):
    """Fades, pauses, movement and transformation next to something that stays."""

    def construct(self):
        self.add(Square(1.5, color=RED, fill_opacity=1).shift(4 * LEFT))
        disc = Circle(1, color=BLUE, fill_opacity=1)
        self.play(FadeIn(disc), run_time=0.4)
        self.wait(0.5)
        self.play(disc.animate.shift(2 * RIGHT), run_time=0.5)
        self.play(Transform(disc, Square(2, color=GREEN, fill_opacity=1)), run_time=0.5)
        self.play(FadeOut(disc), run_time=0.4)
        self.wait(0.3)


class Updaters(Scene):
    """Objects that follow a number, and text that is written."""

    def construct(self):
        x = ValueTracker(-3)
        bar = always_redraw(
            lambda: Rectangle(
                width=x.get_value() + 4, height=1, color=YELLOW, fill_opacity=1
            ).shift(UP)
        )
        self.add(x, bar)
        self.play(x.animate.set_value(2), run_time=0.6)
        self.play(Write(Text("Done", font_size=120).shift(1.5 * DOWN)), run_time=0.6)


class Orbit(ThreeDScene):
    """A camera that moves around a torus with a pinned title and a label."""

    def construct(self):
        self.camera.should_apply_shading = False
        self.add(Torus(2, 0.7, resolution=(24, 12), stroke_width=0))
        self.add_fixed_in_frame_mobjects(
            Text("Torus", font_size=80).to_corner(UP + LEFT)
        )
        label = Text("R", color=YELLOW, font_size=120).move_to([4, 0, 0])
        self.add_fixed_orientation_mobjects(label)
        self.move_camera(phi=60 * DEGREES, theta=-50 * DEGREES, zoom=0.8, run_time=0.5)
        self.begin_ambient_camera_rotation(rate=1)
        self.wait(0.5)


ANIMATIONS = {scene.__name__: scene for scene in (Shapes, Updaters, Orbit)}
