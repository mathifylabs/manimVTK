"""Scenes that are drawn both by Manim and from the exported file."""

from __future__ import annotations

import numpy as np

from manimvtk import (
    BLUE,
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
    NumberLine,
    Square,
    Surface,
    Text,
    Torus,
    VGroup,
    VMobject,
    tempconfig,
)
from manimvtk.camera.three_d_camera import ThreeDCamera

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
