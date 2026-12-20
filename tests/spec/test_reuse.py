"""Checks for the REUSE promises. See promises.toml for what each one means.

The judge is a conversion that starts from nothing: reusing earlier work on a shape has
to give the same result.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.spatial import cKDTree

from manimvtk import (
    DOWN,
    LEFT,
    OUT,
    RIGHT,
    UP,
    Annulus,
    Arrow,
    Circle,
    Dot,
    Ellipse,
    Line,
    RoundedRectangle,
    Square,
    Star,
    Triangle,
    VGroup,
    tempconfig,
)
from manimvtk.vtk import vtk_mobject_adapter

from . import oracles
from .strategies import colors, number

SHAPES = [
    lambda: Circle(1.2),
    lambda: Square(2),
    lambda: Star(5, outer_radius=1.5),
    lambda: Annulus(0.5, 1.4),
    lambda: Triangle(),
    lambda: Line(LEFT, RIGHT + UP),
    lambda: Arrow(LEFT, 2 * RIGHT),
    lambda: Dot(),
    lambda: Ellipse(3, 1),
    lambda: RoundedRectangle(corner_radius=0.3, width=3, height=1.5),
    lambda: VGroup(Circle(0.8), Square(1).shift(2 * RIGHT), Dot(DOWN)),
]
AXES = [OUT, RIGHT, UP, np.array([1.0, 1.0, 1.0])]

# What an animation does to a shape without changing the shape itself ...
MOVES = st.one_of(
    st.tuples(st.just("shift"), number(-3, 3), number(-3, 3), number(-3, 3)),
    st.tuples(st.just("rotate"), number(-3, 3), st.integers(0, len(AXES) - 1)),
    st.tuples(st.just("scale"), number(0.3, 3)),
    st.tuples(st.just("stretch"), number(0.3, 3), st.integers(0, 1)),
    st.tuples(st.just("flip")),
    st.tuples(st.just("recolor"), colors, number(0.1, 1)),
    st.tuples(st.just("thickness"), number(0.5, 10)),
)
# ... and what does change it, or what its pieces are.
CHANGES = st.one_of(
    st.tuples(st.just("bend"), number(0.1, 1)),
    st.tuples(st.just("empty")),
    st.tuples(st.just("no outline")),
    st.tuples(st.just("gradient"), colors, colors),
    st.tuples(st.just("other shape"), st.integers(0, len(SHAPES) - 1)),
)
LOOKS = st.tuples(st.sampled_from([0, 0.5, 1]), st.sampled_from([0, 2, 6]), colors)


def apply(shape, step):
    kind, *values = step
    if kind == "shift":
        shape.shift(values)
    elif kind == "rotate":
        shape.rotate(values[0], axis=AXES[values[1]])
    elif kind == "scale":
        shape.scale(values[0])
    elif kind == "stretch":
        shape.stretch(values[0], values[1])
    elif kind == "flip":
        shape.flip()
    elif kind == "recolor":
        for part in shape.family_members_with_points():
            part.set_fill(values[0], opacity=values[1] * (part.get_fill_opacity() > 0))
            part.set_stroke(values[0])
    elif kind == "thickness":
        for part in shape.family_members_with_points():
            if part.get_stroke_width() > 0:
                part.set_stroke(width=values[0])
    elif kind == "bend":
        shape.apply_function(
            lambda p: p + values[0] * np.sin(2 * p[1]) * RIGHT + 0.3 * p[0] ** 2 * UP
        )
    elif kind == "empty":
        shape.set_fill(opacity=0)
    elif kind == "no outline":
        shape.set_stroke(width=0)
    elif kind == "gradient":
        shape.set_fill([values[0], values[1]], opacity=1)
    elif kind == "other shape":
        shape.become(SHAPES[values[0]]())


def build(shape, look):
    opacity, width, color = look
    made = SHAPES[shape]()
    made.set_fill(color, opacity=opacity)
    made.set_stroke(width=width)
    return made


def read(data, tmp_path, name):
    path = tmp_path / f"{name}.vtp"
    oracles.write_polydata(data, path)
    return oracles.read_mesh(path), oracles.read_lines(path)


def assert_same(reused, fresh, tmp_path):
    """Two conversions show the same thing. Their triangles may be cut differently."""
    (mesh, lines), (judge, judge_lines) = (
        read(reused, tmp_path, "reused"),
        read(fresh, tmp_path, "fresh"),
    )
    assert len(lines) == len(judge_lines)
    for line, expected in zip(lines, judge_lines):
        assert line.points == pytest.approx(expected.points, abs=2e-5)
        assert line.colors == pytest.approx(expected.colors)
        assert line.widths == pytest.approx(expected.widths, rel=1e-5)

    assert (len(mesh.triangles) > 0) == (len(judge.triangles) > 0)
    if len(judge.triangles) == 0:
        return
    size = max(float(np.ptp(judge.points, axis=0).max()), 1e-6)
    assert oracles.area(mesh) == pytest.approx(oracles.area(judge), rel=2e-4, abs=1e-9)
    assert oracles.bounds(mesh) == pytest.approx(oracles.bounds(judge), abs=2e-4 * size)
    used, judge_used = (
        mesh.points[np.unique(mesh.triangles)],
        judge.points[np.unique(judge.triangles)],
    )
    assert cKDTree(used).query(judge_used)[0].max() < 2e-4 * size
    assert cKDTree(judge_used).query(used)[0].max() < 2e-4 * size

    def by_color(m):
        a, b, c = np.moveaxis(m.corners, 1, 0)
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        total: dict[tuple, float] = {}
        for color, part in zip(np.rint(m.colors).astype(int), areas):
            total[tuple(color)] = total.get(tuple(color), 0.0) + part
        return total

    assert by_color(mesh) == pytest.approx(by_color(judge), rel=2e-4, abs=1e-9)

    def facing(m):
        return np.unique(
            np.round(m.point_data["Normals"][np.unique(m.triangles)], 4), axis=0
        )

    assert facing(mesh) == pytest.approx(facing(judge), abs=1e-3)


def convert_twice(shape, steps, outlines):
    """Convert a shape, change it, and convert it again with and without reuse."""
    from manimvtk.vtk.vtk_mobject_adapter import reusing_shapes

    convert = vtk_mobject_adapter.mobject_to_vtk_polydata
    memory: dict = {}
    with tempconfig({"vtk_outlines": outlines}):
        with reusing_shapes(memory):
            convert(shape)
            for step in steps[:-1]:
                apply(shape, step)
                convert(shape)
            apply(shape, steps[-1])
            reused = convert(shape)
        return reused, convert(shape)


# REUSE-1: the same export


@pytest.mark.promise("REUSE-1")
@pytest.mark.parametrize("outlines", ["lines", "tubes"])
@given(
    shape=st.integers(0, len(SHAPES) - 1),
    look=LOOKS,
    steps=st.lists(MOVES, min_size=1, max_size=4),
    shaded=st.booleans(),
)
@example(shape=1, look=(1, 2, None), steps=[("rotate", 1.0, 1)], shaded=True)
@example(shape=3, look=(0.5, 6, None), steps=[("stretch", 0.3, 0)], shaded=False)
@example(shape=10, look=(1, 0, None), steps=[("shift", 1, 2, 3)] * 3, shaded=False)
def test_moved_shapes_are_exported_as_if_new(
    tmp_path_factory, outlines, shape, look, steps, shaded
):
    from manimvtk import BLUE

    made = build(shape, (look[0], look[1], look[2] or BLUE))
    for part in made.family_members_with_points():
        part.shade_in_3d = shaded
    reused, fresh = convert_twice(made, steps, outlines)
    assert_same(reused, fresh, tmp_path_factory.mktemp("reuse"))


@pytest.mark.promise("REUSE-1")
@pytest.mark.parametrize("outlines", ["lines", "tubes"])
@given(
    shape=st.integers(0, len(SHAPES) - 1),
    look=LOOKS,
    steps=st.lists(st.one_of(MOVES, CHANGES), min_size=1, max_size=4),
)
@example(shape=0, look=(1, 2, None), steps=[("bend", 0.5)])
@example(shape=1, look=(1, 2, None), steps=[("shift", 1, 0, 0), ("other shape", 2)])
@example(shape=2, look=(1, 2, None), steps=[("empty",), ("scale", 2)])
def test_changed_shapes_are_worked_out_again(
    tmp_path_factory, outlines, shape, look, steps
):
    from manimvtk import BLUE

    made = build(shape, (look[0], look[1], look[2] or BLUE))
    reused, fresh = convert_twice(made, steps, outlines)
    assert_same(reused, fresh, tmp_path_factory.mktemp("reuse"))


# REUSE-2: the work is really saved


def fresh_work(monkeypatch):
    """Count how often the pieces of a shape are worked out from nothing."""
    counted = []
    work = vtk_mobject_adapter._fresh_pieces
    monkeypatch.setattr(
        vtk_mobject_adapter,
        "_fresh_pieces",
        lambda mobj, outlines: counted.append(mobj) or work(mobj, outlines),
    )
    return counted


@pytest.mark.promise("REUSE-2")
@pytest.mark.parametrize(
    "step",
    [
        ("shift", 1, 2, 0),
        ("rotate", 0.7, 0),
        ("rotate", 0.7, 3),
        ("scale", 2),
        ("stretch", 2, 0),
        ("recolor", "#00FF00", 0.5),
    ],
    ids=lambda step: step[0],
)
def test_a_moved_shape_costs_no_new_work(monkeypatch, step):
    from manimvtk.vtk.vtk_mobject_adapter import reusing_shapes

    group = VGroup(*[Dot([x, 0, 0]) for x in range(5)], Square(), Star())
    convert = vtk_mobject_adapter.mobject_to_vtk_polydata
    with reusing_shapes({}):
        convert(group)
        counted = fresh_work(monkeypatch)
        for _ in range(3):
            apply(group, step)
            convert(group)
    assert not counted


@pytest.mark.promise("REUSE-2")
def test_an_animation_works_each_moving_shape_out_once(export_animation, monkeypatch):
    from manimvtk import Scene

    class Sliding(Scene):
        def construct(self):
            dots = VGroup(*[Dot([x - 2, 0, 0]) for x in range(5)])
            self.add(dots)
            self.play(dots.animate.shift(UP), run_time=0.5)
            self.play(dots.animate.rotate(1).scale(2), run_time=0.5)

    counted = fresh_work(monkeypatch)
    _, entry = export_animation(Sliding)
    assert len(oracles.open_animation(entry).times) == 10
    if counted:  # The reference exporter does its own work.
        assert len(counted) == 5
