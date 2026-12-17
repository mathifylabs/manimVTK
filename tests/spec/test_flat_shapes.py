"""Checks for the FLAT promises. See promises.toml for what each one means."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.spatial import cKDTree

from manimvtk import (
    BLUE,
    LEFT,
    ORIGIN,
    PI,
    RED,
    RIGHT,
    UP,
    YELLOW,
    AnnularSector,
    Arrow,
    Axes,
    Circle,
    DashedLine,
    Dot,
    DoubleArrow,
    Ellipse,
    Line,
    MathTex,
    NumberLine,
    Sector,
    Square,
    Text,
    VGroup,
    VMobject,
)

from . import oracles
from .pictures import SHAPES, photograph
from .strategies import Piece, Plate, colors, number, plates

TWO_SQUARES = Plate((Piece(False, 0.5, 0.0), Piece(False, 0.5, 0.0)))
RING = Plate((Piece(True, 1.0, 0.5),))
styles = st.sampled_from(["lines", "tubes"])


# FLAT-1: smooth curves


@pytest.mark.promise("FLAT-1")
@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (lambda: Circle(1), PI),
        (lambda: Dot(radius=0.1), PI * 0.1**2),
        (lambda: Ellipse(width=4, height=1), PI),
        (lambda: Sector(radius=2, angle=PI / 3), PI * 4 / 6),
        (lambda: AnnularSector(1, 2, angle=PI / 2), PI * 3 / 4),
    ],
    ids=["circle", "dot", "ellipse", "sector", "bow"],
)
def test_curved_area_matches_the_textbook(export, make, expected):
    shape = make().set_style(fill_opacity=1, stroke_width=0)
    assert oracles.area(oracles.read_mesh(export(shape))) == pytest.approx(
        expected, rel=0.003
    )


@pytest.mark.promise("FLAT-1")
@pytest.mark.parametrize("part", ["fill", "outline"])
def test_circle_is_round(export, part):
    circle = Circle(1, fill_opacity=1, stroke_width=0 if part == "fill" else 4)
    path = export(circle)
    if part == "fill":
        rim = oracles.read_mesh(path).corners.reshape(-1, 3)
    else:
        lines = oracles.read_lines(path)
        assert lines, "no outline was exported"
        rim = np.concatenate([line.points for line in lines])
    np.testing.assert_allclose(np.linalg.norm(rim, axis=1), 1, atol=2e-3)
    angles = np.sort(np.unique(np.arctan2(rim[:, 1], rim[:, 0]).round(5)))
    assert np.diff(angles).max() < 0.15, "the corners are far apart"


# FLAT-2: holes stay open


@pytest.mark.promise("FLAT-2")
@given(plate=plates)
@example(plate=RING)
@example(plate=Plate((Piece(False, 1.0, 0.5),)))
@example(plate=Plate((Piece(True, 1.0, 0.5, hole_is_open=False),)))
def test_filled_where_manim_fills(export, plate):
    mesh = oracles.read_mesh(export(plate.build()))
    for spot, filled in plate.spots():
        layers = len(oracles.triangles_at(mesh, spot))
        assert layers == int(filled), f"{layers} layers at {spot}, not {int(filled)}"
    assert oracles.area(mesh) == pytest.approx(plate.area, rel=0.004)


# FLAT-3: nothing is left out


WHOLES = {
    "arrow": lambda: Arrow(2 * LEFT, 2 * RIGHT),
    "double arrow": lambda: DoubleArrow(2 * LEFT, 2 * RIGHT),
    "number line": lambda: NumberLine([-3, 3, 1], include_tip=True),
    "axes": lambda: Axes(x_range=[-2, 2], y_range=[-2, 2]),
    "dashed line": lambda: DashedLine(2 * LEFT, 2 * RIGHT),
    "text": lambda: Text("Bag"),
    "background outline": lambda: Square().set_stroke(RED, 8, background=True),
}


@pytest.mark.promise("FLAT-3")
@pytest.mark.parametrize("name", WHOLES)
@pytest.mark.parametrize("outlines", ["lines", "tubes"])
def test_every_visible_part_is_exported(export, name, outlines):
    whole = WHOLES[name]()
    path = export(whole, outlines=outlines)
    mesh, lines = oracles.read_mesh(path), oracles.read_lines(path)
    faces = mesh.corners.reshape(-1, 3)
    strokes = np.concatenate([np.zeros((0, 3)), *(line.points for line in lines)])
    if outlines == "tubes":
        assert not lines, "tubes were asked for, but there are lines"
        strokes = faces

    for part in whole.family_members_with_points():
        anchors = part.get_start_anchors()
        filled = part.get_fill_opacity() > 0
        width = max(
            part.get_stroke_width(background)
            * (part.get_stroke_opacity(background) > 0)
            for background in (False, True)
        )
        reach = 1e-3 + (0.01 * width if outlines == "tubes" else 0)
        for shown, found in ((filled, faces), (width > 0, strokes)):
            if shown:
                assert len(found), f"{part} was not exported"
                gaps, _ = cKDTree(found).query(anchors)
                assert gaps.max() < reach, (
                    f"{part} is missing near {anchors[gaps.argmax()]}"
                )


@pytest.mark.promise("FLAT-3")
@given(bend=number(-0.5, 0.5), hole=st.sampled_from([0.0, 0.5]))
@example(bend=0.4, hole=0.0)
@example(bend=0.4, hole=0.5)
def test_bent_shapes_are_filled_up_to_their_edge(export, bend, hole):
    """A filled shape that is bent in space has no flat surface to compare with.

    Its faces have to span its outline: complete from above, and touching every edge.
    """
    plate = Plate((Piece(True, 1.0, hole),))
    shape = plate.build()
    shape.points[:, 2] = bend * shape.points[:, 0] ** 2
    mesh = oracles.read_mesh(export(shape))
    for spot, filled in plate.spots():
        assert len(oracles.triangles_at(mesh, spot)) == int(filled)
    # Bending the control points does not give an exact parabola, so ask Manim for it.
    edge = np.array([shape.point_from_proportion(t) for t in np.linspace(0, 1, 400)])
    gaps, _ = cKDTree(edge).query(mesh.corners.reshape(-1, 3))
    assert gaps.max() < 0.03, "a face does not touch the outline"


# FLAT-4: pieces stay separate


@pytest.mark.promise("FLAT-4")
@given(lengths=st.lists(number(0.2, 2), min_size=1, max_size=5))
@example(lengths=[1.0, 1.0])
def test_separate_lines_are_not_joined(export, lengths):
    dashes = VMobject(stroke_width=4)
    for i, length in enumerate(lengths):
        start = 3 * i * RIGHT + (i % 2) * UP
        dashes.append_points(Line(start, start + length * RIGHT).points)
    lines = oracles.read_lines(export(dashes))
    assert sorted(line.length for line in lines) == pytest.approx(
        sorted(lengths), abs=1e-4
    )


@pytest.mark.promise("FLAT-4")
def test_separate_fills_are_not_joined(export):
    mesh = oracles.read_mesh(export(TWO_SQUARES.build()))
    assert oracles.area(mesh) == pytest.approx(2, rel=1e-4)
    assert len(oracles.triangles_at(mesh, [1.5, 0.1])) == 0


# FLAT-5: keeps its outline


@pytest.mark.promise("FLAT-5")
@given(plate=plates, color=colors, width=number(0.5, 20), fill=st.sampled_from([0, 1]))
@example(plate=RING, color=BLUE, width=4.0, fill=1)
def test_outline_as_lines(export, plate, color, width, fill):
    shape = plate.build(fill_opacity=fill, stroke_color=color, stroke_width=width)
    lines = oracles.read_lines(export(shape))
    edges = [
        (2 * PI if piece.round else 8) * piece.size * share
        for piece in plate.pieces
        for share in ([1, piece.hole] if piece.hole else [1])
    ]
    assert sorted(line.length for line in lines) == pytest.approx(
        sorted(edges), rel=0.004
    )
    for line in lines:
        np.testing.assert_allclose(line.points[0], line.points[-1], atol=1e-4)
        wanted = np.tile([*color.to_int_rgb(), 255], (len(line.points), 1))
        np.testing.assert_allclose(line.colors, wanted, atol=1.01)
        assert line.widths is not None, "the thickness is missing"
        np.testing.assert_allclose(line.widths, 0.01 * width, rtol=1e-3)


@pytest.mark.promise("FLAT-5")
@given(color=colors, width=number(4, 40), round_shape=st.booleans())
@example(color=BLUE, width=20.0, round_shape=False)
def test_outline_as_tubes(export, color, width, round_shape):
    shape = Circle(1) if round_shape else Square(2)
    shape.set_style(fill_opacity=0, stroke_color=color, stroke_width=width)
    path = export(shape, outlines="tubes")
    mesh = oracles.read_mesh(path)
    assert len(mesh.triangles), "no tube was exported"
    radius = 0.005 * width
    _, _, (low, high) = oracles.bounds(mesh).T
    assert (low, high) == pytest.approx((-radius, radius), rel=0.1)
    # Solid across its whole thickness, all the way around, and nowhere else.
    for angle in np.linspace(0.05, 2 * PI, 40):
        way = np.array([np.cos(angle), np.sin(angle), 0])
        if not round_shape and abs(abs(way[0]) - abs(way[1])) < 0.35:
            continue  # Corners may be sharp or round.
        edge = 1 if round_shape else 1 / np.abs(way).max()
        slant = 1 if round_shape else np.abs(way).max()
        for share in (-0.8, 0, 0.8):
            spot = way * (edge + share * radius / slant) + [1e-5, 2e-5, 0]
            assert len(oracles.triangles_at(mesh, spot)), f"gap at {spot}"
        for share in (-1.6, 1.6):
            spot = way * (edge + share * radius / slant)
            assert not len(oracles.triangles_at(mesh, spot)), f"too thick at {spot}"
    wanted = np.tile([*color.to_int_rgb(), 255], (len(mesh.colors), 1))
    np.testing.assert_allclose(mesh.colors, wanted, atol=1.01)


# FLAT-6: colours, gradients and transparency


@pytest.mark.promise("FLAT-6")
@given(
    fill=colors,
    stroke=colors,
    fill_opacity=number(0.05, 1),
    stroke_opacity=number(0.05, 1),
)
def test_fill_and_outline_keep_their_own_colors(
    export, fill, stroke, fill_opacity, stroke_opacity
):
    path = export(
        Square(
            fill_color=fill,
            fill_opacity=fill_opacity,
            stroke_color=stroke,
            stroke_opacity=stroke_opacity,
        )
    )
    inside = oracles.color_at(oracles.read_mesh(path), [0.1, 0.23])
    wanted = [*fill.to_int_rgb(), 255 * fill_opacity]
    np.testing.assert_allclose(inside, wanted, atol=1.01)
    lines = oracles.read_lines(path)
    assert lines, "no outline was exported"
    wanted = [*stroke.to_int_rgb(), 255 * stroke_opacity]
    np.testing.assert_allclose(lines[0].colors[0], wanted, atol=1.01)


@pytest.mark.promise("FLAT-6")
@given(stops=st.lists(colors, min_size=2, max_size=4), opacity=number(0.2, 1))
@example(stops=[RED, BLUE], opacity=1.0)
@example(stops=[RED, YELLOW, BLUE], opacity=1.0)
def test_gradients(export, stops, opacity):
    shape = Square(2, stroke_width=4)
    shape.set_fill(stops, opacity=opacity).set_stroke(stops)
    path = export(shape)
    mesh = oracles.read_mesh(path)
    start, end = shape.get_gradient_start_and_end_points()
    channels = np.array([[*c.to_int_rgb()] for c in stops], float).T

    def wanted(spot):
        at = (spot - start) @ (end - start) / ((end - start) @ (end - start))
        return [np.interp(at, np.linspace(0, 1, len(stops)), c) for c in channels]

    for x, y in np.random.default_rng(1).uniform(-0.98, 0.98, (30, 2)):
        found = oracles.color_at(mesh, [x, y])
        np.testing.assert_allclose(found[:3], wanted(np.array([x, y, 0])), atol=2.5)
        assert found[3] == pytest.approx(255 * opacity, abs=1.01)
    lines = oracles.read_lines(path)
    assert lines, "no outline was exported"
    for point, color in zip(lines[0].points, lines[0].colors):
        np.testing.assert_allclose(color[:3], wanted(point), atol=2.5)


# FLAT-7: moves and groups exactly


@pytest.mark.promise("FLAT-7")
@given(
    plate=plates,
    shift=st.tuples(*[number(-5, 5)] * 3),
    angle=number(-3, 3),
    tilt=st.tuples(number(-1, 1), number(-1, 1), number(0.1, 1)),
    factor=number(0.2, 4),
)
def test_export_follows_the_shape(export, plate, shift, angle, tilt, factor):
    moved = plate.build(stroke_width=4)
    moved.scale(factor, about_point=ORIGIN)
    moved.rotate(angle, axis=np.array(tilt), about_point=ORIGIN)
    moved.shift(np.array(shift))
    path = export(moved, "moved")

    # Undo the move on the export. It must fill the same spots as before.
    x, y, z = np.array(tilt) / np.linalg.norm(tilt)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    turn = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross

    def undo(points):
        return (points - np.array(shift)) @ turn / factor

    mesh = oracles.read_mesh(path)
    mesh.points = undo(mesh.points)
    np.testing.assert_allclose(mesh.points[:, 2], 0, atol=1e-3)
    for spot, filled in plate.spots():
        assert len(oracles.triangles_at(mesh, spot)) == int(filled)

    still = oracles.read_lines(export(plate.build(stroke_width=4), "still"))
    after = oracles.read_lines(path)
    assert still, "no outline was exported"
    assert len(after) == len(still)
    for one, other in zip(still, after):
        np.testing.assert_allclose(undo(other.points), one.points, atol=1e-3)


@pytest.mark.promise("FLAT-7")
@given(plate=plates, outlines=styles)
def test_grouping_a_shape_changes_nothing(export, plate, outlines):
    def results(mobject, name):
        path = export(mobject, name, outlines=outlines)
        mesh, lines = oracles.read_mesh(path), oracles.read_lines(path)
        assert len(mesh.triangles), "no faces were exported"
        return (
            oracles.area(mesh),
            len(mesh.triangles),
            len(lines),
            sum(line.length for line in lines),
            *oracles.bounds(mesh).ravel(),
            *np.unique(mesh.colors, axis=0).ravel(),
        )

    style = {"fill_color": RED, "stroke_color": BLUE, "stroke_width": 4}
    alone = results(plate.build(**style), "alone")
    grouped = results(VGroup(VGroup(plate.build(**style))), "grouped")
    assert grouped == pytest.approx(alone, rel=1e-5, abs=1e-5)
    if outlines == "lines":
        assert alone[2], "no outline was exported"


# FLAT-8: looks like Manim


@pytest.mark.promise("FLAT-8")
@pytest.mark.parametrize("name", SHAPES)
@pytest.mark.parametrize("outlines", ["lines", "tubes"])
def test_shape_matches_manim(export, name, outlines):
    drawn, exported = photograph(export, SHAPES[name], outlines)
    assert oracles.overlap(drawn, exported) > 0.98
    assert oracles.color_difference(drawn, exported) < 10


FORMULAS = {
    "integral": r"\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}",
    "matrix": r"\begin{bmatrix} a & b \\ c & d \end{bmatrix} \otimes \hat{\Phi}",
}


@pytest.mark.promise("FLAT-8")
@pytest.mark.skipif(shutil.which("latex") is None, reason="needs LaTeX")
@pytest.mark.parametrize("name", FORMULAS)
def test_formula_matches_manim(export, name):
    drawn, exported = photograph(export, lambda: MathTex(FORMULAS[name], font_size=110))
    assert (drawn.max(axis=2) > 40).any(), "Manim drew nothing"
    # Formulas have hairlines of about one pixel, where soft edges differ more.
    assert oracles.overlap(drawn, exported) > 0.95
    assert oracles.color_difference(drawn, exported) < 10
