"""Example scenes for the gallery: one for each kind of thing people animate.

``python scripts/gallery.py`` exports all of them and builds a page that shows each one
next to Manim's video, with how long the export took and how large it is. The scenes are
short on purpose: they are also the benchmark for the export.

Every scene has a ``group`` that sorts it in the gallery, and its docstring says what it
is there to show.
"""

from __future__ import annotations

import numpy as np

from manimvtk import *

# ---------------------------------------------------------------------------
# Shapes and text
# ---------------------------------------------------------------------------


class ShapesAppear(Scene):
    """Filled shapes with outlines that are drawn, faded in and grown."""

    group = "Shapes and text"

    def construct(self):
        shapes = VGroup(
            Circle(color=BLUE, fill_opacity=0.6),
            Square(color=RED, fill_opacity=0.6),
            Triangle(color=GREEN, fill_opacity=0.6),
            Star(color=YELLOW, fill_opacity=0.6),
            RegularPolygon(6, color=PURPLE, fill_opacity=0.6),
        ).arrange(RIGHT, buff=0.5)
        self.play(Create(shapes[0]), FadeIn(shapes[1]), run_time=1)
        self.play(GrowFromCenter(shapes[2]), DrawBorderThenFill(shapes[3]), run_time=1)
        self.play(SpinInFromNothing(shapes[4]), run_time=1)
        self.wait(0.5)


class MovingText(Scene):
    """Lines of text that move, shrink and turn together. Nothing changes shape."""

    group = "Shapes and text"

    def construct(self):
        lines = VGroup(
            *[
                Text("The quick brown fox jumps over the lazy dog", font_size=30)
                for _ in range(6)
            ]
        ).arrange(DOWN)
        self.add(lines)
        self.play(lines.animate.shift(UP).scale(0.8), run_time=1.5)
        self.play(Rotate(lines, PI / 6), run_time=1.5)
        self.wait(0.5)


class WritingText(Scene):
    """Text that is written letter by letter, underlined and removed again."""

    group = "Shapes and text"

    def construct(self):
        title = Text("Area of a circle", font_size=56)
        line = Underline(title, color=YELLOW)
        self.play(Write(title), run_time=1.5)
        self.play(Create(line), run_time=0.5)
        self.play(title.animate.to_edge(UP), line.animate.to_edge(UP, buff=1.4))
        self.play(Unwrite(title), FadeOut(line), run_time=1)


class Formula(Scene):
    """A formula that is written and then rearranged. Needs LaTeX."""

    group = "Shapes and text"

    def construct(self):
        first = MathTex("a^2", "+", "b^2", "=", "c^2", font_size=72)
        second = MathTex("c^2", "=", "a^2", "+", "b^2", font_size=72)
        self.play(Write(first), run_time=1.5)
        self.play(TransformMatchingTex(first, second), run_time=1.5)
        self.play(Indicate(second[0]), run_time=1)


class Morphing(Scene):
    """One shape that turns into another. Its shape changes in every frame."""

    group = "Shapes and text"

    def construct(self):
        shape = Circle(color=BLUE, fill_opacity=0.7)
        self.add(shape)
        self.play(Transform(shape, Square(color=RED, fill_opacity=0.7)), run_time=1)
        self.play(Transform(shape, Star(color=YELLOW, fill_opacity=0.7)), run_time=1)
        word = Text("Hello")
        self.play(ReplacementTransform(shape, word), run_time=1)
        self.wait(0.5)


class ColorsAndFades(Scene):
    """Shapes that change color and fade. Their shape and place stay the same."""

    group = "Shapes and text"

    def construct(self):
        plain = Square(color=BLUE, fill_opacity=1).shift(3 * LEFT)
        blended = Circle(fill_opacity=1).set_color_by_gradient(RED, YELLOW, GREEN)
        glassy = Triangle(color=WHITE, fill_opacity=0.3).scale(1.5).shift(3 * RIGHT)
        self.add(plain, blended, glassy)
        self.play(plain.animate.set_color(ORANGE), run_time=1)
        self.play(FadeOut(blended), glassy.animate.set_opacity(0.9), run_time=1)
        self.play(FadeIn(blended), plain.animate.set_fill(opacity=0.2), run_time=1)
        self.wait(0.5)


class Outlines(Scene):
    """Lines of every kind: thick, thin, dashed, with tips, curved, and a brace."""

    group = "Shapes and text"

    def construct(self):
        thick = Line(3 * LEFT, 3 * RIGHT, stroke_width=20, color=BLUE).shift(2 * UP)
        dashed = DashedLine(3 * LEFT, 3 * RIGHT, color=YELLOW).shift(UP)
        arrow = Arrow(3 * LEFT, 3 * RIGHT, color=RED)
        double = DoubleArrow(3 * LEFT, 3 * RIGHT, color=GREEN).shift(DOWN)
        arc = ArcBetweenPoints(3 * LEFT, 3 * RIGHT, angle=PI / 2).shift(2 * DOWN)
        brace = Brace(arrow, DOWN, buff=1.6)
        ring = Circle(radius=0.6, stroke_width=12, color=PINK).shift(5 * RIGHT)
        everything = VGroup(thick, dashed, arrow, double, arc, brace, ring)
        self.play(LaggedStart(*map(Create, everything), lag_ratio=0.3), run_time=2.5)
        self.play(everything.animate.scale(0.7), run_time=1)


class Halo(Scene):
    """Text with a dark edge painted behind its letters, so it stays readable."""

    group = "Shapes and text"

    def construct(self):
        self.add(Rectangle(width=9, height=3, color=TEAL, fill_opacity=1))
        plain = Text("no edge", font_size=60, weight=BOLD).shift(0.7 * UP)
        edged = Text("dark edge", font_size=60, weight=BOLD).shift(0.7 * DOWN)
        edged.set_stroke(BLACK, width=8, background=True)
        self.add(plain, edged)
        self.play(VGroup(plain, edged).animate.shift(2 * RIGHT), run_time=1)


class Layers(Scene):
    """Shapes that overlap. Which one is in front must match Manim."""

    group = "Shapes and text"

    def construct(self):
        back = Square(3, color=BLUE, fill_opacity=1)
        middle = Circle(1.5, color=RED, fill_opacity=1).shift(RIGHT)
        front = Triangle(color=YELLOW, fill_opacity=1).scale(1.5).shift(LEFT)
        label = Text("on top", font_size=30).add_background_rectangle()
        on_top = Dot(radius=0.4, color=GREEN, z_index=5)
        self.add(on_top, back, middle, front, label)
        self.play(middle.animate.shift(3 * LEFT), run_time=1.5)
        self.play(back.animate.set_z_index(10), run_time=0.5)
        self.wait(0.5)


class StillPicture(Scene):
    """A scene without any animation. Its export has one frame."""

    group = "Shapes and text"

    def construct(self):
        self.add(
            Text("Nothing moves here").to_edge(UP),
            Annulus(0.8, 1.6, color=TEAL),
            Square(color=WHITE).scale(2),
        )


# ---------------------------------------------------------------------------
# Graphs and numbers
# ---------------------------------------------------------------------------


class PlottedCurve(Scene):
    """Axes with a curve, the area under it, and a dot that follows the curve."""

    group = "Graphs and numbers"

    def construct(self):
        axes = Axes(x_range=[-4, 4], y_range=[-2, 2], axis_config={"include_tip": True})
        curve = axes.plot(lambda x: np.sin(2 * x), color=BLUE)
        area = axes.get_area(curve, x_range=[0, PI / 2], color=YELLOW, opacity=0.5)
        at = ValueTracker(-4)
        dot = always_redraw(
            lambda: Dot(axes.c2p(at.get_value(), np.sin(2 * at.get_value())), color=RED)
        )
        self.add(axes)
        self.play(Create(curve), run_time=1)
        self.play(FadeIn(area), run_time=0.5)
        self.add(dot)
        self.play(at.animate.set_value(4), run_time=2, rate_func=linear)


class GrowingBars(Scene):
    """A bar chart whose bars change height."""

    group = "Graphs and numbers"

    def construct(self):
        chart = BarChart(
            values=[1, 3, 2, 5, 4],
            bar_names=["A", "B", "C", "D", "E"],
            y_range=[0, 6, 2],
            y_length=4,
            x_length=7,
        )
        self.play(Create(chart), run_time=1.5)
        self.play(chart.animate.change_bar_values([5, 1, 4, 2, 3]), run_time=1.5)
        self.wait(0.5)


class CountingNumber(Scene):
    """A number that counts up, next to a pointer on a number line."""

    group = "Graphs and numbers"

    def construct(self):
        line = NumberLine(x_range=[0, 10, 1], length=10, include_numbers=True)
        value = ValueTracker(0)
        pointer = always_redraw(
            lambda: (
                Triangle(color=RED, fill_opacity=1)
                .scale(0.2)
                .rotate(PI)
                .next_to(line.n2p(value.get_value()), UP, buff=0.1)
            )
        )
        number = DecimalNumber(0, font_size=64).to_edge(UP)
        number.add_updater(lambda m: m.set_value(value.get_value()))
        self.add(line, pointer, number)
        self.play(value.animate.set_value(10), run_time=3, rate_func=smooth)


class Network(Scene):
    """A graph of points and connections that rearranges itself."""

    group = "Graphs and numbers"

    def construct(self):
        points = list(range(8))
        links = [(i, (i + 1) % 8) for i in points] + [(0, 4), (2, 6), (1, 5)]
        graph = Graph(points, links, layout="circular", layout_scale=2.5, labels=True)
        # A fixed seed, so that the video and the export show the same layout.
        self.play(Create(graph), run_time=1.5)
        self.play(
            graph.animate.change_layout(
                "spring", layout_scale=3, layout_config={"seed": 3}
            ),
            run_time=1.5,
        )
        self.wait(0.5)


class Arrows(Scene):
    """A field of many small arrows, with a dot that drifts through it."""

    group = "Graphs and numbers"

    def construct(self):
        field = ArrowVectorField(
            lambda p: np.array([-p[1], p[0], 0]) / 2, x_range=[-5, 5], y_range=[-3, 3]
        )
        dot = Dot(2 * RIGHT, color=YELLOW, radius=0.15)
        self.add(field, dot)
        self.play(Rotate(dot, PI, about_point=ORIGIN), run_time=3, rate_func=linear)


class TableOfValues(Scene):
    """A table with a highlighted cell, and a matrix next to it."""

    group = "Graphs and numbers"

    def construct(self):
        table = Table(
            [["1", "2", "3"], ["4", "5", "6"]],
            row_labels=[Text("x"), Text("y")],
            col_labels=[Text("a"), Text("b"), Text("c")],
            include_outer_lines=True,
        ).scale(0.7)
        table.shift(2.5 * LEFT)
        grid = IntegerMatrix([[1, 0], [0, 1]]).shift(4 * RIGHT)
        self.play(Create(table), run_time=1.5)
        self.play(FadeIn(grid), table.animate.add_highlighted_cell((2, 2), color=GREEN))
        self.wait(0.5)


class BentGrid(Scene):
    """A grid of lines that is sheared, and then bent by a formula."""

    group = "Graphs and numbers"

    def construct(self):
        grid = NumberPlane(x_range=[-6, 6], y_range=[-4, 4])
        self.add(grid)
        self.play(grid.animate.apply_matrix([[1, 1], [0, 1]]), run_time=1.5)
        grid.prepare_for_nonlinear_transform()
        self.play(
            grid.animate.apply_function(
                lambda p: p + np.array([0.3 * np.sin(p[1]), 0.3 * np.sin(p[0]), 0])
            ),
            run_time=1.5,
        )
        self.wait(0.5)


# ---------------------------------------------------------------------------
# Many objects
# ---------------------------------------------------------------------------


class Swarm(Scene):
    """200 dots that each move their own way, and then line up."""

    group = "Many objects"

    def construct(self):
        rng = np.random.default_rng(1)
        places = rng.uniform(-3, 3, (200, 3)) * [2, 1, 0]
        dots = VGroup(*[Dot(place, radius=0.06) for place in places])
        self.add(dots)
        self.play(
            *[d.animate.shift(rng.uniform(-1, 1, 3) * [1, 1, 0]) for d in dots],
            run_time=2,
        )
        self.play(dots.animate.arrange_in_grid(10, 20, buff=0.15), run_time=1.5)
        self.wait(0.5)


class Wave(Scene):
    """A grid of squares that change color and size one after the other."""

    group = "Many objects"

    def construct(self):
        squares = VGroup(
            *[
                Square(0.4, fill_opacity=0.8, color=BLUE, stroke_width=1)
                for _ in range(150)
            ]
        ).arrange_in_grid(10, 15, buff=0.1)
        self.add(squares)
        self.play(
            LaggedStart(
                *[s.animate.set_color(YELLOW).scale(0.5) for s in squares],
                lag_ratio=0.01,
            ),
            run_time=3,
        )


class TurningSquare(Scene):
    """A square that keeps turning by itself, next to things that stay still."""

    group = "Many objects"

    def construct(self):
        still = VGroup(*[Circle(0.5, color=GREY) for _ in range(5)]).arrange(RIGHT)
        still.to_edge(DOWN)
        square = Square(color=ORANGE, fill_opacity=0.8)
        square.add_updater(lambda m, dt: m.rotate(dt * PI))
        self.add(still, square)
        self.wait(3)


# ---------------------------------------------------------------------------
# 3D
# ---------------------------------------------------------------------------


class Hill(ThreeDScene):
    """A 3D surface that appears while the camera goes around it."""

    group = "3D"

    def construct(self):
        self.set_camera_orientation(phi=65 * DEGREES, theta=-45 * DEGREES)
        axes = ThreeDAxes()
        surface = Surface(
            lambda u, v: axes.c2p(u, v, np.sin(u) * np.cos(v)),
            u_range=[-3, 3],
            v_range=[-3, 3],
            resolution=(32, 32),
        )
        self.add(axes)
        self.play(Create(surface), run_time=1.5)
        self.begin_ambient_camera_rotation(rate=0.6)
        self.wait(2)
        self.stop_ambient_camera_rotation()


class Solids(ThreeDScene):
    """A ball, a box, a cone, a cylinder and a ring that turn. They are shaded."""

    group = "3D"

    def construct(self):
        self.set_camera_orientation(phi=70 * DEGREES, theta=-50 * DEGREES)
        solids = VGroup(
            Sphere(radius=0.8, resolution=(16, 16)),
            Cube(side_length=1.3, fill_color=RED, fill_opacity=1),
            Cone(base_radius=0.7, height=1.4, fill_color=GREEN),
            Cylinder(radius=0.6, height=1.4, fill_color=YELLOW),
            Torus(major_radius=0.7, minor_radius=0.25, resolution=(16, 12)),
        ).arrange(RIGHT, buff=0.5)
        self.add(solids)
        self.play(*[Rotate(s, PI, axis=UP + OUT) for s in solids], run_time=3)


class Helix(ThreeDScene):
    """A curve through space with a dot that runs along it."""

    group = "3D"

    def construct(self):
        self.set_camera_orientation(phi=70 * DEGREES, theta=-45 * DEGREES)
        axes = ThreeDAxes(x_range=[-3, 3], y_range=[-3, 3], z_range=[-2, 2])
        helix = ParametricFunction(
            lambda t: np.array([2 * np.cos(t), 2 * np.sin(t), t / 4]),
            t_range=[-2 * PI, 2 * PI],
            color=YELLOW,
        )
        dot = Dot3D(helix.get_start(), color=RED, radius=0.12)
        self.add(axes)
        self.play(Create(helix), run_time=1.5)
        self.add(dot)
        self.play(MoveAlongPath(dot, helix), run_time=2, rate_func=linear)


class PinnedTitle(ThreeDScene):
    """A title pinned to the screen and a label that always faces the viewer."""

    group = "3D"

    def construct(self):
        self.set_camera_orientation(phi=65 * DEGREES, theta=-40 * DEGREES)
        title = Text("Pinned to the screen", font_size=36).to_corner(UL)
        self.add_fixed_in_frame_mobjects(title)
        ring = Torus(major_radius=1.5, minor_radius=0.4, resolution=(20, 12))
        label = Text("faces you", font_size=28).move_to(2.5 * RIGHT + UP)
        self.add_fixed_orientation_mobjects(label)
        self.add(ThreeDAxes(), ring)
        self.begin_ambient_camera_rotation(rate=0.8)
        self.wait(3)


class ChangingSurface(ThreeDScene):
    """A surface whose shape changes in every frame. The heaviest kind of export."""

    group = "3D"

    def construct(self):
        self.set_camera_orientation(phi=65 * DEGREES, theta=-45 * DEGREES)
        time = ValueTracker(0)

        def wave():
            return Surface(
                lambda u, v: np.array(
                    [u, v, 0.5 * np.sin(u + time.get_value()) * np.cos(v)]
                ),
                u_range=[-3, 3],
                v_range=[-3, 3],
                resolution=(24, 24),
            )

        self.add(always_redraw(wave))
        self.play(time.animate.set_value(2 * PI), run_time=3, rate_func=linear)


class CameraFlight(ThreeDScene):
    """Still objects while the camera moves in, tilts and zooms."""

    group = "3D"

    def construct(self):
        self.set_camera_orientation(phi=75 * DEGREES, theta=-60 * DEGREES)
        boxes = VGroup(
            *[
                Cube(side_length=0.8, fill_opacity=1, fill_color=color).shift(place)
                for color, place in zip(
                    [RED, GREEN, BLUE], [2 * LEFT, ORIGIN, 2 * RIGHT]
                )
            ]
        )
        self.add(ThreeDAxes(), boxes)
        self.move_camera(phi=30 * DEGREES, theta=20 * DEGREES, run_time=1.5)
        self.move_camera(zoom=1.8, run_time=1.5)


class FlatShapesInSpace(ThreeDScene):
    """Flat shapes and text that stand at angles in a 3D scene."""

    group = "3D"

    def construct(self):
        self.set_camera_orientation(phi=65 * DEGREES, theta=-45 * DEGREES)
        floor = Square(4, color=BLUE, fill_opacity=0.4)
        wall = Square(4, color=RED, fill_opacity=0.4).rotate(PI / 2, axis=RIGHT)
        wall.shift(2 * UP + 2 * OUT)
        word = Text("3D").rotate(PI / 2, axis=RIGHT).shift(OUT)
        self.add(floor, wall, word)
        self.play(Rotate(word, 2 * PI, axis=OUT), run_time=3, rate_func=linear)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


class ZoomAndPan(MovingCameraScene):
    """A flat scene in which the camera zooms in on a detail and moves on."""

    group = "Camera"

    def construct(self):
        big = Square(6, color=WHITE)
        small = VGroup(
            Circle(0.3, color=RED, fill_opacity=1).shift(2 * LEFT + UP),
            Text("detail", font_size=14).shift(2 * LEFT + 0.5 * UP),
            Star(color=YELLOW, fill_opacity=1).scale(0.3).shift(2 * RIGHT + DOWN),
        )
        self.add(big, small)
        self.play(self.camera.frame.animate.scale(0.3).move_to(small[0]), run_time=1.5)
        self.play(self.camera.frame.animate.move_to(small[2]), run_time=1.5)
        self.play(self.camera.frame.animate.scale(1 / 0.3).move_to(ORIGIN))


# ---------------------------------------------------------------------------
# Not exported yet
# ---------------------------------------------------------------------------


class Picture(Scene):
    """A picture made of pixels next to a shape. Pictures are not exported yet."""

    group = "Other kinds of objects"

    def construct(self):
        ramp = np.linspace(0, 255, 256, dtype=np.uint8)
        pixels = np.stack(
            [
                np.tile(ramp, (128, 1)),
                np.tile(ramp[::-1], (128, 1)),
                np.full((128, 256), 128, dtype=np.uint8),
            ],
            axis=2,
        )
        picture = ImageMobject(pixels).scale(2).shift(2 * LEFT)
        frame = SurroundingRectangle(picture, color=YELLOW)
        circle = Circle(color=BLUE, fill_opacity=0.5).shift(3 * RIGHT)
        self.add(picture, frame, circle)
        self.play(picture.animate.shift(UP), frame.animate.shift(UP), run_time=1.5)
        self.wait(0.5)


class PointCloud(Scene):
    """Thousands of single points, which are not shapes with an outline."""

    group = "Other kinds of objects"

    def construct(self):
        rng = np.random.default_rng(2)
        cloud = PMobject(stroke_width=3)
        places = rng.normal(0, 1.2, (3000, 3)) * [1.5, 1, 0]
        cloud.add_points(places, color=BLUE)
        self.add(cloud)
        self.play(cloud.animate.scale(0.5).set_color(YELLOW), run_time=2)
        self.play(Rotate(cloud, PI / 2), run_time=1)
