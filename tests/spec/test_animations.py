"""Checks for the ANIM promises. See promises.toml for what each one means.

The judge is the video that Manim makes: frame by frame, the export has to agree with it.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from manimvtk import (
    BLUE,
    LEFT,
    RED,
    RIGHT,
    UP,
    YELLOW,
    Circle,
    Dot,
    Group,
    PointCloudDot,
    Scene,
    Square,
    Surface,
    VGroup,
)

from . import oracles
from .pictures import ANIMATIONS, FRAME_RATE, HEIGHT, WIDTH


def times_of(count):
    return pytest.approx([i / FRAME_RATE for i in range(count)], abs=1e-5)


# ANIM-1: the whole video


@pytest.mark.promise("ANIM-1")
@pytest.mark.parametrize("name", ANIMATIONS)
def test_one_entry_for_each_video_frame(export_animation, name):
    video, entry = export_animation(ANIMATIONS[name])
    animation = oracles.open_animation(entry)
    count = len(oracles.video_frames(video))
    assert animation.times == times_of(count)
    assert all(path.exists() for path in animation.entries)
    assert animation.info is not None, "there is no animation.json"
    assert animation.info["frameRate"] == FRAME_RATE
    assert [frame["time"] for frame in animation.info["frames"]] == times_of(count)
    assert animation.info["duration"] == pytest.approx(count / FRAME_RATE)


steps = st.lists(
    st.tuples(st.sampled_from(["wait", "move"]), st.integers(1, 6)),
    min_size=1,
    max_size=4,
)


@pytest.mark.promise("ANIM-1")
@settings(max_examples=12)
@given(steps=steps)
@example(steps=[("wait", 5)])
@example(steps=[("move", 3), ("wait", 4)])
def test_any_mix_of_pauses_and_movement(export_animation, steps):
    class Example(Scene):
        def construct(self):
            dot = Dot()
            self.add(dot)
            for kind, frames in steps:
                if kind == "wait":
                    self.wait(frames / FRAME_RATE)
                else:
                    self.play(dot.animate.shift(RIGHT), run_time=frames / FRAME_RATE)

    small = {"pixel_width": 64, "pixel_height": 36}
    video, entry = export_animation(Example, **small)
    animation = oracles.open_animation(entry)
    assert animation.times == times_of(len(oracles.video_frames(video)))


@pytest.mark.promise("ANIM-1")
def test_scene_without_animation_has_one_frame(export_animation):
    class Example(Scene):
        def construct(self):
            self.add(Circle())

    _, entry = export_animation(Example)
    animation = oracles.open_animation(entry)
    assert animation.times == [0]
    assert len(animation.frame(0).files) == 1


# ANIM-2: same with every renderer


@pytest.mark.promise("ANIM-2")
@pytest.mark.parametrize("name", ["Shapes", "Orbit"])
def test_renderers_agree(export_animation, name):
    def contents(renderer):
        _, entry = export_animation(ANIMATIONS[name], renderer)
        animation = oracles.open_animation(entry)
        read = cache(oracles.read_mesh)
        return animation.times, [
            [
                (item["name"], item["space"], read(frame.folder / item["file"]))
                for item in frame.objects()
            ]
            for frame in map(animation.frame, range(len(animation.times)))
        ]

    times, frames = contents("cairo")
    other_times, other_frames = contents("vtk")
    assert other_times == pytest.approx(times)
    for ours, theirs in zip(frames, other_frames):
        assert [item[:2] for item in ours] == [item[:2] for item in theirs]
        for (*_, one), (*_, other) in zip(ours, theirs):
            np.testing.assert_allclose(one.corners, other.corners, atol=1e-4)


# ANIM-3 and ANIM-4: shows the right moment, also when the camera moves


def check_against_video(export_animation, name):
    video, entry = export_animation(ANIMATIONS[name])
    animation = oracles.open_animation(entry)
    frames = oracles.video_frames(video)
    assert len(animation.times) == len(frames)
    for index, filmed in enumerate(frames):
        shown = oracles.scene_picture(animation.frame(index), WIDTH, HEIGHT)
        # Where the video shows nothing yet, the export has to be empty too.
        if (filmed.max(axis=2) > 40).sum() < 50:
            assert (shown.max(axis=2) > 40).sum() < 100, f"frame {index}"
            continue
        assert oracles.overlap(filmed, shown) > 0.93, f"frame {index}"
        assert oracles.color_difference(filmed, shown) < 14, f"frame {index}"


@pytest.mark.promise("ANIM-3")
@pytest.mark.parametrize("name", ["Shapes", "Updaters"])
def test_frames_match_the_video(export_animation, name):
    check_against_video(export_animation, name)


CHANGES = {
    "place": lambda m: m.shift(0.001 * RIGHT),
    "fill color": lambda m: m.set_fill(BLUE),
    "fill opacity": lambda m: m.set_fill(opacity=0.4),
    "gradient": lambda m: m.set_fill([RED, BLUE]),
    "outline color": lambda m: m.set_stroke(BLUE),
    "outline opacity": lambda m: m.set_stroke(opacity=0.4),
    "outline width": lambda m: m.set_stroke(width=9),
    "background outline": lambda m: m.set_stroke(BLUE, 9, background=True),
    "gradient direction": lambda m: m.set_sheen_direction(UP),
    "member": lambda m: m.add(Dot()),
    "member color": lambda m: m.submobjects[0].set_fill(BLUE),
    "dot color": lambda m: m.cloud.set_color(BLUE),
    "order": lambda m: m.whole.submobjects.reverse(),
}


@pytest.mark.promise("ANIM-3")
@pytest.mark.parametrize("name", CHANGES)
def test_every_visible_change_reaches_the_next_frame(export_animation, name):
    class Example(Scene):
        def construct(self):
            shape = Square(fill_opacity=0.8, stroke_color=RED)
            shape.set_fill([RED, YELLOW])
            shape.add(Circle(0.2, fill_opacity=1))
            shape.cloud = PointCloudDot(radius=0.2)
            shape.whole = Group(shape, shape.cloud)
            self.add(shape.whole)
            self.wait(0.1)
            CHANGES[name](shape)
            self.wait(0.1)

    small = {"pixel_width": 64, "pixel_height": 36}
    _, entry = export_animation(Example, **small)
    animation = oracles.open_animation(entry)
    before, after = animation.frame(0), animation.frame(1)

    def contents(frame):
        return [(frame.folder / file).read_bytes() for file in frame.files]

    assert contents(before) != contents(after), "the change is missing"


@pytest.mark.promise("ANIM-4")
def test_moving_camera_matches_the_video(export_animation):
    check_against_video(export_animation, "Orbit")


@pytest.mark.promise("ANIM-4")
def test_roles_are_kept_in_every_frame(export_animation):
    _, entry = export_animation(ANIMATIONS["Orbit"])
    animation = oracles.open_animation(entry)
    for index in range(len(animation.times)):
        roles = [item["space"] for item in animation.frame(index).objects()]
        assert roles == ["world", "screen", "billboard"]


# ANIM-5: every frame is a full export


class Mixed(Scene):
    def construct(self):
        self.add_foreground_mobjects(Dot(color=RED).shift(UP))
        self.add(
            VGroup(Circle(fill_opacity=0.5), Square()).shift(LEFT),
            Surface(lambda u, v: np.array([u, v, 0]), resolution=3, fill_opacity=0.7),
        )
        self.wait(0.2)


@pytest.mark.promise("ANIM-5")
def test_a_frame_equals_a_scene_export(export_animation, export_scene):
    _, entry = export_animation(Mixed)
    frame = oracles.open_animation(entry).frame(-1)
    _, entry = export_scene(Mixed)
    scene = oracles.open_scene(entry)
    assert len(frame.files) == len(scene.files) == 3
    for ours, theirs in zip(frame.objects(), scene.objects()):
        assert (ours["name"], ours["space"]) == (theirs["name"], theirs["space"])
        one = oracles.read_mesh(frame.folder / ours["file"])
        other = oracles.read_mesh(scene.folder / theirs["file"])
        np.testing.assert_array_equal(one.points, other.points)
        np.testing.assert_array_equal(one.triangles, other.triangles)
        np.testing.assert_array_equal(one.point_colors, other.point_colors)
    for key in ("background", "frame", "camera", "screen"):
        assert frame.view[key] == scene.view[key]


# ANIM-6: stored once


@pytest.mark.promise("ANIM-6")
@pytest.mark.parametrize("still", [1, 4])
def test_still_objects_are_stored_once(export_animation, still):
    class Example(Scene):
        def construct(self):
            self.add(*(Square(fill_opacity=1).shift(i * UP) for i in range(still)))
            dot = Dot()
            self.play(dot.animate(rate_func=lambda t: t).shift(RIGHT), run_time=0.8)
            self.wait(2)

    small = {"pixel_width": 64, "pixel_height": 36}
    _, entry = export_animation(Example, **small)
    animation = oracles.open_animation(entry)
    assert len(animation.times) == 28
    used = {
        (animation.frame(i).folder / item["file"]).resolve()
        for i in range(28)
        for item in animation.frame(i).objects()
    }
    # One file for each still object, and one for each place of the dot.
    assert len(used) <= still + 9
    stored = {path.resolve() for path in entry.parent.rglob("*.vtp")}
    assert stored == used, "there are files that no frame uses"


# ANIM-7: complete after reuse, exact for parts


@pytest.mark.promise("ANIM-7")
def test_complete_when_the_video_is_cached(export_animation):
    options = {"disable_caching": False, "pixel_width": 64, "pixel_height": 36}
    _, entry = export_animation(ANIMATIONS["Shapes"], **options)
    first = oracles.open_animation(entry)
    video, entry = export_animation(ANIMATIONS["Shapes"], **options)
    again = oracles.open_animation(entry)
    assert len(first.times) == len(again.times) == len(oracles.video_frames(video))


@pytest.mark.promise("ANIM-7")
def test_only_the_rendered_part(export_animation):
    part = {"from_animation_number": 2, "upto_animation_number": 3}
    video, entry = export_animation(ANIMATIONS["Shapes"], **part)
    animation = oracles.open_animation(entry)
    frames = oracles.video_frames(video)
    assert len(frames) == 10
    assert animation.times == times_of(10)
    for index in (0, 5, 9):
        shown = oracles.scene_picture(animation.frame(index), WIDTH, HEIGHT)
        assert oracles.overlap(frames[index], shown) > 0.93
