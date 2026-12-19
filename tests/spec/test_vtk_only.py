"""Checks for the ONLY promises. See promises.toml for what each one means.

The judge is an export without the flag: ``--vtk-only`` has to write the same files.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from manimvtk import tempconfig
from manimvtk.__main__ import main
from manimvtk.camera.camera import Camera

from . import sabotage
from .pictures import ANIMATIONS, SCENES, run_the_command

EVERY_SCENE = {**SCENES, **ANIMATIONS}
PICTURES_AND_VIDEOS = {".mp4", ".mov", ".webm", ".gif", ".png", ".jpg"}


def files_in(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def without_drawing(request, monkeypatch):
    """Run the command with ``--vtk-only``, sabotaged if asked to."""

    def run(scene_class, media_dir, time_series):
        spoil = sabotage.COMMAND.get(request.config.getoption("--sabotage"))
        if spoil:
            spoil(monkeypatch)
        return run_the_command(scene_class, media_dir, time_series, vtk_only=True)

    return run


# ONLY-1: the same files


@pytest.mark.promise("ONLY-1")
@pytest.mark.parametrize("time_series", [False, True], ids=["end state", "every frame"])
@pytest.mark.parametrize("name", EVERY_SCENE)
def test_same_files_as_a_normal_export(without_drawing, tmp_path, name, time_series):
    run_the_command(EVERY_SCENE[name], tmp_path / "normal", time_series)
    without_drawing(EVERY_SCENE[name], tmp_path / "only", time_series)

    normal = files_in(tmp_path / "normal" / "vtk")
    only = files_in(tmp_path / "only" / "vtk")
    assert normal, "the judge wrote nothing"
    assert sorted(only) == sorted(normal)
    different = [path for path in normal if normal[path] != only[path]]
    assert not different


# ONLY-2: nothing drawn, nothing else written


@pytest.mark.promise("ONLY-2")
@pytest.mark.parametrize("time_series", [False, True], ids=["end state", "every frame"])
@pytest.mark.parametrize("name", EVERY_SCENE)
def test_nothing_is_drawn_or_written(
    without_drawing, tmp_path, monkeypatch, name, time_series
):
    drawn = []
    draw = Camera.capture_mobjects
    monkeypatch.setattr(
        Camera,
        "capture_mobjects",
        lambda self, *args, **kwargs: drawn.append(1) or draw(self, *args, **kwargs),
    )

    def pictures_and_videos(folder):
        return [p for p in files_in(folder) if Path(p).suffix in PICTURES_AND_VIDEOS]

    run_the_command(EVERY_SCENE[name], tmp_path / "normal", time_series)
    assert drawn, "the judge has to notice drawing"
    assert pictures_and_videos(tmp_path / "normal"), "the judge has to notice a video"

    drawn.clear()
    without_drawing(EVERY_SCENE[name], tmp_path / "only", time_series)
    assert not drawn
    assert not pictures_and_videos(tmp_path / "only")


# ONLY-3: one flag is enough

SCENE_FILE = """
from manimvtk import *

class Moving(Scene):
    def construct(self):
        dot = Dot()
        self.add(Square())
        self.play(dot.animate.shift(RIGHT), run_time=0.5)
        self.wait(0.2)
"""


def command(tmp_path, *flags):
    """Run ``manimvtk render`` on a small scene. Returns the result and the files."""
    source = tmp_path / "moving.py"
    source.write_text(SCENE_FILE)
    media = tmp_path / "media"
    with tempconfig({}):
        result = CliRunner().invoke(
            main,
            ["render", str(source), "Moving", "-ql", "--media_dir", str(media), *flags],
            prog_name="manimvtk",
        )
    return result, sorted(files_in(media)) if media.exists() else []


@pytest.mark.promise("ONLY-3")
def test_the_flag_alone_exports_the_end_state(tmp_path):
    result, files = command(tmp_path, "--vtk-only")
    assert result.exit_code == 0, result.output
    assert "vtk/Moving/Moving_final.vtm" in files
    assert "vtk/Moving/scene.json" in files
    assert "vtk/Moving/Moving_viewer.html" in files
    assert not [f for f in files if Path(f).suffix in PICTURES_AND_VIDEOS]


@pytest.mark.promise("ONLY-3")
def test_with_time_series_it_exports_every_frame(tmp_path):
    result, files = command(tmp_path, "--vtk-only", "--vtk-time-series")
    assert result.exit_code == 0, result.output
    assert "vtk/Moving/Moving.pvd" in files
    assert "vtk/Moving/animation.json" in files
    assert "vtk/Moving/Moving_final.vtm" not in files, "only what was asked for"
    assert not [f for f in files if Path(f).suffix in PICTURES_AND_VIDEOS]


@pytest.mark.promise("ONLY-3")
@pytest.mark.parametrize("renderer", ["vtk", "opengl"])
def test_other_renderers_are_refused(tmp_path, renderer):
    result, files = command(tmp_path, "--vtk-only", "--renderer", renderer)
    assert result.exit_code != 0
    assert "--vtk-only" in result.output
    assert "cairo" in result.output.lower()
    assert not files, "it has to refuse before it writes anything"
