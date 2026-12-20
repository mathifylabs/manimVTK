"""Connects checks to promises and enforces the known_broken ratchet."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tomllib
from hypothesis import HealthCheck, Phase, settings

import manimvtk.vtk.vtk_exporter as exporter_module
from manimvtk import tempconfig
from manimvtk.vtk import vtk_mobject_adapter
from manimvtk.vtk.web_viewer import write_viewer

from . import pictures, reference, sabotage
from .browsers import start_browsers

PROMISES = tomllib.loads((Path(__file__).parent / "promises.toml").read_text())
PROMISES.pop("sabotage")

# Derandomized, so that a verdict never depends on luck.
settings.register_profile(
    "spec",
    max_examples=40,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
settings.load_profile("spec")


def pytest_configure(config):
    if config.getoption("--sabotage"):
        # One failure is enough, so do not look for the simplest one.
        settings.register_profile(
            "sabotage",
            settings.get_profile("spec"),
            phases=[Phase.explicit, Phase.generate],
        )
        settings.load_profile("sabotage")


def pytest_collection_modifyitems(config, items):
    judging_library = config.getoption("--exporter") == "library"
    if name := config.getoption("--sabotage"):
        # Checks that fail anyway cannot notice anything. Start with the likely ones.
        broken = {c for p in PROMISES.values() for c in p["known_broken"]}
        likely = "test_surfaces"
        if name in sabotage.PAGE:
            likely = "test_viewer"
        if "light" in name or "shaded" in name or "face" in name:
            likely = "test_shading"
        if name in sabotage.COMMAND:
            likely = "test_vtk_only"
        if name in sabotage.REUSE:
            likely = "test_reuse"
        if name in sabotage.SCENE:
            likely = "test_scenes"
        elif name in sabotage.ANIMATION:
            likely = "test_animations"
        items[:] = sorted(
            (i for i in items if not (judging_library and i.name in broken)),
            key=lambda i: likely not in i.nodeid,
        )
    for item in items:
        marker = item.get_closest_marker("promise")
        if marker is None:
            continue
        promise = PROMISES[marker.args[0]]
        if judging_library and item.name in promise["known_broken"]:
            item.add_marker(pytest.mark.xfail(strict=True, reason="known broken"))


_results: list[dict] = []


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    marker = item.get_closest_marker("promise")
    if marker is None or not (report.when == "call" or report.failed):
        return
    # What the check itself said, whether or not failure was expected.
    broken = report.failed or (report.skipped and hasattr(report, "wasxfail"))
    _results.append(
        {
            "promise": marker.args[0],
            "check": item.name,
            "held": not broken,
            "expected": not report.failed,
        }
    )


def pytest_sessionfinish(session):
    path = session.config.getoption("--results")
    if path:
        Path(path).write_text(json.dumps(_results))


@pytest.fixture(autouse=True)
def _choose_exporter(request, monkeypatch):
    """Swap in the reference exporter or a sabotage, if asked to."""
    convert = exporter_module.mobject_to_vtk_polydata
    if request.config.getoption("--exporter") == "reference":
        convert = reference.reference_polydata

    name = request.config.getoption("--sabotage")
    if name in sabotage.EXPORT:
        corrupt, original = sabotage.EXPORT[name], convert
        convert = lambda mobject: corrupt(original(mobject))  # noqa: E731
    elif name in sabotage.DATA:
        spoil = sabotage.DATA[name]
        for attach in ("add_scalar_field", "add_vector_field"):
            original = getattr(vtk_mobject_adapter, attach)
            monkeypatch.setattr(
                vtk_mobject_adapter,
                attach,
                lambda data, label, values, _f=original: _f(data, label, spoil(values)),
            )
    elif name and name not in {
        **sabotage.SCENE,
        **sabotage.ANIMATION,
        **sabotage.PAGE,
        **sabotage.COMMAND,
        **sabotage.REUSE,
    }:
        raise pytest.UsageError(f"unknown sabotage: {name}")
    if name in sabotage.REUSE:
        sabotage.REUSE[name](monkeypatch)
    monkeypatch.setattr(exporter_module, "mobject_to_vtk_polydata", convert)
    if request.config.getoption("--exporter") == "reference":
        monkeypatch.setattr(reference, "convert", convert)


@pytest.fixture
def export(tmp_path):
    """Export a mobject the way users do. Returns the path of the file."""
    exporter = exporter_module.VTKExporter(tmp_path, "spec")

    def run(mobject, name=None, outlines=None):
        with tempconfig({"vtk_outlines": outlines} if outlines else {}):
            return exporter.export_mobject(mobject, name)

    return run


@pytest.fixture
def export_scene(request, tmp_path):
    """Render a scene and export it as ``--vtk-export`` does. Returns scene and entry file."""

    def run(scene_class, renderer="cairo"):
        judging_reference = request.config.getoption("--exporter") == "reference"
        write = reference.export_scene if judging_reference else None
        scene, entry = pictures.export_like_a_user(
            scene_class, tmp_path, renderer, write
        )
        corrupt = sabotage.SCENE.get(request.config.getoption("--sabotage"))
        if corrupt:
            corrupt(entry)
        return scene, entry

    return run


@pytest.fixture
def export_animation(request, tmp_path):
    """Render a scene to a video and export its animation, as ``--vtk-time-series`` does.

    Returns the path of the video and of the .pvd file.
    """

    def run(scene_class, renderer="cairo", **options):
        judging_reference = request.config.getoption("--exporter") == "reference"
        write = reference.AnimationWriter if judging_reference else None
        video, entry = pictures.animate_like_a_user(
            scene_class, tmp_path, renderer, write, **options
        )
        corrupt = sabotage.ANIMATION.get(request.config.getoption("--sabotage"))
        if corrupt:
            corrupt(entry)
        return video, entry

    return run


@pytest.fixture(scope="session")
def browsers():
    """Chromium, Firefox and WebKit, each started once."""
    running = start_browsers()
    yield running
    running.close()


@pytest.fixture
def export_page(request, tmp_path):
    """Export a scene or an animation with its web page. Returns scene, video and page."""

    def run(scene_class, animated=False, embed=True):
        judging_reference = request.config.getoption("--exporter") == "reference"
        scene = video = None
        if animated:
            write = reference.AnimationWriter if judging_reference else None
            video, entry = pictures.animate_like_a_user(
                scene_class, tmp_path, write=write
            )
            description = entry.parent / "animation.json"
        else:
            write = reference.export_scene if judging_reference else None
            scene, entry = pictures.export_like_a_user(
                scene_class, tmp_path, write=write
            )
            description = entry.parent / "scene.json"
        page = description.parent / f"{scene_class.__name__}_viewer.html"
        if judging_reference or not embed:
            # The viewer has to show any export that follows the documented layout.
            page = write_viewer(description, scene_class.__name__, embed)
        corrupt = sabotage.PAGE.get(request.config.getoption("--sabotage"))
        if corrupt:
            corrupt(page)
        return scene, video, page

    return run
