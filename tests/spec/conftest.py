"""Connects checks to promises and enforces the known_broken ratchet."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tomllib
from hypothesis import HealthCheck, settings

import manimvtk.vtk.vtk_exporter as exporter_module
from manimvtk import tempconfig
from manimvtk.vtk import vtk_mobject_adapter

from . import reference, sabotage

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


def pytest_collection_modifyitems(config, items):
    judging_library = config.getoption("--exporter") == "library"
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
    elif name:
        raise pytest.UsageError(f"unknown sabotage: {name}")
    monkeypatch.setattr(exporter_module, "mobject_to_vtk_polydata", convert)


@pytest.fixture
def export(tmp_path):
    """Export a mobject the way users do. Returns the path of the file."""
    exporter = exporter_module.VTKExporter(tmp_path, "spec")

    def run(mobject, name=None, outlines=None):
        with tempconfig({"vtk_outlines": outlines} if outlines else {}):
            return exporter.export_mobject(mobject, name)

    return run
