from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import cairo
import moderngl
import pytest

import manimvtk

# The promise checks read promises.toml with tomllib, which needs Python 3.11.
collect_ignore = ["spec"] if sys.version_info < (3, 11) else []


def pytest_report_header(config):
    try:
        ctx = moderngl.create_standalone_context()
        info = ctx.info
        ctx.release()
    except Exception as e:
        raise Exception("Error while creating moderngl context") from e

    return (
        f"\nCairo Version: {cairo.cairo_version()}",
        "\nOpenGL information",
        "------------------",
        f"vendor: {info['GL_VENDOR'].strip()}",
        f"renderer: {info['GL_RENDERER'].strip()}",
        f"version: {info['GL_VERSION'].strip()}\n",
    )


def pytest_addoption(parser):
    parser.addoption(
        "--skip_slow",
        action="store_true",
        default=False,
        help="Will skip all the slow marked tests. Slow tests are arbitrarily marked as such.",
    )
    parser.addoption(
        "--show_diff",
        action="store_true",
        default=False,
        help="Will show a visual comparison if a graphical unit test fails.",
    )
    parser.addoption(
        "--set_test",
        action="store_true",
        default=False,
        help="Will create the control data for EACH running tests. ",
    )
    spec = parser.getgroup("spec", "promise checks in tests/spec")
    spec.addoption("--exporter", choices=["library", "reference"], default="library")
    spec.addoption("--sabotage", default="", help="Corrupt every export in this way.")
    spec.addoption("--results", default="", help="Write promise results to this file.")


def pytest_configure(config):
    # An older Cairo skips every picture test, which must not pass for a verdict.
    if os.environ.get("MANIMVTK_REFEREE") and cairo.cairo_version() < 11800:
        raise pytest.UsageError("the referee needs Cairo 1.18 or newer")
    config.addinivalue_line("markers", "skip_end_to_end: mark test as end_to_end test")
    config.addinivalue_line("markers", "promise(id): check for a promise in tests/spec")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--skip_slow"):
        return
    else:
        slow_skip = pytest.mark.skip(
            reason="Slow test skipped due to --disable_slow flag.",
        )
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(slow_skip)


@pytest.fixture(autouse=True)
def start_with_cairo():
    """Undo a renderer switch left over from an earlier test.

    Setting the renderer also swaps the base classes of many mobjects, and leaving a
    tempconfig does not swap them back.
    """
    manimvtk.config.renderer = "cairo"


@pytest.fixture(autouse=True)
def temp_media_dir(tmpdir, monkeypatch, request):
    if isinstance(request.node, pytest.DoctestItem):
        monkeypatch.chdir(tmpdir)
        yield tmpdir
    else:
        with manimvtk.tempconfig({"media_dir": str(tmpdir)}):
            assert manimvtk.config.media_dir == str(tmpdir)
            yield tmpdir


@pytest.fixture
def manim_caplog(caplog):
    logger = logging.getLogger("manimvtk")
    logger.propagate = True
    caplog.set_level(logging.INFO, logger="manimvtk")
    yield caplog
    logger.propagate = False


@pytest.fixture
def config():
    saved = manimvtk.config.copy()
    manimvtk.config.renderer = "cairo"
    # we need to return the actual config so that tests
    # using tempconfig pass
    yield manimvtk.config
    manimvtk.config.update(saved)


@pytest.fixture
def dry_run(config):
    config.dry_run = True


@pytest.fixture(scope="session")
def python_version():
    # use the same python executable as it is running currently
    # rather than randomly calling using python or python3, which
    # may create problems.
    return sys.executable


@pytest.fixture
def reset_cfg_file():
    cfgfilepath = Path(__file__).parent / "test_cli" / "manimvtk.cfg"
    original = cfgfilepath.read_text()
    yield
    cfgfilepath.write_text(original)


@pytest.fixture
def using_opengl_renderer(config):
    """Standard fixture for running with opengl that makes tests use a standard_config.cfg with a temp dir."""
    config.renderer = "opengl"
    yield
    # as a special case needed to manually revert back to cairo
    # due to side effects of setting the renderer
    config.renderer = "cairo"
