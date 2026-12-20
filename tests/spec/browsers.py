"""Real browsers for the checks of the web viewer.

They need Playwright and its browsers:

    pip install playwright && playwright install chromium firefox webkit
"""

from __future__ import annotations

import functools
import http.server
import io
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pytest
from PIL import Image

from .pictures import HEIGHT, WIDTH

try:
    from playwright.sync_api import sync_playwright
except ImportError:  # pragma: no cover
    sync_playwright = None

ENGINES = ["chromium", "firefox", "webkit"]  # Chrome and Edge, Firefox, Safari.

# Wide and high enough for the scene at its usual size and the controls below it.
DESKTOP = {"width": WIDTH, "height": HEIGHT + 80}


@dataclass
class Opened:
    """A page in a browser, and what went wrong while it loaded."""

    page: object
    errors: list = field(default_factory=list)
    network: list = field(default_factory=list)

    def state(self) -> dict:
        return self.page.evaluate(
            """() => {
                const v = window.manimvtkViewer || {};
                const shown = (id) => !document.getElementById(id).hidden;
                return {
                    ready: !!v.ready, error: v.error || null,
                    frame: v.ready ? v.frame() : null, frameCount: v.frameCount,
                    frameRate: v.frameRate, duration: v.duration,
                    playing: v.ready ? v.isPlaying() : null,
                    following: v.ready ? v.isFollowingCamera() : null,
                    loading: shown('loading'), message: shown('message'),
                    text: document.getElementById('message-text').textContent,
                    stage: shown('stage'), controls: shown('controls'),
                };
            }"""
        )

    def call(self, what: str):
        """Call a function of the viewer and wait until the picture is drawn."""
        self.page.evaluate(f"window.manimvtkViewer.{what}")
        self.settle()

    def settle(self) -> None:
        self.page.evaluate(
            "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
        )

    def picture(self) -> np.ndarray:
        """What the scene looks like, at the size of the other pictures."""
        self.settle()
        shot = self.page.locator("#view").screenshot()
        image = Image.open(io.BytesIO(shot)).convert("RGB")
        return np.array(image.resize((WIDTH, HEIGHT), Image.LANCZOS))

    def drag(self, dx: float, dy: float) -> None:
        """Drag across the middle of the scene with the mouse."""
        box = self.page.locator("#view").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x + dx, y + dy, steps=8)
        self.page.mouse.up()
        self.settle()


class Browsers:
    """Starts each browser once."""

    def __init__(self):
        self._playwright = sync_playwright().start()
        self._running = {}

    def get(self, engine: str):
        if engine not in self._running:
            self._running[engine] = getattr(self._playwright, engine).launch()
        return self._running[engine]

    @property
    def devices(self):
        return self._playwright.devices

    @contextmanager
    def open(self, engine, address, wait=True, before=None, **options):
        """Open a page without the internet. ``before`` runs before its scripts."""
        options.setdefault("viewport", DESKTOP)
        context = self.get(engine).new_context(**options)
        page = context.new_page()
        opened = Opened(page)
        page.on("pageerror", lambda error: opened.errors.append(str(error)))
        page.on(
            "console",
            lambda message: (
                opened.errors.append(message.text) if message.type == "error" else None
            ),
        )

        def offline(route):
            url = route.request.url
            if url.startswith(("file:", "http://127.0.0.1", "data:", "blob:")):
                route.continue_()
            else:
                opened.network.append(url)
                route.abort()

        context.route("**/*", offline)
        if before:
            page.add_init_script(before)
        # The button lies over the scene, and would be part of every picture.
        page.add_init_script(
            "addEventListener('DOMContentLoaded', () => document.head.append("
            "Object.assign(document.createElement('style'),"
            "{textContent: '#reset{opacity:0}'})))"
        )
        try:
            page.goto(address)
            if wait:
                page.wait_for_function("window.manimvtkViewer", timeout=30000)
                opened.settle()
            yield opened
        finally:
            context.close()

    def close(self):
        for browser in self._running.values():
            browser.close()
        self._playwright.stop()


def without_browsers(reason: str) -> None:
    """Skip, or fail where a verdict is expected."""
    if os.environ.get("MANIMVTK_REFEREE"):
        pytest.fail(f"the referee has to judge the web viewer, but {reason}")
    pytest.skip(reason)


def start_browsers() -> Browsers:
    """Start every browser, to find out early if one is missing."""
    if sync_playwright is None:
        without_browsers("Playwright is not installed")
    running = Browsers()
    try:
        for engine in ENGINES:
            running.get(engine)
    except Exception as error:
        running.close()
        without_browsers(
            f"a browser is missing (playwright install {' '.join(ENGINES)}): {error}"
        )
    return running


@contextmanager
def served(folder):
    """A local web server for a folder. Yields its address."""
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(folder)
    )
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join()
