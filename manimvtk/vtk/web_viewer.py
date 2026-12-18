"""Write a web page that shows an export in the browser.

The page is built from the files in the ``viewer`` folder of this package. Their source
is in the ``viewer`` folder of the repository.
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

__all__ = ["write_viewer"]

_FILES = Path(__file__).parent / "viewer"


def _script_inside_page(script: str) -> str:
    """Keep JavaScript from ending its script element early.

    A backslash is put after the ``<``. JavaScript reads that as the same text.
    """
    return re.sub(r"<(/script|!--)", r"<\\\1", script, flags=re.IGNORECASE)


def _json_inside_page(text: str) -> str:
    """Keep JSON from ending its script element early. It still parses to the same."""
    return text.replace("<", "\\u003c")


def write_viewer(description: Path, title: str, embed: bool = True) -> Path:
    """Write ``<title>_viewer.html`` next to a ``scene.json`` or ``animation.json``.

    Parameters
    ----------
    description : Path
        The ``scene.json`` or ``animation.json`` of an export.
    title : str
        The name of the scene. It becomes the title and the file name of the page.
    embed : bool
        Whether to pack the scene into the page. Such a page works on its own, also when
        it is opened by double-click. Otherwise the page reads the files next to it,
        which needs a web server but suits long animations.

    Returns
    -------
    Path
        Path to the page.
    """
    description = Path(description)
    source = ""
    data = ""
    if embed:
        content = json.loads(description.read_text())
        states = content.get("states", [content])
        names = {item["file"] for state in states for item in state["objects"]}
        files = {
            name: base64.b64encode((description.parent / name).read_bytes()).decode()
            for name in sorted(names)
        }
        packed = json.dumps({"data": content, "files": files}, separators=(",", ":"))
        data = (
            '<script id="manimvtk-data" type="application/json">'
            f"{_json_inside_page(packed)}</script>"
        )
    else:
        source = f' data-source="{html.escape(description.name, quote=True)}"'

    script = (_FILES / "page.min.js").read_text(encoding="utf-8")
    page = (_FILES / "page.html").read_text(encoding="utf-8")
    # Fill the template in one pass, so that the scene and the script are never
    # searched for placeholders themselves.
    values = {
        "__SOURCE__": source,
        "__TITLE__": html.escape(title),
        "__DATA__": data,
        "__SCRIPT__": _script_inside_page(script),
    }
    pieces = re.split(f"({'|'.join(values)})", page)
    path = description.parent / f"{title}_viewer.html"
    path.write_text(
        "".join(values.get(piece, piece) for piece in pieces), encoding="utf-8"
    )
    return path
