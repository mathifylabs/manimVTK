"""Export every example scene and build a page that shows them all.

    python scripts/gallery.py                  # everything, into gallery-out/
    python scripts/gallery.py --only Swarm Hill
    python scripts/gallery.py --before old/gallery.json   # also show earlier numbers

For each scene of ``example_scenes/gallery.py`` this makes Manim's video in a small size,
to see what the scene should look like, and exports every frame of the same small video
with ``--vtk-only --vtk-time-series``, 60 frames for each second. The page lists how long
each export took and how large it is. ``gallery.json`` holds the same numbers.

With ``scripts/referee.sh python scripts/gallery.py --out /out/gallery`` it runs in the
referee image, which has LaTeX, and the page lands in ``referee-out/gallery``.
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "example_scenes" / "gallery.py"
TOO_BIG_MB = 25
"""A page above this size is slow to open and awkward to send."""


def listed_scenes() -> list[dict]:
    """The scenes of the gallery in the order of the file, with group and purpose."""
    found = []
    for node in ast.parse(SCENES.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.ClassDef):
            continue
        group = next(
            (
                item.value.value
                for item in node.body
                if isinstance(item, ast.Assign)
                and getattr(item.targets[0], "id", "") == "group"
            ),
            None,
        )
        if group:
            purpose = " ".join((ast.get_docstring(node) or "").split())
            found.append({"name": node.name, "group": group, "purpose": purpose})
    return found


def render(name: str, media: Path, *flags: str) -> tuple[float, int, str]:
    """Run ``manimvtk render`` on a scene. Returns seconds, exit code and output."""
    shutil.rmtree(media, ignore_errors=True)
    command = [sys.executable, "-m", "manimvtk", "render", str(SCENES), name]
    command += ["--media_dir", str(media), "--disable_caching", *flags]
    start = time.perf_counter()
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    return time.perf_counter() - start, done.returncode, done.stdout + done.stderr


def megabytes(paths) -> float:
    return round(sum(p.stat().st_size for p in paths if p.is_file()) / 1e6, 2)


def notes_in(output: str) -> list[str]:
    """Warnings of the export, each once, without the layout of the log."""
    text = re.sub(r"\S+\.py:\d+|\[\d\d/\d\d/\d\d \d\d:\d\d:\d\d\]", " ", output)
    text = re.sub(r"\s+", " ", text)
    found = re.findall(r"WARNING\s+(.*?)(?=\s(?:INFO|WARNING|ERROR|DEBUG)\s|$)", text)
    return sorted({note.strip() for note in found if note.strip()})


def last_error(output: str) -> str:
    lines = [
        line.strip(" │|") for line in output.splitlines() if line.strip(" │|╭╰─╮╯")
    ]
    errors = [line for line in lines if re.match(r"^\w*(Error|Exception)\b", line)]
    return (errors or lines or ["failed without a message"])[-1][:300]


def measure(scene: dict, out: Path) -> dict:
    """Make the video and the export of one scene and collect its numbers."""
    name = scene["name"]
    folder = out / name
    work = out / "_work" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    result = {**scene, "ok": False}

    # Small pictures, but as many each second as the export has frames, so that the
    # two can be compared frame by frame.
    seconds, code, output = render(name, work / "video", "-ql", "--fps", "60")
    result["video_seconds"] = round(seconds, 2)
    if code != 0:
        result["error"] = "Manim could not render it: " + last_error(output)
        return result
    made = sorted((work / "video").rglob(f"{name}*.mp4")) or sorted(
        (work / "video").rglob(f"{name}*.png")
    )
    made = [path for path in made if "partial_movie_files" not in path.parts]
    if made:
        result["reference"] = f"{name}/reference{made[0].suffix}"
        shutil.copy(made[0], out / result["reference"])

    # The same size of picture as the video. Manim paints the points of a point cloud
    # as a number of pixels, so their size in the scene depends on it. Nothing else in
    # an export does.
    seconds, code, output = render(
        name, work / "export", "-ql", "--fps", "60", "--vtk-only", "--vtk-time-series"
    )
    result["export_seconds"] = round(seconds, 2)
    result["notes"] = notes_in(output)
    exported = work / "export" / "vtk" / name
    if code != 0 or not (exported / "animation.json").exists():
        result["error"] = "The export failed: " + last_error(output)
        return result
    shutil.copytree(exported, folder / "export")
    exported = folder / "export"

    animation = json.loads((exported / "animation.json").read_text())
    shapes = sorted(exported.rglob("*.vtp"))
    points = {
        path.relative_to(exported).as_posix(): sum(
            int(n)
            for n in re.findall(rb'NumberOfPoints="(\d+)"', path.read_bytes()[:2000])
        )
        for path in shapes
    }
    page = exported / f"{name}_viewer.html"
    result |= {
        "ok": True,
        "page": f"{name}/export/{page.name}" if page.exists() else None,
        "page_mb": megabytes([page]) if page.exists() else None,
        "files_mb": megabytes(p for p in exported.rglob("*") if p != page),
        "frames": len(animation["frames"]),
        "frame_rate": animation["frameRate"],
        "seconds_long": round(animation.get("duration", 0), 2),
        "different_frames": len(animation["states"]),
        "shape_files": len(shapes),
        "most_points_in_a_frame": max(
            (
                sum(points.get(item["file"], 0) for item in state["objects"])
                for state in animation["states"]
            ),
            default=0,
        ),
        "points_stored": sum(points.values()),
    }
    return result


MOMENTS = (0.25, 0.6, 1.0)
"""Where in a scene the 3D page is compared with the video, as shares of its length."""
LOW_MATCH = 0.8


def silhouettes_match(first, second) -> float:
    """Share of what two pictures on black both show: 1 is the same, 0 is disjoint."""
    a, b = first.max(axis=2) > 40, second.max(axis=2) > 40
    either = (a | b).sum()
    return float((a & b).sum() / either) if either else 1.0


def look(results: list[dict], out: Path) -> None:
    """Put each 3D page next to Manim's video at a few moments, and say how well they match.

    Needs the packages playwright, av and pillow, and a Chromium for playwright.
    """
    import io

    import av
    import numpy as np
    from PIL import Image
    from playwright.sync_api import sync_playwright

    size = (480, 270)
    hide_button = (
        "addEventListener('DOMContentLoaded', () => document.head.append("
        "Object.assign(document.createElement('style'),"
        "{textContent: '#reset{opacity:0}'})))"
    )
    drawn = (
        "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"]
        )
        for result in results:
            if not (result["ok"] and result.get("page") and result.get("reference")):
                continue
            reference = out / result["reference"]
            if reference.suffix == ".png":
                rate = 1.0
                video = [np.array(Image.open(reference).convert("RGB"))]
            else:
                with av.open(str(reference)) as container:
                    rate = float(container.streams.video[0].average_rate)
                    video = [
                        f.to_ndarray(format="rgb24") for f in container.decode(video=0)
                    ]
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.add_init_script(hide_button)
            page.goto(
                (out / result["page"]).as_uri(), timeout=300000, wait_until="commit"
            )
            page.wait_for_function(
                "window.manimvtkViewer && window.manimvtkViewer.ready", timeout=300000
            )
            last = result["frames"] - 1
            pairs, matches = [], []
            for moment in MOMENTS:
                # Pick a frame of the video, and the frame of the export at that time.
                shown = round(moment * (len(video) - 1))
                frame = min(last, round(shown / rate * result["frame_rate"]))
                page.evaluate(f"window.manimvtkViewer.showFrame({frame})")
                page.evaluate(drawn)
                shot = Image.open(io.BytesIO(page.locator("#view").screenshot()))
                ours = np.array(shot.convert("RGB").resize(size, Image.LANCZOS))
                theirs = np.array(
                    Image.fromarray(video[shown]).resize(size, Image.LANCZOS)
                )
                matches.append(round(silhouettes_match(theirs, ours), 2))
                gap = np.full((size[1], 6, 3), 90, dtype=np.uint8)
                pairs.append(np.concatenate([theirs, gap, ours], axis=1))
            page.close()
            result["look"] = f"{result['name']}/look.png"
            result["match"] = min(matches)
            result["matches"] = matches
            Image.fromarray(np.concatenate(pairs, axis=0)).save(out / result["look"])
            print(f"{result['name']}: matches the video {matches}", flush=True)
        browser.close()


STYLE = """
:root { color-scheme: light dark; --line: #8884; --soft: #8882; --warn: #c0392b; }
body { font: 15px/1.5 system-ui, sans-serif; margin: 0 auto; padding: 24px; max-width: 1200px; }
h1 { margin: 0 0 4px; } h2 { margin: 40px 0 12px; border-bottom: 1px solid var(--line); }
p.lead { margin: 0 0 20px; opacity: .8; }
.wide { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--soft); text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { font-weight: 600; } td.warn, span.warn { color: var(--warn); font-weight: 600; }
td small { opacity: .65; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; }
.card { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }
.card video, .card img { width: 100%; aspect-ratio: 16 / 9; background: #000; display: block; object-fit: contain; }
.card .text { padding: 12px 14px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
.card h3 { margin: 0; font-size: 16px; } .card p { margin: 0; }
.card dl { display: grid; grid-template-columns: auto 1fr; gap: 2px 12px; margin: 0; font-variant-numeric: tabular-nums; }
.card dt { opacity: .7; } .card dd { margin: 0; text-align: right; }
.card .links { margin-top: auto; display: flex; gap: 8px; } .card a.open { flex: 1; padding: 8px; text-align: center; border: 1px solid var(--line); border-radius: 6px; text-decoration: none; font-weight: 600; }
.card .note { font-size: 13px; color: var(--warn); }
.missing { aspect-ratio: 16 / 9; display: grid; place-items: center; background: var(--soft); }
"""


def number(value, unit="", digits=1) -> str:
    if value is None:
        return "–"
    return (
        f"{value:,.{digits}f}{unit}" if isinstance(value, float) else f"{value:,}{unit}"
    )


def changed(now, before, unit="", digits=1) -> str:
    """A number, with the earlier one below it if there is one."""
    text = number(now, unit, digits)
    if before is None or before == now:
        return text
    return f"{text}<br><small>was {number(before, unit, digits)}</small>"


def low(result: dict) -> str:
    match = result.get("match")
    return ' class="warn"' if match is not None and match < LOW_MATCH else ""


def build_page(results: list[dict], before: dict[str, dict], made: str) -> str:
    rows, groups = [], {}
    for r in results:
        groups.setdefault(r["group"], []).append(r)
        old = before.get(r["name"], {})
        if not r["ok"]:
            rows.append(
                f'<tr><td><a href="#{r["name"]}">{r["name"]}</a></td>'
                f'<td colspan="8" class="warn" style="text-align:left">{html.escape(r.get("error", ""))}</td></tr>'
            )
            continue
        big = ' class="warn"' if (r["page_mb"] or 0) > TOO_BIG_MB else ""
        rows.append(
            f'<tr><td><a href="#{r["name"]}">{r["name"]}</a></td>'
            f"<td>{changed(r['export_seconds'], old.get('export_seconds'), ' s')}</td>"
            f"<td{big}>{changed(r['page_mb'], old.get('page_mb'), ' MB')}</td>"
            f"<td>{changed(r['files_mb'], old.get('files_mb'), ' MB')}</td>"
            f"<td>{number(r['frames'])}</td>"
            f"<td>{changed(r['shape_files'], old.get('shape_files'))}</td>"
            f"<td>{number(r['most_points_in_a_frame'])}</td>"
            f"<td>{changed(r['points_stored'], old.get('points_stored'))}</td>"
            f"<td{low(r)}>{changed(r.get('match'), old.get('match'), digits=2)}</td></tr>"
        )

    sections = []
    for group, members in groups.items():
        cards = []
        for r in members:
            reference = r.get("reference")
            if reference and reference.endswith(".mp4"):
                picture = f'<video src="{reference}" controls loop muted preload="metadata"></video>'
            elif reference:
                picture = f'<img src="{reference}" alt="What Manim draws">'
            else:
                picture = '<div class="missing">no video</div>'
            notes = "".join(
                f'<p class="note">{html.escape(note)}</p>'
                for note in r.get("notes", [])
            )
            if r["ok"]:
                big = ' class="warn"' if (r["page_mb"] or 0) > TOO_BIG_MB else ""
                facts = (
                    f"<dl><dt>Export took</dt><dd>{number(r['export_seconds'], ' s')}</dd>"
                    f"<dt>3D page</dt><dd><span{big}>{number(r['page_mb'], ' MB')}</span></dd>"
                    f"<dt>3D files</dt><dd>{number(r['files_mb'], ' MB')}</dd>"
                    f"<dt>Frames</dt><dd>{number(r['frames'])} in {number(r['seconds_long'], ' s')}</dd>"
                    f"<dt>Most points in a frame</dt><dd>{number(r['most_points_in_a_frame'])}</dd>"
                )
                if r.get("look"):
                    facts += (
                        f"<dt>Match with the video</dt><dd><span{low(r)}>"
                        f"{number(r['match'], digits=2)}</span></dd>"
                    )
                facts += "</dl>"
                link = ""
                if r.get("look"):
                    link += f'<a class="open plain" href="{r["look"]}">Video next to 3D page</a>'
                if r["page"]:
                    link += f'<a class="open" href="{r["page"]}">Open the 3D page</a>'
            else:
                facts = f'<p class="note">{html.escape(r.get("error", ""))}</p>'
                link = ""
            cards.append(
                f'<div class="card" id="{r["name"]}">{picture}<div class="text">'
                f"<h3>{r['name']}</h3><p>{html.escape(r['purpose'])}</p>{facts}{notes}"
                f'<div class="links">{link}</div>'
                "</div></div>"
            )
        sections.append(
            f'<h2>{html.escape(group)}</h2><div class="cards">{"".join(cards)}</div>'
        )

    good = [r for r in results if r["ok"]]
    summary = (
        f"{len(good)} of {len(results)} scenes exported. "
        f"Together: {sum(r['export_seconds'] for r in good):,.0f} s to export, "
        f"{sum(r['page_mb'] or 0 for r in good):,.0f} MB of pages, "
        f"{sum(r['files_mb'] for r in good):,.0f} MB of 3D files."
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ManimVTK example gallery</title><style>{STYLE}</style></head><body>
<h1>ManimVTK example gallery</h1>
<p class="lead">{made}. {summary}<br>
Each video is what Manim draws, in a small size. Each 3D page is the export of every frame
of that video, 60 for each second, made with <code>--vtk-only --vtk-time-series</code>.
A page above {TOO_BIG_MB} MB is marked, because it is large to send. <b>Match</b> compares the
3D page with the video at three moments: 1 means that both show the same silhouette, and the
lowest of the three is listed. Below {LOW_MATCH} it is marked.</p>
<div class="wide"><table><thead><tr><th>Scene</th><th>Export took</th><th>3D page</th><th>3D files</th>
<th>Frames</th><th>Shape files</th><th>Most points in a frame</th><th>Points stored</th><th>Match</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
{"".join(sections)}
</body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "gallery-out")
    parser.add_argument("--only", nargs="+", metavar="SCENE", help="only these scenes")
    parser.add_argument("--before", type=Path, help="a gallery.json to compare with")
    parser.add_argument(
        "--look-only",
        action="store_true",
        help="keep the exports of the last run and only compare them with the videos",
    )
    parser.add_argument(
        "--no-look",
        action="store_true",
        help="do not open the 3D pages in a browser to compare them with the videos",
    )
    args = parser.parse_args()

    scenes = listed_scenes()
    if args.only:
        unknown = set(args.only) - {s["name"] for s in scenes}
        if unknown:
            parser.error(f"no such scene: {', '.join(sorted(unknown))}")
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "gallery.json"
    known = {}
    if record.exists():
        known = {r["name"]: r for r in json.loads(record.read_text())["scenes"]}

    for scene in scenes:
        if args.look_only or (args.only and scene["name"] not in args.only):
            continue
        result = known[scene["name"]] = measure(scene, args.out)
        state = (
            f"{result['export_seconds']} s, page {result['page_mb']} MB"
            if result["ok"]
            else result["error"]
        )
        print(f"{scene['name']}: {state}", flush=True)
    shutil.rmtree(args.out / "_work", ignore_errors=True)

    results = [known[s["name"]] for s in scenes if s["name"] in known]
    if not args.no_look:
        try:
            look(
                [r for r in results if not args.only or r["name"] in args.only],
                args.out,
            )
        except ImportError as error:
            print(f"Not comparing the pages with the videos: {error}")
    version = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    made = time.strftime("Made on %Y-%m-%d") + (f" from {version}" if version else "")
    before = {}
    if args.before:
        before = {r["name"]: r for r in json.loads(args.before.read_text())["scenes"]}
    record.write_text(json.dumps({"made": made, "scenes": results}, indent=1))
    (args.out / "index.html").write_text(
        build_page(results, before, made), encoding="utf-8"
    )
    print(f"Gallery: {args.out / 'index.html'}")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
