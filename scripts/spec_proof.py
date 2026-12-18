#!/usr/bin/env python
"""Write the proof page: what is promised, what holds, and what it looks like.

    python scripts/spec_proof.py --out referee-out
    python scripts/spec_proof.py --out referee-out --before old/proof.json

Writes proof.html for people, proof.md for diffs and proof.json for a later --before. Exits with 1 if a check
did something unexpected or a sabotage that must be caught was missed.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROMISES = tomllib.loads((ROOT / "tests/spec/promises.toml").read_text())
MUST_CATCH = PROMISES.pop("sabotage")["must_catch"]


def judge(*options: str) -> list[dict]:
    """Run the checks in a fresh process and return what each one said."""
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder) / "results.json"
        command = [sys.executable, "-m", "pytest", "tests/spec", "--no-cov", "-q"]
        command += [
            "-n0",
            "--dist=no",
            "-p",
            "no:cacheprovider",
            "--results",
            str(results),
        ]
        run = subprocess.run(
            [*command, *options], cwd=ROOT, capture_output=True, text=True
        )
        if not results.exists() or not (found := json.loads(results.read_text())):
            raise SystemExit(f"The checks did not run:\n{run.stdout}\n{run.stderr}")
        return found


def broken(results: list[dict]) -> set[str]:
    return {r["check"] for r in results if not r["held"]}


def measure_sabotage(clean: dict[str, list[dict]]) -> dict[str, dict[str, bool]]:
    """Which corruptions are noticed, by a check that passes without them."""
    from tests.spec.sabotage import NAMES

    jobs = [(exporter, name) for exporter in clean for name in NAMES]

    def noticed(job):
        exporter, name = job
        # The first check that fails is enough.
        damaged = judge("--exporter", exporter, "--sabotage", name, "-x")
        return bool(broken(damaged) - broken(clean[exporter]))

    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        answers = dict(zip(jobs, pool.map(noticed, jobs)))
    return {e: {n: answers[e, n] for n in NAMES} for e in clean}


def take_pictures() -> dict[str, dict[str, str]]:
    from PIL import Image

    from manimvtk import tempconfig
    from manimvtk.vtk.vtk_exporter import VTKExporter
    from tests.spec import oracles
    from tests.spec.browsers import start_browsers
    from tests.spec.pictures import (
        ANIMATIONS,
        HEIGHT,
        SCENES,
        SHAPES,
        SURFACES,
        WIDTH,
        animate_like_a_user,
        export_like_a_user,
        last_frame,
        photograph,
    )

    def encode(pixels):
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, "PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    pictures = {}
    with tempfile.TemporaryDirectory() as folder:
        exporter = VTKExporter(folder, "proof")

        def export(mobject, name, outlines):
            with tempconfig({"vtk_outlines": outlines}):
                return exporter.export_mobject(mobject, name)

        for name, make in {**SHAPES, **SURFACES}.items():
            # Most viewers draw every line one pixel wide, so show the lines that way.
            drawn, lines = photograph(export, make, "lines", thick=False)
            pictures[name] = {"manim": encode(drawn), "export": encode(lines)}
            if name in SHAPES:
                _, tubes = photograph(export, make, "tubes")
                pictures[name]["tubes"] = encode(tubes)
        for name, scene_class in SCENES.items():
            scene, entry = export_like_a_user(scene_class, folder)
            opened = oracles.scene_picture(oracles.open_scene(entry), WIDTH, HEIGHT)
            title = re.sub(r"(?<=.)([A-Z])", r" \1", name).lower()
            pictures[f"scene: {title}"] = {
                "manim": encode(last_frame(scene)),
                "export": encode(opened),
            }
        try:
            running = start_browsers()
        except BaseException:  # No browsers here: the checks say so themselves.
            running = None
        for name, scene_class in SCENES.items() if running else []:
            scene, entry = export_like_a_user(scene_class, folder)
            page = entry.parent / f"{name}_viewer.html"
            title = re.sub(r"(?<=.)([A-Z])", r" \\1", name).lower()
            with running.open("chromium", page.as_uri()) as opened:
                in_browser = opened.picture() if opened.state()["ready"] else None
            if in_browser is not None:
                pictures[f"web page: {title}"] = {
                    "manim": encode(last_frame(scene)),
                    "export": encode(in_browser),
                }
        if running:
            running.close()
        for name, scene_class in ANIMATIONS.items():
            video, entry = animate_like_a_user(scene_class, folder)
            filmed = oracles.video_frames(video)
            for share in (0.4, 0.8):
                index = int(share * len(filmed))
                try:
                    frame = oracles.open_animation(entry).frame(index)
                    shown = oracles.scene_picture(frame, WIDTH, HEIGHT)
                except (AssertionError, IndexError):
                    shown = 0 * filmed[index]  # There is no such frame.
                pictures[f"animation: {name.lower()}, frame {index + 1}"] = {
                    "manim": encode(filmed[index]),
                    "export": encode(shown),
                }
    return pictures


STYLE = """
:root{color-scheme:light dark;--line:#8884;--good:#1a7f37;--bad:#cf222e}
@media(prefers-color-scheme:dark){:root{--good:#3fb950;--bad:#f85149}}
body{font:16px/1.5 system-ui,sans-serif;max-width:64rem;margin:2rem auto;padding:0 1rem}
h1,h2{line-height:1.2}h2{margin-top:2.5rem}
table{border-collapse:collapse;width:100%}
td,th{padding:.5rem .6rem;border-bottom:1px solid var(--line);text-align:left;
vertical-align:top}
.good{color:var(--good);font-weight:600}.bad{color:var(--bad);font-weight:600}
small{opacity:.75;display:block}.row{display:flex;gap:1rem;flex-wrap:wrap}
figure{margin:0;flex:1 1 13rem}img{width:100%;border-radius:6px;display:block}
.scroll{overflow-x:auto}
"""


def mark(ok: bool, yes: str, no: str) -> str:
    return f'<span class="{"good" if ok else "bad"}">{yes if ok else no}</span>'


def page(now: dict, before: dict | None) -> str:
    def status(data, name):
        mine = [r for r in data["checks"] if r["promise"] == name]
        return sum(r["held"] for r in mine), len(mine)

    def kept(data):
        return sum(h == n for h, n in (status(data, p) for p in PROMISES))

    surprises = [r for r in now["checks"] if not r["expected"]]
    caught = now["sabotage"]["library"]
    parts = [
        "<h1>ManimVTK proof</h1>",
        f"<p><b>{kept(now)} of {len(PROMISES)} promises kept.</b> "
        f"{sum(caught.values())} of {len(caught)} sabotages noticed.",
    ]
    if before:
        parts.append(
            f" Before this change: {kept(before)} kept, "
            f"{sum(before['sabotage']['library'].values())} noticed."
        )
    parts.append("</p><p>")
    parts.append(
        mark(not surprises, "Nothing got worse.", f"{len(surprises)} surprises:")
    )
    parts += [f"<small>{html.escape(r['check'])}</small>" for r in surprises]
    parts.append('</p><h2>Promises</h2><div class="scroll"><table>')
    parts.append("<tr><th>Promise</th>" + ("<th>Before</th>" if before else ""))
    parts.append("<th>Now</th></tr>")
    for name, promise in PROMISES.items():
        cells = ""
        for data in filter(None, [before, now]):
            held, total = status(data, name)
            cells += f"<td>{mark(held == total, 'Kept', 'Broken')}"
            cells += f"<small>{held} of {total} checks hold</small></td>"
        parts.append(
            f"<tr><td><b>{html.escape(promise['title'])}</b> <small>{name}: "
            f"{html.escape(promise['promise'])}</small></td>{cells}</tr>"
        )
    parts.append("</table></div><h2>Pictures</h2>")
    parts.append(
        "<p>The exported file should look like what Manim draws. "
        "Most viewers draw lines one pixel wide, whatever their thickness.</p>"
    )
    for name, pair in now["pictures"].items():
        shots = [("Manim", pair["manim"])]
        if before and name in before["pictures"]:
            shots.append(("Export before", before["pictures"][name]["export"]))
        shots.append(("Export now" if before else "Export", pair["export"]))
        if "tubes" in pair:
            shots.append(("Export now, outlines as tubes", pair["tubes"]))
        parts.append(f'<h3>{html.escape(name.capitalize())}</h3><div class="row">')
        parts += [
            f'<figure><img alt="{label}: {html.escape(name)}" '
            f'src="data:image/png;base64,{data}"><figcaption>{label}</figcaption>'
            "</figure>"
            for label, data in shots
        ]
        parts.append("</div>")
    parts.append(
        "<h2>Can the checks be trusted?</h2><p>Each row corrupts the export on purpose. "
        "The first column uses today's exporter. A check that already fails cannot "
        "notice new damage, so fixing bugs raises this score. The second column uses a "
        "correct reference exporter and shows what the checks can notice at best.</p>"
        '<div class="scroll"><table><tr><th>Sabotage</th><th>Today</th>'
        "<th>Once everything works</th></tr>"
    )
    for name, ok in caught.items():
        ideal = now["sabotage"]["reference"][name]
        parts.append(
            f"<tr><td>{html.escape(name)}</td><td>{mark(ok, 'Noticed', 'Missed')}</td>"
            f"<td>{mark(ideal, 'Noticed', 'Missed')}</td></tr>"
        )
    parts.append("</table></div>")
    return (
        '<!DOCTYPE html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f"<title>ManimVTK proof</title><style>{STYLE}</style>{''.join(parts)}</html>"
    )


def summary(now: dict) -> str:
    """The proof as plain text, so that a diff shows what changed."""
    lines = ["# ManimVTK proof", "", "## Promises", ""]
    for name, promise in PROMISES.items():
        mine = [r for r in now["checks"] if r["promise"] == name]
        kept = all(r["held"] for r in mine)
        lines.append(f"- [{'x' if kept else ' '}] {name} {promise['title']}")
        lines += [
            f"  - {'holds' if r['held'] else 'FAILS'}: {r['check']}"
            for r in sorted(mine, key=lambda r: r["check"])
        ]
    lines += ["", "## Sabotages noticed", ""]
    for name, ok in now["sabotage"]["library"].items():
        lines.append(f"- [{'x' if ok else ' '}] {name}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "referee-out")
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()

    clean = {name: judge("--exporter", name) for name in ("library", "reference")}
    proof = {
        "checks": clean["library"],
        "sabotage": measure_sabotage(clean),
        "pictures": take_pictures(),
    }
    before = json.loads(args.before.read_text()) if args.before else None
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "proof.json").write_text(json.dumps(proof))
    (args.out / "proof.md").write_text(summary(proof))
    (args.out / "proof.html").write_text(page(proof, before))

    problems = [
        f"unexpected: {r['check']}" for r in proof["checks"] if not r["expected"]
    ]
    problems += [
        f"the reference fails: {c}" for c in sorted(broken(clean["reference"]))
    ]
    caught = proof["sabotage"]["library"]
    problems += [f"missed sabotage: {n}" for n in MUST_CATCH if not caught.get(n)]
    for exporter, found in proof["sabotage"].items():
        missed = [name for name, ok in found.items() if not ok]
        print(
            f"{exporter}: {len(found) - len(missed)} of {len(found)} sabotages noticed"
        )
        if missed:
            print("  missed: " + ", ".join(missed))
    print(*problems, f"Proof page: {args.out / 'proof.html'}", sep="\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
