#!/usr/bin/env python
"""Refuse changes that weaken what ManimVTK promises.

Compares tests/spec with another git revision:

    python scripts/spec_ratchet.py origin/main

Exit code 1 means a promise, check or sabotage was removed or weakened. Exit code 2 means
the judges were edited in a way this script cannot rate, so a person has to approve it.
Pass --approved once they have.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent
SPEC = "tests/spec"
# Files that decide the verdict. New files are fine; edits need a person's approval.
JUDGES = [SPEC, "scripts/spec_ratchet.py", "scripts/spec_proof.py", "tests/conftest.py"]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def checks(source: str) -> set[str]:
    return set(re.findall(r"^def (test_\w+)", source, re.MULTILINE))


def compare_promises(old: dict, new: dict) -> list[str]:
    problems = []
    lost = set(old.pop("sabotage", {}).get("must_catch", [])) - set(
        new.pop("sabotage", {}).get("must_catch", [])
    )
    problems += [
        f"sabotage no longer has to be caught: {name}" for name in sorted(lost)
    ]
    for name, before in old.items():
        after = new.get(name)
        if after is None:
            problems.append(f"{name} was removed")
            continue
        if after["promise"] != before["promise"]:
            problems.append(f"{name} was reworded")
        for check in sorted(set(after["known_broken"]) - set(before["known_broken"])):
            problems.append(f"{name} got worse: {check} is newly listed as broken")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="revision to compare with, such as origin/main")
    parser.add_argument("--approved", action="store_true")
    args = parser.parse_args()

    base = git("merge-base", args.base, "HEAD").strip()
    old_files = git("ls-tree", "-r", "--name-only", base, SPEC).split()
    if f"{SPEC}/promises.toml" not in old_files:
        print("The base has no promises yet, so there is nothing to compare.")
        return 0

    weakened = compare_promises(
        tomllib.loads(git("show", f"{base}:{SPEC}/promises.toml")),
        tomllib.loads((ROOT / SPEC / "promises.toml").read_text()),
    )
    now = set()
    for path in (ROOT / SPEC).glob("test_*.py"):
        now |= checks(path.read_text())
    for path in old_files:
        if Path(path).name.startswith("test_"):
            gone = checks(git("show", f"{base}:{path}")) - now
            weakened += [f"check removed: {name}" for name in sorted(gone)]

    edited = git(
        "diff", "--name-only", "--diff-filter=MDR", base, "--", *JUDGES
    ).split()
    edited = [path for path in edited if path != f"{SPEC}/promises.toml"]

    for problem in weakened:
        print(f"WEAKER  {problem}")
    for path in edited:
        print(f"EDITED  {path}")
    if args.approved:
        return 0
    if weakened:
        print("\nThis change weakens what ManimVTK promises.")
        return 1
    if edited:
        print("\nThe judges changed. A person has to approve this.")
        return 2
    print("No promise or check got weaker.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
