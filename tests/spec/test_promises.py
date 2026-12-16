"""Keeps promises.toml and the checks consistent with each other."""

from __future__ import annotations

from .conftest import PROMISES


def test_every_promise_has_a_check(request):
    checks: dict[str, set[str]] = {name: set() for name in PROMISES}
    for item in request.session.items:
        marker = item.get_closest_marker("promise")
        if marker:
            checks[marker.args[0]].add(item.name)
    if request.config.option.keyword or len(request.session.items) < 5:
        return  # Only some checks were selected, so there is nothing to compare.
    for name, promise in PROMISES.items():
        assert checks[name], f"{name} has no check"
        unknown = set(promise["known_broken"]) - checks[name]
        assert not unknown, f"{name} lists checks that do not exist: {unknown}"
