"""Random surfaces for the checks. Hypothesis shrinks any failure to a simple example."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from hypothesis import strategies as st

from manimvtk import ManimColor, Surface


@dataclass(frozen=True)
class Sheet:
    """The graph of ``height * sin(wave_u * u) * cos(wave_v * v)`` over a rectangle."""

    u_range: tuple[float, float]
    v_range: tuple[float, float]
    resolution: tuple[int, int]
    height: float = 0.0
    wave_u: float = 1.0
    wave_v: float = 1.0

    def func(self, u, v):
        z = self.height * np.sin(self.wave_u * u) * np.cos(self.wave_v * v)
        return np.array([u, v, z])

    def build(self, **style) -> Surface:
        return Surface(
            self.func,
            u_range=self.u_range,
            v_range=self.v_range,
            resolution=self.resolution,
            **style,
        )

    def grid(self) -> np.ndarray:
        """The points the surface must pass through, straight from the formula."""
        us = np.linspace(*self.u_range, self.resolution[0] + 1)
        vs = np.linspace(*self.v_range, self.resolution[1] + 1)
        return np.array([[self.func(u, v) for v in vs] for u in us])


def number(low: float, high: float):
    return st.floats(low, high, allow_nan=False).map(lambda x: round(x, 2))


ranges = st.builds(lambda a, size: (a, a + size), number(-3, 1), number(0.5, 3))
resolutions = st.tuples(st.integers(1, 5), st.integers(1, 5))

flat_sheets = st.builds(Sheet, ranges, ranges, resolutions)
sheets = st.builds(
    Sheet,
    ranges,
    ranges,
    resolutions,
    height=number(-2, 2),
    wave_u=number(0.2, 2),
    wave_v=number(0.2, 2),
)
colors = st.tuples(*[st.integers(0, 255)] * 3).map(ManimColor.from_rgb)
