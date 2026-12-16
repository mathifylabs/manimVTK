"""Random surfaces for the checks. Hypothesis shrinks any failure to a simple example."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from hypothesis import strategies as st

from manimvtk import PI, RIGHT, Circle, ManimColor, Square, Surface, VMobject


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


@dataclass(frozen=True)
class Piece:
    """A disc or a box, with an optional hole of the same form in its middle."""

    round: bool
    size: float
    hole: float  # Size of the hole as a share of the piece; 0 for none.
    hole_is_open: bool = True  # Manim fills a hole that is drawn in the same direction.

    def outline(self, size: float, reverse: bool):
        shape = Circle(size) if self.round else Square(2 * size)
        return shape.reverse_points() if reverse else shape

    @property
    def area(self) -> float:
        full = PI if self.round else 4
        open_share = self.hole**2 if self.hole_is_open else 0
        return full * self.size**2 * (1 - open_share)

    def covers(self, x, y) -> bool | None:
        """Whether a spot relative to the middle is filled. None if it is too close to call."""
        reach = np.hypot(x, y) if self.round else max(abs(x), abs(y))
        hole = self.hole * self.size
        if min(abs(reach - self.size), abs(reach - hole)) < 0.02:
            return None
        return reach < self.size and not (self.hole_is_open and reach < hole)


@dataclass(frozen=True)
class Plate:
    """Pieces in a row, three units apart, in one single VMobject."""

    pieces: tuple[Piece, ...]

    def build(self, **style) -> VMobject:
        plate = VMobject(**{"fill_opacity": 1, "stroke_width": 0, **style})
        for i, piece in enumerate(self.pieces):
            parts = [piece.outline(piece.size, False)]
            if piece.hole:
                inner = piece.outline(piece.hole * piece.size, piece.hole_is_open)
                parts.append(inner)
            for part in parts:
                plate.append_points(part.shift(3 * i * RIGHT).points)
        return plate

    @property
    def area(self) -> float:
        return sum(piece.area for piece in self.pieces)

    def spots(self):
        """Spots on and around each piece, and whether each one should be filled."""
        for i, piece in enumerate(self.pieces):
            for x, y in SPOTS * 1.2 * piece.size:
                wanted = piece.covers(x, y)
                if wanted is not None:
                    yield np.array([3 * i + x, y, 0]), wanted


SPOTS = np.random.default_rng(0).uniform(-1, 1, (25, 2))

pieces = st.builds(
    Piece,
    st.booleans(),
    number(0.3, 1.3),
    st.one_of(st.just(0.0), number(0.2, 0.8)),
    st.booleans(),
)
plates = st.builds(lambda p: Plate(tuple(p)), st.lists(pieces, min_size=1, max_size=3))
