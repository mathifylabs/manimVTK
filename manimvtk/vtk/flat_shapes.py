"""Geometry of flat shapes: sampling, filling and coloring bezier outlines.

Everything here works on plain NumPy arrays. :mod:`.vtk_mobject_adapter` turns the results
into VTK data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pathops
from mapbox_earcut import triangulate_float64
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from collections.abc import Sequence

    from manimvtk.mobject.types.vectorized_mobject import VMobject

__all__ = [
    "LinearGradient",
    "build_tube",
    "sample_subpath",
    "split_at_colors",
    "triangulate_fill",
]

SAMPLES_PER_CURVE = 10
"""Number of straight segments that replace one curved bezier segment."""


def sample_subpath(curves: np.ndarray, keep_straight: bool = True) -> np.ndarray:
    """Replace cubic bezier curves by a polyline.

    Parameters
    ----------
    curves : np.ndarray
        Consecutive curves, with shape (N, 4, 3).
    keep_straight : bool
        Whether to represent straight curves by their end points alone.

    Returns
    -------
    np.ndarray
        The points of the polyline, with shape (M, 3) and without repeated neighbors.
    """
    t = np.linspace(0, 1, SAMPLES_PER_CURVE + 1)[1:, np.newaxis]
    parts = [curves[0, :1]]
    for start, handle1, handle2, end in curves:
        chord = end - start
        bend = np.cross(chord, [handle1 - start, handle2 - start])
        if keep_straight and np.abs(bend).max() <= 1e-6 * (chord @ chord):
            parts.append(end[np.newaxis])
        else:
            parts.append(
                (1 - t) ** 3 * start
                + 3 * (1 - t) ** 2 * t * handle1
                + 3 * (1 - t) * t**2 * handle2
                + t**3 * end
            )
    points = np.concatenate(parts)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return points[np.concatenate([[True], steps > 1e-9])]


def triangulate_fill(loops: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Fill closed outlines the way Manim does.

    Manim fills every spot with a nonzero winding number. Loops drawn in opposite
    directions make holes, and loops may cross themselves and each other.

    Parameters
    ----------
    loops : Sequence[np.ndarray]
        Polylines with shape (N, 3). Each one is closed implicitly. They should lie in
        a common plane.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Points with shape (P, 3) and triangles as indices with shape (T, 3).
    """
    nothing = np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    loops = [loop for loop in loops if len(loop) >= 3]
    if not loops:
        return nothing

    # Work in the plane of the shape, at a size that suits Skia's single precision.
    outline = np.concatenate(loops)
    center = outline.mean(axis=0)
    _, spread, axes = np.linalg.svd(outline - center, full_matrices=False)
    if spread[1] <= 1e-9 * max(spread[0], 1e-300):
        return nothing  # All points lie on one line.
    unit = 100 / np.abs((outline - center) @ axes[:2].T).max()
    to_plane = unit * axes[:2].T

    path = pathops.Path()
    pen = path.getPen()
    for loop in loops:
        corners = (loop - center) @ to_plane
        pen.moveTo(corners[0])
        for corner in corners[1:]:
            pen.lineTo(corner)
        pen.closePath()
    # Untangle the loops: afterwards none of them cross, and holes run clockwise.
    path.simplify(fix_winding=True)

    filled, holes = [], []
    for contour in path.contours:
        corners = np.array(list(contour.points), dtype=float)
        if np.allclose(corners[0], corners[-1]):
            corners = corners[:-1]
        if len(corners) >= 3:
            (holes if contour.clockwise else filled).append((contour.area, corners))
    if not filled:
        return nothing

    # Give each hole to the smallest filled contour around it.
    filled.sort(key=lambda item: item[0])
    groups = [[corners] for _, corners in filled]
    for _, hole in holes:
        for group in groups:
            if _is_inside(_spot_next_to_edge(hole), group[0]):
                group.append(hole)
                break

    points, triangles, count = [], [], 0
    for group in groups:
        corners = np.concatenate(group)
        ends = np.cumsum([len(loop) for loop in group]).astype(np.uint32)
        triangles.append(count + triangulate_float64(corners, ends).reshape(-1, 3))
        points.append(corners)
        count += len(corners)
    flat = np.concatenate(points)

    # Go back to 3D. Corners of the original outline return to exactly where they were.
    result = center + flat @ axes[:2] / unit
    distance, nearest = cKDTree((outline - center) @ to_plane).query(flat)
    known = distance < 1e-3
    result[known] = outline[nearest[known]]
    return result, np.concatenate(triangles).astype(int)


def _spot_next_to_edge(hole: np.ndarray) -> np.ndarray:
    """Return a spot just inside a clockwise loop."""
    edges = np.roll(hole, -1, axis=0) - hole
    longest = np.argmax(np.linalg.norm(edges, axis=1))
    along = edges[longest]
    inward = np.array([along[1], -along[0]]) / np.linalg.norm(along)
    return hole[longest] + along / 2 + 1e-4 * inward


def _is_inside(spot: np.ndarray, loop: np.ndarray) -> bool:
    """Whether a loop without crossings surrounds a spot."""
    a, b = loop, np.roll(loop, -1, axis=0)
    crossing = (a[:, 1] > spot[1]) != (b[:, 1] > spot[1])
    a, b = a[crossing], b[crossing]
    x = a[:, 0] + (spot[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(x > spot[0]) % 2)


class LinearGradient:
    """The colors of a shape, which Manim spreads evenly along a straight line.

    Parameters
    ----------
    mobj : VMobject
        The shape. Its sheen direction sets the direction of the gradient.
    rgbas : np.ndarray
        One or more colors with values from 0 to 1 and shape (N, 4).
    """

    def __init__(self, mobj: VMobject, rgbas: np.ndarray) -> None:
        self.rgbas = np.asarray(rgbas, dtype=float)
        self.stops = np.linspace(0, 1, len(self.rgbas))
        self.start = np.zeros(3)
        self.axis = np.zeros(3)
        if len(self.rgbas) > 1:
            start, end = mobj.get_gradient_start_and_end_points()
            self.start, self.axis = np.asarray(start), np.asarray(end) - start

    def positions(self, points: np.ndarray) -> np.ndarray:
        """Return how far along the gradient each point is, from 0 to 1."""
        length_squared = self.axis @ self.axis
        if length_squared == 0:
            return np.zeros(len(points))
        return (points - self.start) @ self.axis / length_squared

    def colors(self, points: np.ndarray) -> np.ndarray:
        """Return the color of each point as integers from 0 to 255, shape (N, 4)."""
        at = self.positions(points)
        channels = [np.interp(at, self.stops, channel) for channel in self.rgbas.T]
        return np.rint(255 * np.stack(channels, axis=1)).astype(np.uint8)


def split_at_colors(
    points: np.ndarray, triangles: np.ndarray, gradient: LinearGradient
) -> tuple[np.ndarray, np.ndarray]:
    """Cut triangles where a gradient of three or more colors changes direction.

    Viewers blend colors between the corners of a triangle, so each triangle may contain
    only one color transition.
    """
    for stop in gradient.stops[1:-1]:
        height = gradient.positions(points) - stop
        height[np.abs(height) < 1e-9] = 0
        new_points, new_triangles = [], []
        for triangle in triangles:
            h = height[triangle]
            if h.min() >= 0 or h.max() <= 0:
                new_triangles.append(triangle)
                continue
            # Walk around the triangle and collect the part on each side of the cut.
            sides: dict[int, list[int]] = {-1: [], 1: []}
            for i in range(3):
                a, b = triangle[i], triangle[(i + 1) % 3]
                for side, part in sides.items():
                    if side * height[a] >= 0:
                        part.append(a)
                if height[a] * height[b] < 0:
                    share = height[a] / (height[a] - height[b])
                    cut = len(points) + len(new_points)
                    new_points.append(points[a] + share * (points[b] - points[a]))
                    sides[-1].append(cut)
                    sides[1].append(cut)
            for part in sides.values():
                new_triangles += [
                    [part[0], part[i], part[i + 1]] for i in range(1, len(part) - 1)
                ]
        if new_points:
            points = np.concatenate([points, new_points])
        triangles = np.array(new_triangles, dtype=int).reshape(-1, 3)
    return points, triangles


def build_tube(
    points: np.ndarray, radius: float, sides: int = 12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a solid tube around a polyline, with sharp corners.

    vtkTubeFilter is not used because it makes tubes thinner at corners.

    Parameters
    ----------
    points : np.ndarray
        The polyline, with shape (N, 3) and without repeated neighbors. It is closed if
        the first and last points coincide.
    radius : float
        Radius of the tube.
    sides : int
        Number of flat sides around the tube.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Points with shape (P, 3), triangles as indices with shape (T, 3), and for each
        point the spot on the polyline that it surrounds.
    """
    closed = len(points) > 3 and np.allclose(points[0], points[-1], atol=1e-6)
    steps = np.diff(points, axis=0)
    directions = steps / np.linalg.norm(steps, axis=1)[:, np.newaxis]

    # A corner that nearly turns back would stick out very far. End the tube there.
    turns = np.einsum("ij,ij->i", directions[:-1], directions[1:])
    breaks = (np.flatnonzero(turns < -0.9) + 1).tolist()
    if closed and not breaks and directions[-1] @ directions[0] >= -0.9:
        return _tube_piece(points[:-1], directions, radius, sides, closed=True)

    vertices, triangles, centers, count = [], [], [], 0
    bounds = [0, *breaks, len(points) - 1]
    for start, stop in zip(bounds, bounds[1:]):
        piece = _tube_piece(
            points[start : stop + 1],
            directions[start:stop],
            radius,
            sides,
            closed=False,
        )
        vertices.append(piece[0])
        triangles.append(piece[1] + count)
        centers.append(piece[2])
        count += len(piece[0])
    return np.concatenate(vertices), np.concatenate(triangles), np.concatenate(centers)


def _tube_piece(
    points: np.ndarray, directions: np.ndarray, radius: float, sides: int, closed: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build one tube without very sharp turns. See :func:`build_tube`."""
    # A ring of points around the first direction.
    along = directions[-1] if closed else directions[0]
    across = np.array([0.0, 0.0, 1.0]) if abs(along[2]) < 0.9 else np.array([1.0, 0, 0])
    across = across - (across @ along) * along
    across /= np.linalg.norm(across)
    angles = 2 * np.pi * np.arange(sides) / sides
    ring = radius * (
        np.outer(np.cos(angles), across)
        + np.outer(np.sin(angles), np.cross(along, across))
    )

    rings = []
    for i in range(len(points)):
        if closed or 0 < i < len(points) - 1:
            before, after = directions[i - 1], directions[i]
            # Slide the ring along its tube onto the plane that halves the corner, then
            # flatten it against the next direction. Both tubes meet in that plane.
            middle = before + after
            joint = ring - np.outer(ring @ middle / (before @ middle), before)
            rings.append(joint)
            ring = joint - np.outer(joint @ after, after)
        else:
            rings.append(ring)
    vertices = (points[:, np.newaxis] + np.array(rings)).reshape(-1, 3)

    # In space, a ring can come back to the start turned. Join the closest corners.
    twist = 0
    if closed:
        before, middle = directions[-1], directions[-1] + directions[0]
        arriving = ring - np.outer(ring @ middle / (before @ middle), before)
        twist = int(np.argmin(np.linalg.norm(rings[0] - arriving[0], axis=1)))

    here = np.arange(sides)
    following = (here + 1) % sides
    triangles = []
    for i in range(len(points) if closed else len(points) - 1):
        last = closed and i == len(points) - 1
        a, shift = i * sides, twist if last else 0
        b = 0 if last else (i + 1) * sides
        low, high = a + here, a + following
        low_next, high_next = (
            b + (here + shift) % sides,
            b + (following + shift) % sides,
        )
        triangles.append(np.stack([low, high, high_next], axis=1))
        triangles.append(np.stack([low, high_next, low_next], axis=1))
    if not closed:
        fan = np.stack([np.zeros(sides - 2, int), here[1:-1], here[2:]], axis=1)
        triangles += [fan[:, ::-1], fan + (len(points) - 1) * sides]
    return vertices, np.concatenate(triangles), np.repeat(points, sides, axis=0)
