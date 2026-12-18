"""Describe how a scene is looked at, for viewers of exported files.

VTK files hold geometry only. The exporter writes the rest to a ``scene.json`` next to
them: the camera, the background and the role of each object.
"""

from __future__ import annotations

from hashlib import blake2b
from typing import TYPE_CHECKING, Any

import numpy as np

from manimvtk import config
from manimvtk.camera.camera import Camera
from manimvtk.camera.three_d_camera import ThreeDCamera
from manimvtk.utils.color import ManimColor
from manimvtk.utils.iterables import list_update

if TYPE_CHECKING:
    from manimvtk.mobject.mobject import Mobject
    from manimvtk.scene.scene import Scene

__all__ = [
    "describe_view",
    "fingerprint",
    "mobjects_in_drawing_order",
    "split_by_role",
]

VIEW_VERSION = 1
"""Version of the layout of ``scene.json``. Increase it for incompatible changes."""

WORLD = "world"
"""Role of objects that are part of the scene."""

SCREEN = "screen"
"""Role of objects that stay in place on the screen when the camera moves."""

BILLBOARD = "billboard"
"""Role of objects that move with the scene but always face the camera."""


def mobjects_in_drawing_order(scene: Scene) -> list[Mobject]:
    """Return every top-level mobject of a scene once, in the order Manim draws them."""
    # Foreground mobjects are in both lists.
    mobjects = list_update(scene.mobjects, scene.foreground_mobjects)
    return sorted(mobjects, key=lambda mobject: mobject.z_index)


def split_by_role(
    mobject: Mobject, camera: Any = None
) -> list[tuple[Mobject, dict[str, Any]]]:
    """Split a mobject into parts that each have a single role.

    Most mobjects come back whole. A group is split if, for example, only one of its
    members is pinned to the screen.

    Returns
    -------
    list[tuple[Mobject, dict[str, Any]]]
        The parts with their role: a ``space``, and for billboards the ``center`` that
        they turn around.
    """
    pinned = getattr(camera, "fixed_in_frame_mobjects", set())
    facing = getattr(camera, "fixed_orientation_mobjects", {})

    def role(member: Mobject) -> tuple[str, Any]:
        if member in pinned:
            return SCREEN, None
        if member in facing:
            return BILLBOARD, facing[member]
        return WORLD, None

    def split(member: Mobject) -> list[tuple[Mobject, tuple[str, Any]]]:
        family = member.family_members_with_points()
        if not family:
            return []
        first = role(family[0])
        if all(role(one) == first for one in family):
            return [(member, first)]
        parts = []
        if len(member.points) > 0:
            alone = member.copy()
            alone.submobjects = []
            parts.append((alone, role(member)))
        for submobject in member.submobjects:
            parts += split(submobject)
        return parts

    result = []
    for part, (space, center_function) in split(mobject):
        description: dict[str, Any] = {"space": space}
        if space == BILLBOARD:
            description["center"] = _numbers(center_function())
        result.append((part, description))
    return result


def fingerprint(mobject: Mobject) -> bytes:
    """Return a value that only equal-looking mobjects share.

    It covers everything that the export of a mobject depends on, and is much faster than
    converting the mobject.
    """
    digest = blake2b(config.vtk_outlines.encode(), digest_size=16)
    for member in mobject.get_family():
        digest.update(f"{type(member).__name__}{len(member.points)}".encode())
        digest.update(np.ascontiguousarray(member.points).tobytes())
        for name in _APPEARANCE:
            value = getattr(member, name, None)
            if value is not None:
                digest.update(name.encode() + np.asarray(value, dtype=float).tobytes())
    return digest.digest()


_APPEARANCE = (
    "rgbas",
    "fill_rgbas",
    "stroke_rgbas",
    "stroke_width",
    "background_stroke_rgbas",
    "background_stroke_width",
    "sheen_direction",
    "shade_in_3d",
)


def describe_view(camera: Any = None) -> dict[str, Any]:
    """Describe the background, the frame and the camera.

    Parameters
    ----------
    camera
        The camera of the scene. Without one, or with a camera of the OpenGL renderer,
        the description has Manim's default view.
    """
    if not isinstance(camera, Camera):
        camera = None
    background = ManimColor(
        camera.background_color if camera else config.background_color
    )
    center = np.array(camera.frame_center if camera else np.zeros(3), dtype=float)
    width = float(camera.frame_width if camera else config.frame_width)
    height = float(camera.frame_height if camera else config.frame_height)
    if isinstance(camera, ThreeDCamera):
        state = _describe_3d_camera(camera, center, width, height)
    else:
        state = {
            "projection": "parallel",
            "position": _numbers(center + [0, 0, 20]),
            "focalPoint": _numbers(center),
            "viewUp": [0.0, 1.0, 0.0],
            "viewAngle": 30.0,
            "parallelScale": height / 2,
            "windowCenter": [0.0, 0.0],
        }
    light = None
    if isinstance(camera, ThreeDCamera) and camera.should_apply_shading:
        light = {"position": _numbers(camera.light_source.points[0])}
    return {
        "background": _numbers(background.to_rgb()),
        "frame": [width, height],
        "camera": state,
        "screen": {"center": _numbers(center[:2])},
        "light": light,
    }


def _describe_3d_camera(
    camera: ThreeDCamera, center: np.ndarray, width: float, height: float
) -> dict[str, Any]:
    """Express :meth:`.ThreeDCamera.project_points` in the terms that VTK uses."""
    _, up, backward = camera.generate_rotation_matrix()
    distance, zoom = camera.get_focal_distance(), camera.get_zoom()
    return {
        "projection": "perspective",
        "position": _numbers(center + distance * backward),
        "focalPoint": _numbers(center),
        "viewUp": _numbers(up),
        "viewAngle": float(np.degrees(2 * np.arctan(height / 2 / (distance * zoom)))),
        "parallelScale": float(height / 2 / zoom),
        # Manim aims at the center of the frame, and then also moves the finished picture
        # by it. In VTK that is a shift of the window.
        "windowCenter": _numbers(2 * center[:2] / [width, height]),
    }


def _numbers(values: Any) -> list[float]:
    return [float(value) for value in values]
