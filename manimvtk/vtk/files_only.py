"""Run a scene for its 3D files alone, without drawing it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from manimvtk.renderer.cairo_renderer import CairoRenderer

if TYPE_CHECKING:
    from collections.abc import Iterable

    from manimvtk.mobject.mobject import Mobject
    from manimvtk.scene.scene import Scene
    from manimvtk.typing import PixelArray

__all__ = ["FilesOnlyRenderer"]


class FilesOnlyRenderer(CairoRenderer):
    """A Cairo renderer that goes through every frame of a scene and draws none.

    The export reads the objects of the scene, not its pictures. This renderer keeps the
    timing of the Cairo renderer, so the export gets the same frames, and leaves out the
    drawing, which is most of the time for a 3D scene. Use it with ``config.dry_run``,
    because its frames are empty.
    """

    def update_frame(
        self,
        scene: Scene,
        mobjects: Iterable[Mobject] | None = None,
        include_submobjects: bool = True,
        ignore_skipping: bool = True,
        **kwargs: Any,
    ) -> None:
        """Do nothing: this is where the Cairo renderer draws."""

    def get_frame(self) -> PixelArray:
        """Return the empty picture, without the copy that a video would need."""
        return self.camera.pixel_array
