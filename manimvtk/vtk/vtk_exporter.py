"""VTK Exporter - Export Manim scenes to VTK file formats.

This module provides functionality to export Manim scenes and mobjects
to various VTK file formats including:
- .vtp (VTK PolyData)
- .vtm (VTK MultiBlock)
- .pvd (ParaView Data - time series)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree

from manimvtk import config

from ._vtk import load_vtk_for_files
from .scene_view import (
    VIEW_VERSION,
    describe_view,
    fingerprint,
    mobjects_in_drawing_order,
    split_by_role,
)
from .vtk_mobject_adapter import (
    mobject_to_vtk_polydata,
    point_size_in_scene_units,
    reusing_shapes,
    seen_by,
)
from .web_viewer import write_viewer

if TYPE_CHECKING:
    from manimvtk.mobject.mobject import Mobject
    from manimvtk.scene.scene import Scene

__all__ = ["VTKExporter"]


def _get_vtk():
    """The parts of VTK that an export needs. Fails clearly if VTK is not installed."""
    return load_vtk_for_files()


def _remove_numbered(folder: Path, stem: str) -> None:
    """Remove ``<stem>_<number>.vtp`` files from a folder."""
    for path in folder.glob("*.vtp"):
        if re.fullmatch(rf"{re.escape(stem)}_\d+", path.stem):
            path.unlink()


def _write_xml(path: Path, root: ElementTree.Element) -> None:
    ElementTree.indent(root)
    ElementTree.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _write_vtm(path: Path, objects: list[dict[str, Any]], folder: str) -> None:
    """Write a .vtm file that lists existing .vtp files."""
    root = ElementTree.Element("VTKFile", type="vtkMultiBlockDataSet", version="1.0")
    blocks = ElementTree.SubElement(root, "vtkMultiBlockDataSet")
    for index, item in enumerate(objects):
        file = item["file"].removeprefix(f"{folder}/")
        ElementTree.SubElement(
            blocks, "DataSet", index=str(index), name=item["name"], file=file
        )
    _write_xml(path, root)


class VTKExporter:
    """Export Manim scenes and mobjects to VTK file formats.

    This exporter supports:
    - Static export: a .vtm file with one .vtp file per mobject, and a scene.json
    - Time series export: a .pvd file with every frame of the video, and an
      animation.json

    Parameters
    ----------
    output_dir : str | Path
        Directory where VTK files will be saved.
    scene_name : str
        Name of the scene (used for file naming).
    """

    def __init__(self, output_dir: str | Path, scene_name: str = "scene") -> None:
        self.output_dir = Path(output_dir)
        self.scene_name = scene_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.reset_time_series()

    def export_mobject(self, mobj: Mobject, filename: str | None = None) -> Path:
        """Export a single mobject to a .vtp file.

        Parameters
        ----------
        mobj : Mobject
            The mobject to export.
        filename : str, optional
            Output filename. If None, uses the mobject class name.

        Returns
        -------
        Path
            Path to the exported file.
        """
        vtk = _get_vtk()

        if filename is None:
            filename = f"{mobj.__class__.__name__}.vtp"

        if not filename.endswith(".vtp"):
            filename = f"{filename}.vtp"

        filepath = self.output_dir / filename

        polydata = mobject_to_vtk_polydata(mobj)

        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(str(filepath))
        writer.SetInputData(polydata)
        writer.Write()

        return filepath

    def export_scene(self, scene: Scene) -> Path:
        """Export the current state of a scene, with its camera.

        Parameters
        ----------
        scene : Scene
            The scene to export.

        Returns
        -------
        Path
            Path to the entry file. See :meth:`export_scene_static`.
        """
        return self.export_scene_static(
            mobjects_in_drawing_order(scene), camera=scene.renderer.camera
        )

    def export_scene_static(
        self,
        mobjects: list[Mobject],
        filename: str | Path | None = None,
        camera: Any = None,
    ) -> Path:
        """Export mobjects to a .vtm file and describe the view in ``scene.json``.

        The .vtm file is the entry file. It lists one .vtp file for each visible mobject,
        in order, and exists even if there are none. ``scene.json`` adds what VTK files
        cannot hold: the camera, the background, and which objects are pinned to the
        screen or always face the viewer.

        Files of an earlier export with the same name are replaced.

        Parameters
        ----------
        mobjects : list[Mobject]
            List of mobjects to export.
        filename : str, optional
            Name of the entry file. If None, uses ``<scene_name>_final.vtm``.
        camera : Camera, optional
            The camera of the scene. If None, uses Manim's default view.

        Returns
        -------
        Path
            Path to the entry file.
        """
        vtk = _get_vtk()

        stem = Path(filename or f"{self.scene_name}_final").name
        stem = stem.removesuffix(".vtm").removesuffix(".vtp")
        filepath = self.output_dir / f"{stem}.vtm"
        self._remove_old_export(stem)

        objects: list[dict[str, Any]] = []
        multiblock = vtk.vtkMultiBlockDataSet()
        for mobject in mobjects:
            for part, role in split_by_role(mobject, camera):
                with seen_by(camera):
                    polydata = mobject_to_vtk_polydata(part)
                if polydata.GetNumberOfPoints() == 0:
                    continue
                index, name = len(objects), mobject.__class__.__name__
                multiblock.SetBlock(index, polydata)
                multiblock.GetMetaData(index).Set(vtk.vtkCompositeDataSet.NAME(), name)
                # The writer below chooses this file name.
                file = f"{stem}/{stem}_{index}.vtp"
                objects.append({"file": file, "name": name, **role})

        writer = vtk.vtkXMLMultiBlockDataWriter()
        writer.SetFileName(str(filepath))
        writer.SetInputData(multiblock)
        writer.Write()

        view = {
            "version": VIEW_VERSION,
            "scene": self.scene_name,
            "file": filepath.name,
            **describe_view(camera),
            "objects": objects,
        }
        (self.output_dir / "scene.json").write_text(json.dumps(view, indent=2))
        return filepath

    def _remove_old_export(self, stem: str) -> None:
        """Remove the files of an earlier static export, and nothing else."""
        for old in (f"{stem}.vtm", f"{stem}.vtp"):
            (self.output_dir / old).unlink(missing_ok=True)
        folder = self.output_dir / stem
        if folder.is_dir():
            _remove_numbered(folder, stem)
            if not any(folder.iterdir()):
                folder.rmdir()

    def record(self, scene: Scene) -> None:
        """Export every frame of the video while a scene renders.

        Call this before rendering and :meth:`finish_recording` afterwards.
        """
        self.reset_time_series()
        frame_rate = config.frame_rate

        def add(count: int) -> None:
            mobjects = mobjects_in_drawing_order(scene)
            state = self._add_state(mobjects, scene.renderer.camera)
            for _ in range(count):
                self.frames.append((len(self.frames) / frame_rate, state))

        # Manim skips animations that it finds in its cache, and then has no frames.
        config.disable_caching = True
        scene.renderer.file_writer.frame_listeners.append(add)

    def finish_recording(self, scene: Scene) -> Path:
        """Write the list of recorded frames. A scene without any gets one frame."""
        if not self.frames:
            self.export_frame(
                mobjects_in_drawing_order(scene), 0.0, scene.renderer.camera
            )
        return self.write_pvd()

    def export_frame(
        self, mobjects: list[Mobject], time: float, camera: Any = None
    ) -> Path:
        """Add a frame to the animation.

        Objects that look the same as in an earlier frame are not stored again.

        Parameters
        ----------
        mobjects : list[Mobject]
            List of mobjects to export.
        time : float
            Time stamp for this frame.
        camera : Camera, optional
            The camera of the scene. If None, uses Manim's default view.

        Returns
        -------
        Path
            Path to the .vtm file that lists the objects of this frame.
        """
        state = self._add_state(mobjects, camera)
        self.frames.append((time, state))
        return self.output_dir / self._states[state]["file"]

    def _add_state(self, mobjects: list[Mobject], camera: Any) -> int:
        """Store what the scene looks like now, unless it is known. Return its index."""
        if not self._states:
            self._remove_old_animation()

        objects = []
        for mobject in mobjects:
            for part, role in split_by_role(mobject, camera):
                with seen_by(camera):
                    file = self._store_object(part)
                if file is not None:
                    name = mobject.__class__.__name__
                    objects.append({"file": file, "name": name, **role})
        state = {**describe_view(camera), "objects": objects}

        key = json.dumps(state)
        if key not in self._state_index:
            index = self._state_index[key] = len(self._states)
            folder = f"{self.scene_name}_frames"
            file = f"{folder}/{self.scene_name}_{index:05d}.vtm"
            self._states.append({"file": file, **state})
            _write_vtm(self.output_dir / file, objects, folder)
        return self._state_index[key]

    def _store_object(self, mobject: Mobject) -> str | None:
        """Write a mobject to a file of its own, unless an equal one exists."""
        from manimvtk.mobject.types.point_cloud_mobject import PMobject

        key: Any = fingerprint(mobject)
        clouds = [m for m in mobject.get_family() if isinstance(m, PMobject)]
        if clouds:
            # The points of a point cloud change size when the camera zooms.
            sizes = tuple(point_size_in_scene_units(m.stroke_width) for m in clouds)
            key = (key, sizes)
        if key not in self._object_files:
            with reusing_shapes(self._shapes):
                polydata = mobject_to_vtk_polydata(mobject)
            file = None
            if polydata.GetNumberOfPoints() > 0:
                number = sum(name is not None for name in self._object_files.values())
                file = f"{self.scene_name}_frames/objects/{number:06d}.vtp"
                path = self.output_dir / file
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = _get_vtk().vtkXMLPolyDataWriter()
                writer.SetFileName(str(path))
                writer.SetInputData(polydata)
                writer.Write()
            self._object_files[key] = file
        return self._object_files[key]

    def _remove_old_animation(self) -> None:
        """Remove the files of an earlier animation export, and nothing else."""
        # Older versions wrote one file for each frame.
        _remove_numbered(self.output_dir, self.scene_name)
        folder = self.output_dir / f"{self.scene_name}_frames"
        for path in [*folder.glob("*.vtm"), *folder.glob("objects/*.vtp")]:
            if re.fullmatch(rf"({re.escape(self.scene_name)}_)?\d+", path.stem):
                path.unlink()
        (folder / "objects").mkdir(parents=True, exist_ok=True)

    def write_pvd(self, filename: str | None = None) -> Path:
        """Write the list of frames: a .pvd file for ParaView, and ``animation.json``.

        The .pvd file references the .vtm file of every frame with its time, so that
        ParaView can play the animation. ``animation.json`` adds what VTK files cannot
        hold, such as the camera of every frame.

        Parameters
        ----------
        filename : str, optional
            Output filename. If None, uses scene_name.

        Returns
        -------
        Path
            Path to the exported .pvd file.
        """
        if filename is None:
            filename = f"{self.scene_name}.pvd"
        if not filename.endswith(".pvd"):
            filename = f"{filename}.pvd"
        filepath = self.output_dir / filename

        root = ElementTree.Element("VTKFile", type="Collection", version="0.1")
        collection = ElementTree.SubElement(root, "Collection")
        for time, state in self.frames:
            file = self._states[state]["file"]
            ElementTree.SubElement(
                collection, "DataSet", timestep=f"{time:.6f}", file=file
            )
        _write_xml(filepath, root)

        frame_rate = float(config.frame_rate)
        last = self.frames[-1][0] if self.frames else 0.0
        info = {
            "version": VIEW_VERSION,
            "scene": self.scene_name,
            "file": filepath.name,
            "frameRate": frame_rate,
            "duration": last + 1 / frame_rate if self.frames else 0.0,
            "frames": [{"time": time, "state": state} for time, state in self.frames],
            "states": self._states,
        }
        (self.output_dir / "animation.json").write_text(json.dumps(info))
        return filepath

    def reset_time_series(self) -> None:
        """Forget all frames, to start a new animation."""
        self.frames: list[tuple[float, int]] = []
        self._states: list[dict[str, Any]] = []
        self._state_index: dict[str, int] = {}
        self._object_files: dict[bytes, str | None] = {}
        self._shapes: dict[int, Any] = {}

    def generate_html_viewer(self, embed: bool | None = None) -> Path:
        """Write a web page that shows the export in a browser.

        It shows the animation if frames were exported, and otherwise the scene.

        Parameters
        ----------
        embed : bool, optional
            Whether to pack the scene into the page, so that it works on its own. If
            None, uses ``config.vtk_viewer``.

        Returns
        -------
        Path
            Path to ``<scene_name>_viewer.html``.
        """
        if embed is None:
            embed = config.vtk_viewer != "linked"
        name = "animation.json" if self.frames else "scene.json"
        return write_viewer(self.output_dir / name, self.scene_name, embed)
