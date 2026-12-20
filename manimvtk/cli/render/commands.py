"""Manim's default subcommand, render.

Manim's render subcommand is accessed in the command-line interface via
``manim``, but can be more explicitly accessed with ``manim render``. Here you
can specify options, and arguments for the render command.

"""

from __future__ import annotations

import http.client
import json
import sys
import urllib.error
import urllib.request
from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import click
import cloup

from manimvtk import __version__
from manimvtk._config import (
    config,
    console,
    error_console,
    logger,
    tempconfig,
)
from manimvtk.cli.render.ease_of_access_options import ease_of_access_options
from manimvtk.cli.render.global_options import global_options
from manimvtk.cli.render.output_options import output_options
from manimvtk.cli.render.render_options import render_options
from manimvtk.constants import EPILOG, RendererType
from manimvtk.utils.module_ops import scene_classes_from_file

if TYPE_CHECKING:
    from manimvtk.scene.scene import Scene
    from manimvtk.vtk.vtk_exporter import VTKExporter

__all__ = ["render"]


def _make_vtk_exporter(scene: Scene) -> VTKExporter:
    from manimvtk.vtk.vtk_exporter import VTKExporter

    name = scene.__class__.__name__
    return VTKExporter(Path(config.get_dir("media_dir")) / "vtk" / name, name)


def _export_vtk_files(
    scene: Scene,
    vtk_export: bool,
    vtk_time_series: bool,
    exporter: VTKExporter | None = None,
) -> None:
    """Export VTK files for a scene after rendering.

    Parameters
    ----------
    scene : Scene
        The rendered scene.
    vtk_export : bool
        Whether to export the final state of the scene.
    vtk_time_series : bool
        Whether to export the animation.
    exporter : VTKExporter, optional
        The exporter that recorded the animation. Without one, the animation has only
        the last frame.
    """
    if not vtk_export and not vtk_time_series:
        return
    if config.renderer == RendererType.OPENGL:
        logger.warning(
            "VTK export does not support the OpenGL renderer. Use Cairo or VTK."
        )
        return

    exporter = exporter or _make_vtk_exporter(scene)
    if vtk_export:
        logger.info(f"VTK static export: {exporter.export_scene(scene)}")
    if vtk_time_series:
        logger.info(f"VTK time series export: {exporter.finish_recording(scene)}")
    if config.vtk_viewer != "none":
        logger.info(f"VTK web viewer: {exporter.generate_html_viewer()}")


def _refuse_vtk_only_with_other_renderers() -> None:
    if config.renderer != RendererType.CAIRO:
        raise click.UsageError(
            "--vtk-only does not draw the scene, so it works with the Cairo renderer "
            f"only. Leave out --renderer {config.renderer.value}, or leave out --vtk-only."
        )


def _render_scene(
    scene_class: type[Scene],
    vtk_export: bool,
    vtk_time_series: bool,
    vtk_only: bool = False,
) -> Scene:
    """Render a scene with the Cairo or VTK renderer, and export VTK files if requested.

    With ``vtk_only``, the scene is not drawn and only the VTK files are written: the
    end state, or every frame with ``vtk_time_series``.
    """
    if vtk_only:
        from manimvtk.vtk.files_only import FilesOnlyRenderer

        _refuse_vtk_only_with_other_renderers()
        vtk_export = vtk_export or not vtk_time_series
        with tempconfig({}):
            config.dry_run = True
            scene = scene_class(renderer=FilesOnlyRenderer())
            exporter = None
            if vtk_time_series:
                exporter = _make_vtk_exporter(scene)
                exporter.record(scene)
            scene.render()
            _export_vtk_files(scene, vtk_export, vtk_time_series, exporter)
        return scene
    if config.renderer == RendererType.VTK:
        from manimvtk.vtk.vtk_renderer import VTKRenderer

        renderer = VTKRenderer(vtk_export=vtk_export, vtk_time_series=vtk_time_series)
        scene = scene_class(renderer=renderer)
        scene.render()
    else:
        scene = scene_class()
        exporter = None
        if vtk_time_series:
            exporter = _make_vtk_exporter(scene)
            exporter.record(scene)
        scene.render()
        _export_vtk_files(scene, vtk_export, vtk_time_series, exporter)
    return scene


class ClickArgs(Namespace):
    def __init__(self, args: dict[str, Any]) -> None:
        for name in args:
            setattr(self, name, args[name])

    def _get_kwargs(self) -> list[tuple[str, Any]]:
        return list(self.__dict__.items())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClickArgs):
            return NotImplemented
        return vars(self) == vars(other)

    def __contains__(self, key: str) -> bool:
        return key in self.__dict__

    def __repr__(self) -> str:
        return str(self.__dict__)


@cloup.command(
    context_settings=None,
    no_args_is_help=True,
    epilog=EPILOG,
)
@cloup.argument("file", type=cloup.Path(path_type=Path), required=True)
@cloup.argument("scene_names", required=False, nargs=-1)
@global_options
@output_options
@render_options
@ease_of_access_options
def render(**kwargs: Any) -> ClickArgs | dict[str, Any]:
    """Render SCENE(S) from the input FILE.

    FILE is the file path of the script or a config file.

    SCENES is an optional list of scenes in the file.
    """
    if kwargs["save_as_gif"]:
        logger.warning("--save_as_gif is deprecated, please use --format=gif instead!")
        kwargs["format"] = "gif"

    if kwargs["save_pngs"]:
        logger.warning("--save_pngs is deprecated, please use --format=png instead!")
        kwargs["format"] = "png"

    if kwargs["show_in_file_browser"]:
        logger.warning(
            "The short form of show_in_file_browser is deprecated and will be moved to support --format.",
        )

    click_args = ClickArgs(kwargs)
    if kwargs["jupyter"]:
        return click_args

    config.digest_args(click_args)
    file = Path(config.input_file)
    vtk_only = bool(getattr(click_args, "vtk_only", False))
    if vtk_only:
        _refuse_vtk_only_with_other_renderers()

    if config.renderer == RendererType.VTK:
        try:
            vtk_export = getattr(click_args, "vtk_export", False) or False
            vtk_time_series = getattr(click_args, "vtk_time_series", False) or False

            for SceneClass in scene_classes_from_file(file):
                try:
                    with tempconfig({}):
                        _render_scene(SceneClass, vtk_export, vtk_time_series)
                except Exception:
                    error_console.print_exception()
                    sys.exit(1)
        except Exception:
            error_console.print_exception()
            sys.exit(1)

    elif config.renderer == RendererType.OPENGL:
        from manimvtk.renderer.opengl_renderer import OpenGLRenderer

        vtk_export = getattr(click_args, "vtk_export", False) or False
        vtk_time_series = getattr(click_args, "vtk_time_series", False) or False

        try:
            renderer = OpenGLRenderer()
            keep_running = True
            while keep_running:
                for SceneClass in scene_classes_from_file(file):
                    with tempconfig({}):
                        scene = SceneClass(renderer)
                        rerun = scene.render()
                        # Export VTK files if requested (works with any renderer)
                        if not rerun:
                            _export_vtk_files(scene, vtk_export, vtk_time_series)
                    if rerun or config["write_all"]:
                        renderer.num_plays = 0
                        continue
                    else:
                        keep_running = False
                        break
                if config["write_all"]:
                    keep_running = False

        except Exception:
            error_console.print_exception()
            sys.exit(1)
    else:
        vtk_export = getattr(click_args, "vtk_export", False) or False
        vtk_time_series = getattr(click_args, "vtk_time_series", False) or False

        for SceneClass in scene_classes_from_file(file):
            try:
                with tempconfig({}):
                    _render_scene(SceneClass, vtk_export, vtk_time_series, vtk_only)
            except Exception:
                error_console.print_exception()
                sys.exit(1)

    if config.notify_outdated_version:
        manim_info_url = "https://pypi.org/pypi/manimvtk/json"
        warn_prompt = "Cannot check if latest release of manimvtk is installed"

        try:
            with urllib.request.urlopen(
                urllib.request.Request(manim_info_url),
                timeout=10,
            ) as response:
                response = cast(http.client.HTTPResponse, response)
                json_data = json.loads(response.read())
        except urllib.error.HTTPError:
            logger.debug("HTTP Error: %s", warn_prompt)
        except urllib.error.URLError:
            logger.debug("URL Error: %s", warn_prompt)
        except json.JSONDecodeError:
            logger.debug(
                "Error while decoding JSON from %r: %s", manim_info_url, warn_prompt
            )
        except Exception:
            logger.debug("Something went wrong: %s", warn_prompt)
        else:
            stable = json_data["info"]["version"]
            if stable != __version__:
                console.print(
                    f"You are using manimvtk version [red]v{__version__}[/red], but version [green]v{stable}[/green] is available.",
                )
                console.print(
                    "You should consider upgrading via [yellow]pip install -U manimvtk[/yellow]",
                )

    return kwargs
