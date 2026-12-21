# Changelog

## Unreleased

### Fixed

- On the web page, the shapes of one group no longer flicker or show through each other when a flat scene is turned, for example a box with its label. Shapes in the same plane now cover each other as in Manim's video from every side.
- On the web page, a solid shape is no longer dim when its group also has see-through shapes, for example solid text on a see-through circle.
- At a flat viewing angle, an earlier outline no longer shows as specks over a later shape.

- `self.wait(0)` and `self.pause(0)` do nothing instead of stopping the render with an error, and `Sector` takes `outer_radius` and `inner_radius` again. Scenes written for Manim 0.18 use both.

### Added

- The viewer has a `close()` function for sites that use `viewer/src/viewer.js`. It removes the picture and gives back the listeners and the 3D drawing context.

### Changed files

- Every `.vtp` file has a new point array `PaintOrder`: the place of each fill and outline in the order in which Manim paints them. Nothing that 0.22.0 wrote has moved or changed. The web page uses this array. For an export from 0.22.0 or before it works out the order of outlines as before, so such an export looks as it did.

## 0.22.0

Exports can skip the video and are faster, and the web page shows outlines and point clouds as Manim draws them.

### Added

- `--vtk-only` writes the 3D files and the web page without drawing the scene, so there is no video and no picture. The files are the same as without it. A 3D scene that took a minute to export takes a few seconds. Alone it exports the end state, and with `--vtk-time-series` every frame.

### Fixed

- Point clouds are visible on the web page. Each point is a square as large as in Manim's video. Before, each point was a single dim pixel.
- The web page draws outlines as thick as Manim does. Before, every outline was one pixel thin, whatever its thickness: lines, circles, plotted curves, grids and the borders of tables. Outlines keep their thickness when the scene is turned, and get thicker when you zoom in. The exported files have not changed.

### Changed files

- Every `.vtp` file has a new point array `PointSize`: the size of the points of a point cloud in scene units, and 0 for all other points. Nothing that 0.21.0 wrote has moved or changed.

### Changed

- An export loads only the parts of VTK that write files. This takes about a second off every export.
- Exporting every frame is several times faster when objects move without changing shape. The shape of an object is worked out once and then moved along, also when it turns, changes size or changes color. Six lines of text that move for six seconds went from 86 to 19 seconds, and 200 moving dots from 42 to 10. Outlines exported as tubes are reused for shifts only.

## 0.21.0

Exports now come with a web page that shows them, and 3D objects are shaded. The package no longer installs a `manim` command.

### Removed

- The `manim` command. The package installs only `manimvtk`, so it no longer replaces the command of the original Manim. Change `manim` to `manimvtk` in your scripts. If you had both packages in one environment, reinstall the original one to get its command back: `pip install --force-reinstall --no-deps manim`.
- `VTKExporter.export_to_vtkjs`. It wrote a file that no viewer could read. The web page replaces it.

### Added

- Every export comes with `<Scene>_viewer.html`, a web page that shows the scene and plays animations in the browser. It opens by double-click and needs no internet. `--vtk-viewer` chooses between `embedded` (default), `linked` and `none`.
- Shading. Every file has a `Normals` array that says how its 3D surfaces face, and `scene.json` and `animation.json` have the position of the light. The web page uses them to shade 3D objects as Manim's video does.

### Changed files

- The `Normals` array and the `light` entry are additions. Nothing that 0.20.0 wrote has moved or changed, and the colors in the files are the same as before.
- The page with everything inside it adds about 1.4 MB to an export. Use `--vtk-viewer linked` or `none` for a smaller one.

### Known limits

- Images are not exported, and the OpenGL renderer is not supported. Both cause a warning.
- The grid lines between the patches of a surface are not exported.
- Outlines are not shaded.
- `--renderer vtk` leaves objects that do not move out of the video. The exported files and the web page are not affected.

## 0.20.0

This release rebuilds the VTK export. Files from earlier versions had missing faces, filled holes and lost outlines, so export your scenes again.

### Changed files

- Every export has the entry file `<Scene>_final.vtm`. A scene with a single object used to write only `<Scene>_final.vtp`.
- The time series has a new layout: `<Scene>.pvd` lists every frame, and the objects are in `<Scene>_frames/`.
- `scene.json` and `animation.json` are new. They hold the camera, the background, and which objects are pinned to the screen or always face the viewer.
- Surfaces have 4 points per patch instead of 16. All files have a `LineWidth` array.

### Fixed

- Surfaces have no holes, and keep the color and opacity of each patch.
- Curves are smooth, and holes in rings and letters stay open.
- Outlines, arrow tips, gradients and all children of a shape are exported.
- Plain groups and point clouds are exported.
- Foreground objects are exported once instead of twice.
- The time series has every frame of the video, including pauses, with the Cairo and VTK renderers.
- VTK video applies transparency once instead of twice.
- The notice about new versions refers to `manimvtk` instead of the original Manim.
- `Cutout` works with NumPy versions that removed `np.trapz`.

### Added

- `--vtk-outlines lines` or `tubes` chooses how outlines are exported.
- `VTKExporter.export_scene(scene)` exports a scene with its camera.

### Changed in the Python API

- `VTKExporter.export_scene_static` always returns the path of a `.vtm` file.
- `VTKExporter.export_frame` takes a camera instead of a frame number, and returns the path of a `.vtm` file.

### Known limits

- Images are not exported, and the OpenGL renderer is not supported. Both cause a warning.
- The grid lines between the patches of a surface are not exported.
- `--renderer vtk` leaves objects that do not move out of the video. The exported files are not affected.
