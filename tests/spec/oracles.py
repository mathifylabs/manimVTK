"""Independent judges of exported files.

Nothing here may import from ``manimvtk.vtk``: a judge must not share code with the
thing it judges.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import av
import numpy as np
import vtk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


@dataclass
class Mesh:
    """The faces of an exported file, as plain arrays."""

    points: np.ndarray  # (P, 3)
    triangles: np.ndarray  # (T, 3) indices into points
    colors: np.ndarray | None  # (T, 4) colour of each triangle, 0-255
    point_data: dict[str, np.ndarray]
    point_colors: np.ndarray | None = None  # (P, 4) colour at each point, 0-255

    @property
    def corners(self) -> np.ndarray:
        """Corner coordinates of each triangle, shape (T, 3, 3)."""
        return self.points[self.triangles]


def read_polydata(path: Path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def write_polydata(data, path: Path) -> None:
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(data)
    writer.Write()


def read_mesh(path: Path) -> Mesh:
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputData(read_polydata(path))
    triangulate.PassLinesOff()
    triangulate.PassVertsOff()
    triangulate.Update()
    data = triangulate.GetOutput()

    points = np.zeros((0, 3))
    if data.GetNumberOfPoints():
        points = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
    triangles = np.zeros((0, 3), dtype=int)
    if data.GetNumberOfPolys():
        triangles = vtk_to_numpy(data.GetPolys().GetConnectivityArray()).reshape(-1, 3)

    colors = point_colors = None
    if data.GetCellData().GetScalars() is not None:
        colors = vtk_to_numpy(data.GetCellData().GetScalars()).astype(float)
    elif data.GetPointData().GetScalars() is not None and len(triangles):
        point_colors = vtk_to_numpy(data.GetPointData().GetScalars()).astype(float)
        colors = point_colors[triangles].mean(axis=1)

    arrays = data.GetPointData()
    point_data = {
        arrays.GetArrayName(i): vtk_to_numpy(arrays.GetArray(i))
        for i in range(arrays.GetNumberOfArrays())
    }
    return Mesh(points, triangles, colors, point_data, point_colors)


@dataclass
class Line:
    """One exported polyline."""

    points: np.ndarray  # (N, 3)
    colors: np.ndarray  # (N, 4), 0-255
    widths: np.ndarray | None  # (N,) thickness in scene units, if the file has it

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


def read_lines(path: Path) -> list[Line]:
    data = read_polydata(path)
    if not data.GetNumberOfLines():
        return []
    points = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
    colors = vtk_to_numpy(data.GetPointData().GetScalars()).astype(float)
    widths = data.GetPointData().GetArray("LineWidth")
    widths = None if widths is None else vtk_to_numpy(widths)
    cells = data.GetLines()
    starts = vtk_to_numpy(cells.GetOffsetsArray())
    ids = vtk_to_numpy(cells.GetConnectivityArray())
    return [
        Line(points[k], colors[k], None if widths is None else widths[k])
        for k in (ids[a:b] for a, b in zip(starts, starts[1:]))
    ]


def color_at(mesh: Mesh, spot: np.ndarray) -> np.ndarray:
    """The colour that a viewer blends at a spot, looking down the z axis."""
    found = triangles_at(mesh, spot)
    assert len(found) == 1, f"{len(found)} faces at {spot}, not 1"
    corners = mesh.triangles[found[0]]
    system = np.vstack([mesh.points[corners][:, :2].T, np.ones(3)])
    weights = np.linalg.solve(system, [spot[0], spot[1], 1])
    return weights @ mesh.point_colors[corners]


def area(mesh: Mesh) -> float:
    a, b, c = np.moveaxis(mesh.corners, 1, 0)
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def bounds(mesh: Mesh) -> np.ndarray:
    """Lowest and highest corner of the box around the faces, shape (2, 3)."""
    used = mesh.corners.reshape(-1, 3)
    return np.array([used.min(axis=0), used.max(axis=0)])


def triangles_at(mesh: Mesh, spot: np.ndarray) -> np.ndarray:
    """Indices of the triangles that cover a spot, looking straight down the z axis."""
    a, b, c = np.moveaxis(mesh.corners[:, :, :2], 1, 0)
    p = np.asarray(spot)[:2]

    def side(start, end):
        edge, to_p = end - start, p - start
        return edge[:, 0] * to_p[:, 1] - edge[:, 1] * to_p[:, 0]

    sides = np.stack([side(a, b), side(b, c), side(c, a)])
    return np.flatnonzero((sides > 1e-9).all(axis=0) | (sides < -1e-9).all(axis=0))


def edge_use(mesh: Mesh, tolerance: float = 1e-4) -> tuple[Counter, int]:
    """How many triangles meet at each edge, and how many triangles are repeats.

    Coincident points count as one.

    Triangles that collapse to a line, as at the poles of a sphere, are ignored.
    """
    used = mesh.corners.reshape(-1, 3)
    # Merge points by distance. Rounding alone would split points near a cell border.
    tree = cKDTree(used)
    label = np.full(len(used), -1)
    for i in range(len(used)):
        if label[i] < 0:
            label[tree.query_ball_point(used[i], tolerance)] = i

    edges: Counter = Counter()
    seen: Counter = Counter()
    for a, b, c in label.reshape(-1, 3):
        if len({a, b, c}) == 3:
            seen[frozenset((a, b, c))] += 1
            edges.update([frozenset((a, b)), frozenset((b, c)), frozenset((c, a))])
    return edges, sum(seen.values()) - len(seen)


def _thick_lines(data):
    """The lines of a file, as thick as its LineWidth data says."""
    only_lines = vtk.vtkPolyData()
    only_lines.SetPoints(data.GetPoints())
    only_lines.SetLines(data.GetLines())
    only_lines.GetPointData().ShallowCopy(data.GetPointData())
    radii = vtk.vtkFloatArray()
    radii.SetName("Radius")
    widths = data.GetPointData().GetArray("LineWidth")
    for i in range(widths.GetNumberOfTuples()):
        radii.InsertNextValue(widths.GetValue(i) / 2)
    only_lines.GetPointData().AddArray(radii)
    tubes = vtk.vtkTubeFilter()
    tubes.SetInputData(only_lines)
    tubes.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.POINT, "Radius")
    tubes.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
    tubes.SetNumberOfSides(12)
    tubes.CappingOn()
    tubes.Update()
    return tubes.GetOutput()


def _with_solid_lines(data) -> list:
    """Split a file into everything but its lines, and the lines as solid tubes.

    Lines are not drawn as such, because the software graphics driver on the Windows
    test machines crashes on wide lines.
    """
    if not data.GetNumberOfLines():
        return [data]
    if data.GetPointData().GetArray("LineWidth") is None:
        return [data]
    rest = vtk.vtkPolyData()
    rest.ShallowCopy(data)
    rest.SetLines(None)
    return [rest, _thick_lines(data)]


def picture(
    path: Path, width: int, height: int, frame_height: float, thick: bool = False
) -> np.ndarray:
    """Photograph an exported file head-on, without lighting. Returns RGB pixels.

    With ``thick``, lines are drawn with the thickness stored in the file. Most viewers
    ignore it and draw every line one pixel wide.
    """
    data = read_polydata(path)
    shown = _with_solid_lines(data) if thick else [data]

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0, 0, 0)
    for part in shown:
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(part)
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray("Colors")
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().LightingOff()
        # One pixel wide in the final picture, which is four times smaller.
        actor.GetProperty().SetLineWidth(4)
        renderer.AddActor(actor)
    camera = renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    camera.SetPosition(0, 0, 100)
    camera.SetFocalPoint(0, 0, 0)
    camera.SetViewUp(0, 1, 0)
    camera.SetParallelScale(frame_height / 2)
    camera.SetClippingRange(1, 200)

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(0)
    # Draw four times too large and average, for soft edges like Manim's.
    window.SetSize(4 * width, 4 * height)
    window.AddRenderer(renderer)
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    grab.Update()
    pixels = vtk_to_numpy(grab.GetOutput().GetPointData().GetScalars())
    large = pixels.reshape(height, 4, width, 4, -1)[::-1, ::-1, :, :, :3]
    return large.mean(axis=(1, 3)).round().astype(np.uint8)


def overlap(first: np.ndarray, second: np.ndarray) -> float:
    """Shared share of two silhouettes on black: 1 is identical, 0 is disjoint."""
    a, b = first.max(axis=2) > 40, second.max(axis=2) > 40
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def color_difference(first: np.ndarray, second: np.ndarray) -> float:
    """Average colour difference, 0 to 255, where both pictures show something."""
    both = (first.max(axis=2) > 40) & (second.max(axis=2) > 40)
    if not both.any():
        return 255.0
    return float(np.abs(first[both].astype(float) - second[both]).mean())


@dataclass
class OpenedScene:
    """An exported scene, read the way a viewer would read it."""

    folder: Path
    files: list[str]  # In the order of the entry file.
    view: dict | None  # The contents of scene.json.

    def objects(self) -> list[dict]:
        assert self.view is not None, "there is no scene.json"
        return self.view["objects"]


def open_scene(entry: Path) -> OpenedScene:
    assert entry.exists(), f"there is no entry file {entry.name}"
    files = _listed(entry)
    view = entry.parent / "scene.json"
    return OpenedScene(
        entry.parent, files, json.loads(view.read_text()) if view.exists() else None
    )


def vtk_camera(view: dict | None):
    """A VTK camera set up from scene.json, or looking straight down without one."""
    camera = vtk.vtkCamera()
    if view is None:
        camera.ParallelProjectionOn()
        camera.SetPosition(0, 0, 100)
        camera.SetParallelScale(4)
        camera.SetClippingRange(0.1, 1000)
        return camera
    state = view["camera"]
    camera.SetParallelProjection(state["projection"] == "parallel")
    camera.SetPosition(state["position"])
    camera.SetFocalPoint(state["focalPoint"])
    camera.SetViewUp(state["viewUp"])
    camera.SetViewAngle(state["viewAngle"])
    camera.SetParallelScale(state["parallelScale"])
    camera.SetWindowCenter(*state["windowCenter"])
    camera.SetClippingRange(0.1, 1000)
    return camera


def project(view: dict, points: np.ndarray) -> np.ndarray:
    """Where points appear, as shares of half the width and height of the picture."""
    width, height = view["frame"]
    matrix = vtk_camera(view).GetCompositeProjectionTransformMatrix(
        width / height, -1, 1
    )
    matrix = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
    seen = np.hstack([points, np.ones((len(points), 1))]) @ matrix.T
    return seen[:, :2] / seen[:, 3:]


def _facing(points, center, camera, height):
    """Turn a label towards the camera, at the size it has on the screen."""
    center = np.array(center)
    position, focus = np.array(camera.GetPosition()), np.array(camera.GetFocalPoint())
    back = (position - focus) / np.linalg.norm(position - focus)
    right = np.cross(camera.GetViewUp(), back)
    right /= np.linalg.norm(right)
    axes = np.array([right, np.cross(back, right), back])
    scale = 1.0
    if not camera.GetParallelProjection():
        away = (position - center) @ back
        scale = 2 * away * np.tan(np.radians(camera.GetViewAngle()) / 2) / height
    return center + scale * (points - center) @ axes


def shaded(data, light):
    """Apply Manim's shading to a file: lighter towards the light, darker away from it."""
    facing = data.GetPointData().GetArray("Normals")
    if light is None or facing is None:
        return data
    normals = vtk_to_numpy(facing).astype(float)
    points = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
    colors = vtk_to_numpy(data.GetPointData().GetArray("Colors")).astype(float)
    to_light = np.asarray(light["position"]) - points
    to_light /= np.linalg.norm(to_light, axis=1)[:, None]
    towards = (normals * to_light).sum(axis=1)
    amount = 0.5 * towards**3 * np.where(towards < 0, 0.5, 1)
    amount[np.linalg.norm(normals, axis=1) == 0] = 0
    colors[:, :3] = np.clip(colors[:, :3] + 255 * amount[:, None], 0, 255)
    result = vtk.vtkPolyData()
    result.ShallowCopy(data)
    array = numpy_to_vtk(np.rint(colors).astype(np.uint8), deep=True)
    array.SetName("Colors")
    result.GetPointData().AddArray(array)
    return result


def scene_picture(scene: OpenedScene, width: int, height: int) -> np.ndarray:
    """Open an exported scene in a small viewer. Returns RGB pixels.

    Without a scene.json, it does what most viewers do: look straight down on black.
    """
    camera = vtk_camera(scene.view)
    world, screen = vtk.vtkRenderer(), vtk.vtkRenderer()
    world.SetActiveCamera(camera)
    screen.SetLayer(1)
    frame_height = 8.0
    roles = {}
    if scene.view is not None:
        world.SetBackground(scene.view["background"])
        frame_height = scene.view["frame"][1]
        roles = {item["file"]: item for item in scene.view["objects"]}
        flat = screen.GetActiveCamera()
        flat.ParallelProjectionOn()
        x, y = scene.view["screen"]["center"]
        flat.SetPosition(x, y, 100)
        flat.SetFocalPoint(x, y, 0)
        flat.SetParallelScale(frame_height / 2)
        flat.SetClippingRange(0.1, 1000)

    for file in scene.files:
        data = read_polydata(scene.folder / file)
        if scene.view is not None:
            data = shaded(data, scene.view.get("light"))
        if scene.view is not None:
            assert file in roles, f"{file} is in the entry file, but not in the view"
        role = roles.get(file, {"space": "world"})
        if role["space"] == "billboard":
            points = vtk_to_numpy(data.GetPoints().GetData()).astype(float)
            turned = _facing(points, role["center"], camera, frame_height)
            moved = vtk.vtkPoints()
            for point in turned:
                moved.InsertNextPoint(point)
            data.SetPoints(moved)
        for part in _with_solid_lines(data):
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(part)
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray("Colors")
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().LightingOff()
            (screen if role["space"] == "screen" else world).AddActor(actor)

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(0)
    window.SetNumberOfLayers(2)
    window.SetSize(4 * width, 4 * height)
    window.AddRenderer(world)
    window.AddRenderer(screen)
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    grab.Update()
    pixels = vtk_to_numpy(grab.GetOutput().GetPointData().GetScalars())
    large = pixels.reshape(height, 4, width, 4, -1)[::-1, ::-1, :, :, :3]
    return large.mean(axis=(1, 3)).round().astype(np.uint8)


@dataclass
class OpenedAnimation:
    """An exported animation, read the way a viewer would read it."""

    times: list[float]
    entries: list[Path]  # The file of each frame.
    info: dict | None  # The contents of animation.json.

    def frame(self, index: int) -> OpenedScene:
        """One frame, as if it had been exported as a scene of its own."""
        entry = self.entries[index]
        assert entry.suffix == ".vtm", "the frame does not keep its objects apart"
        assert self.info is not None, "there is no animation.json"
        state = self.info["states"][self.info["frames"][index]["state"]]
        home = self.entries[0].parent
        while not (home / "animation.json").exists():
            home = home.parent
        assert (home / state["file"]).resolve() == entry.resolve()
        objects = [
            # With forward slashes on every system, as in the entry file.
            {
                **item,
                "file": Path(
                    os.path.relpath(home / item["file"], entry.parent)
                ).as_posix(),
            }
            for item in state["objects"]
        ]
        return OpenedScene(entry.parent, _listed(entry), {**state, "objects": objects})


def _listed(entry: Path) -> list[str]:
    listed = ElementTree.parse(entry).getroot().iter("DataSet")
    return [item.get("file") for item in listed if item.get("file")]


def open_animation(entry: Path) -> OpenedAnimation:
    assert entry.exists(), f"there is no {entry.name}"
    listed = list(ElementTree.parse(entry).getroot().iter("DataSet"))
    info = entry.parent / "animation.json"
    return OpenedAnimation(
        [float(item.get("timestep")) for item in listed],
        [entry.parent / item.get("file") for item in listed],
        json.loads(info.read_text()) if info.exists() else None,
    )


def video_frames(path: Path) -> list[np.ndarray]:
    """Every frame of a video file as RGB pixels."""
    with av.open(str(path)) as video:
        return [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]
