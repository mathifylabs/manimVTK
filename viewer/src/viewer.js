// The ManimVTK web viewer.
//
// It shows what scene.json or animation.json describe. Everything about Manim's way of
// looking at a scene is in this file, so that other pages can reuse it:
//
//     const viewer = await ManimVTKViewer.open(element, { data, load });
//
// `data` is the content of scene.json or animation.json. `load(file)` returns the bytes
// of one .vtp file as an ArrayBuffer.

import '@kitware/vtk.js/Rendering/Profiles/Geometry';
import GenericRenderWindow from '@kitware/vtk.js/Rendering/Misc/GenericRenderWindow';
import Renderer from '@kitware/vtk.js/Rendering/Core/Renderer';
import Mapper from '@kitware/vtk.js/Rendering/Core/Mapper';
import Actor from '@kitware/vtk.js/Rendering/Core/Actor';
import XMLPolyDataReader from '@kitware/vtk.js/IO/XML/XMLPolyDataReader';
import PolyData from '@kitware/vtk.js/Common/DataModel/PolyData';
import DataArray from '@kitware/vtk.js/Common/Core/DataArray';

const SUPPORTED_VERSION = 1;

/** An error whose message is meant for the person looking at the page. */
export class ViewerError extends Error {}

/** A scene is an animation with a single frame. */
function asAnimation(data) {
  if (!data || typeof data !== 'object') {
    throw new ViewerError('The scene description is missing or damaged.');
  }
  if (data.version !== SUPPORTED_VERSION) {
    throw new ViewerError(
      `This file has format version ${data.version}. ` +
        `This viewer understands version ${SUPPORTED_VERSION}. ` +
        'Export the scene again with a matching version of ManimVTK.'
    );
  }
  if (Array.isArray(data.states)) {
    if (!data.frames.length) throw new ViewerError('The animation has no frames.');
    return data;
  }
  return {
    frameRate: 1,
    duration: 0,
    frames: [{ time: 0, state: 0 }],
    states: [data],
  };
}

function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function unit(v) {
  const length = Math.hypot(...v);
  return v.map((x) => x / length);
}

/**
 * Manim's shading: a point gets lighter the more its surface faces the light, and darker
 * the more it faces away. It does not depend on where the camera is.
 *
 * Returns a copy of the object with shaded colors, or the object itself if none of its
 * points are shaded.
 */
function shade(polydata, light) {
  const pointData = polydata.getPointData();
  const normals = pointData.getArrayByName('Normals');
  const colors = pointData.getArrayByName('Colors');
  if (!normals || !colors) return polydata;
  const n = normals.getData();
  const c = colors.getData();
  const p = polydata.getPoints().getData();
  const shaded = new Uint8Array(c);
  let changed = false;
  for (let i = 0; i < n.length / 3; i += 1) {
    const [nx, ny, nz] = [n[3 * i], n[3 * i + 1], n[3 * i + 2]];
    if (nx === 0 && ny === 0 && nz === 0) continue; // Not a shaded surface.
    const toLight = unit([0, 1, 2].map((k) => light[k] - p[3 * i + k]));
    const facing = nx * toLight[0] + ny * toLight[1] + nz * toLight[2];
    const amount = 0.5 * facing ** 3 * (facing < 0 ? 0.5 : 1);
    for (let k = 0; k < 3; k += 1) {
      const value = c[4 * i + k] + 255 * amount;
      shaded[4 * i + k] = Math.round(Math.min(Math.max(value, 0), 255));
    }
    changed = true;
  }
  if (!changed) return polydata;
  const copy = PolyData.newInstance();
  copy.shallowCopy(polydata);
  const array = DataArray.newInstance({ name: 'Colors', values: shaded, numberOfComponents: 4 });
  copy.getPointData().setScalars(array);
  return copy;
}

export async function open(container, { data, load }) {
  const animation = asAnimation(data);

  const probe = document.createElement('canvas');
  if (!(probe.getContext('webgl2') || probe.getContext('webgl'))) {
    throw new ViewerError(
      'This browser cannot draw 3D graphics (WebGL is off or not supported). ' +
        'Try another browser, or turn on hardware acceleration.'
    );
  }

  const first = animation.states[animation.frames[0].state];
  const window3d = GenericRenderWindow.newInstance({
    background: first.background,
    listenWindowResize: false,
  });
  window3d.setContainer(container);
  const renderWindow = window3d.getRenderWindow();
  const world = window3d.getRenderer();
  // Pinned objects are drawn on top, by a camera that never moves.
  const screen = Renderer.newInstance();
  screen.setLayer(1);
  screen.setInteractive(false);
  renderWindow.setNumberOfLayers(2);
  renderWindow.addRenderer(screen);
  const camera = world.getActiveCamera();

  // Each object file is read once, however many frames show it.
  const loaded = new Map();
  async function polydata(file) {
    if (!loaded.has(file)) {
      let bytes;
      try {
        bytes = await load(file);
      } catch (error) {
        throw new ViewerError(`Could not load ${file}. ${error.message || error}`);
      }
      try {
        const reader = XMLPolyDataReader.newInstance();
        reader.parseAsArrayBuffer(bytes);
        loaded.set(file, reader.getOutputData(0));
      } catch (error) {
        throw new ViewerError(`${file} is not a valid VTK file.`);
      }
    }
    return loaded.get(file);
  }
  const files = new Set();
  for (const state of animation.states) {
    for (const item of state.objects) files.add(item.file);
  }
  await Promise.all([...files].map(polydata));

  let shown = -1;
  let labels = [];
  let following = true;
  let onFollowing = () => {};
  function follow(on) {
    if (following !== on) {
      following = on;
      onFollowing(on);
    }
  }

  function applyCamera(view) {
    const k = view.camera;
    camera.setParallelProjection(k.projection === 'parallel');
    camera.setPosition(...k.position);
    camera.setFocalPoint(...k.focalPoint);
    camera.setViewUp(...k.viewUp);
    camera.setViewAngle(k.viewAngle);
    camera.setParallelScale(k.parallelScale);
    camera.setWindowCenter(...k.windowCenter);
  }

  // Manim draws labels that face the viewer at the same size wherever they are. Turn
  // each one around its center, and undo the effect of perspective on its size.
  function faceLabels() {
    const height = animation.states[animation.frames[Math.max(shown, 0)].state].frame[1];
    const back = unit(camera.getDirectionOfProjection().map((x) => -x));
    const right = unit(cross(camera.getViewUp(), back));
    const up = cross(back, right);
    const position = camera.getPosition();
    for (const [actor, center] of labels) {
      let scale = 1;
      if (!camera.getParallelProjection()) {
        const away = [0, 1, 2].reduce((sum, i) => sum + (position[i] - center[i]) * back[i], 0);
        scale = (2 * away * Math.tan((camera.getViewAngle() * Math.PI) / 360)) / height;
      }
      const axes = [right, up, back].map((axis) => axis.map((x) => x * scale));
      const move = [0, 1, 2].map(
        (row) =>
          center[row] -
          (axes[0][row] * center[0] + axes[1][row] * center[1] + axes[2][row] * center[2])
      );
      actor.setUserMatrix([...axes[0], 0, ...axes[1], 0, ...axes[2], 0, ...move, 1]);
    }
  }

  // Actors are made once and then only shown or hidden. Making them again for every
  // frame is far too slow to play an animation.
  const actors = new Map();
  function actorFor(item, copy, light) {
    const lit = light ? light.position.join(',') : '';
    const key = `${item.space === 'screen'}|${copy}|${lit}|${item.file}`;
    if (!actors.has(key)) {
      const mapper = Mapper.newInstance();
      const polydata = loaded.get(item.file);
      mapper.setInputData(light ? shade(polydata, light.position) : polydata);
      mapper.setResolveCoincidentTopologyToPolygonOffset();
      const actor = Actor.newInstance();
      actor.setMapper(mapper);
      // Shading is already in the colors, by Manim's rule. vtk.js adds none of its own.
      actor.getProperty().setLighting(false);
      (item.space === 'screen' ? screen : world).addActor(actor);
      actors.set(key, actor);
    }
    return actors.get(key);
  }

  function showFrame(index) {
    const state = animation.states[animation.frames[index].state];
    shown = index;
    world.setBackground(state.background);
    for (const actor of actors.values()) actor.setVisibility(false);
    labels = [];
    const copies = new Map();
    state.objects.forEach((item, order) => {
      // The same file can be in a frame more than once.
      const copy = copies.get(item.file) || 0;
      copies.set(item.file, copy + 1);
      const actor = actorFor(item, copy, state.light);
      actor.setVisibility(true);
      // Manim draws later objects over earlier ones. Without this, flat shapes in the
      // same plane would flicker.
      const mapper = actor.getMapper();
      mapper.setRelativeCoincidentTopologyPolygonOffsetParameters(0, -4 * order);
      mapper.setRelativeCoincidentTopologyLineOffsetParameters(0, -4 * order - 2);
      mapper.setRelativeCoincidentTopologyPointOffsetParameters(0, -4 * order - 2);
      if (item.space === 'billboard') {
        labels.push([actor, item.center]);
      } else {
        actor.setUserMatrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      }
    });
    if (following) applyCamera(state);
    const flat = screen.getActiveCamera();
    const [x, y] = state.screen.center;
    flat.setParallelProjection(true);
    flat.setPosition(x, y, 100);
    flat.setFocalPoint(x, y, 0);
    flat.setViewUp(0, 1, 0);
    flat.setParallelScale(state.frame[1] / 2);
    faceLabels();
    world.resetCameraClippingRange();
    screen.resetCameraClippingRange();
    renderWindow.render();
  }

  camera.onModified(() => {
    faceLabels();
  });
  // Once someone turns or zooms the scene, their view wins over the camera of the
  // animation, whether they use a mouse, a pen or their fingers.
  const takeOver = () => follow(false);
  container.addEventListener('pointerdown', takeOver, { capture: true });
  container.addEventListener('wheel', takeOver, { capture: true, passive: true });

  window3d.resize();
  showFrame(0);

  return {
    frameCount: animation.frames.length,
    frameRate: animation.frameRate,
    duration: animation.duration,
    frame: () => shown,
    time: () => animation.frames[shown].time,
    showFrame(index) {
      const last = animation.frames.length - 1;
      showFrame(Math.min(Math.max(Math.round(index), 0), last));
    },
    /** Look from another camera, given as in scene.json. The view is then not followed. */
    setCamera(description) {
      follow(false);
      applyCamera({ camera: description });
      faceLabels();
      world.resetCameraClippingRange();
      renderWindow.render();
    },
    /** Go back to the camera of the animation. */
    resetView() {
      follow(true);
      showFrame(shown);
    },
    isFollowingCamera: () => following,
    /** Call a function whenever the view changes hands: true if the animation has it. */
    onFollowingCamera(callback) {
      onFollowing = callback;
    },
    resize() {
      window3d.resize();
      renderWindow.render();
    },
    aspectRatio: first.frame[0] / first.frame[1],
  };
}
