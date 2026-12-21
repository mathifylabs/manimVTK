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
import CellArray from '@kitware/vtk.js/Common/Core/CellArray';
import Points from '@kitware/vtk.js/Common/Core/Points';

const SUPPORTED_VERSION = 1;

// The array of a file that says in which order Manim paints the pieces of an object.
const PAINT_ORDER = 'PaintOrder';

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

// Outlines
//
// A file gives an outline as a line through points, and says how thick it is in the
// LineWidth array, in scene units. Browsers only draw lines one pixel wide. So the viewer
// draws each outline as a ribbon: a band of triangles along the line.
//
// Manim paints an outline on the picture, so it is equally thick from every side. The
// ribbon is therefore laid out again whenever the camera moves, so that it always shows
// its full thickness. Its points stay in the plane of the shape, because shapes in the
// same plane are drawn in the order of the scene, and that only works for points that
// are exactly in that plane.

// A corner sticks out to a point, as in Manim, unless that point would be more than this
// many half thicknesses away. Then the corner is cut off.
const MITER_LIMIT = 10;

/** The plane that a line lies in, as a unit vector across it. Zero if it has none. */
function planeOf(p, start, count) {
  const at = (i, k) => p[3 * (start + i) + k];
  let far = 0;
  let size = 0;
  for (let i = 1; i < count; i += 1) {
    const d = Math.hypot(at(i, 0) - at(0, 0), at(i, 1) - at(0, 1), at(i, 2) - at(0, 2));
    if (d > size) [far, size] = [i, d];
  }
  if (size === 0) return [0, 0, 0];
  const along = [0, 1, 2].map((k) => (at(far, k) - at(0, k)) / size);
  let normal = [0, 0, 0];
  let width = 0;
  for (let i = 1; i < count; i += 1) {
    const across = cross(along, [0, 1, 2].map((k) => at(i, k) - at(0, k)));
    const d = Math.hypot(...across);
    if (d > width) [normal, width] = [across.map((x) => x / d), d];
  }
  if (width < 1e-5 * size) {
    // A straight line is in many planes. Take the level one, where flat scenes are.
    return Math.abs(along[2]) < 1e-4 ? [0, 0, 1] : [0, 0, 0];
  }
  for (let i = 1; i < count; i += 1) {
    const off = [0, 1, 2].reduce((sum, k) => sum + (at(i, k) - at(0, k)) * normal[k], 0);
    if (Math.abs(off) > 1e-4 * size) return [0, 0, 0]; // A curve through space.
  }
  return normal;
}

/** Says whether a point of an object is solid, which is to say not see-through. */
function solidPoints(polydata) {
  const colors = polydata.getPointData().getArrayByName('Colors');
  if (!colors || colors.getNumberOfComponents() < 4) return () => true;
  const c = colors.getData();
  return (point) => c[4 * point + 3] === 255;
}

/**
 * Take the outlines out of an object. Returns the object without them, and what is
 * needed to draw them as ribbons: one set for the solid outlines and one for those
 * that are see-through.
 */
function splitOutlines(polydata) {
  const widths = polydata.getPointData().getArrayByName('LineWidth');
  const lines = polydata.getLines() ? polydata.getLines().getData() : [];
  if (!widths || !lines.length) return { rest: polydata, outlines: [] };
  const p = polydata.getPoints().getData();
  const w = widths.getData();
  const colors = polydata.getPointData().getArrayByName('Colors');
  const order = polydata.getPointData().getArrayByName(PAINT_ORDER).getData();
  const isSolid = solidPoints(polydata);

  const solid = [];
  const glass = [];
  for (let at = 0; at < lines.length; at += lines[at] + 1) {
    const count = lines[at];
    if (count >= 2 && w[lines[at + 1]] > 0) {
      let all = true;
      for (let i = 1; i <= count && all; i += 1) all = isSolid(lines[at + i]);
      (all ? solid : glass).push({ from: at + 1, start: 0, count });
    }
  }
  const rest = PolyData.newInstance();
  rest.shallowCopy(polydata);
  rest.setLines(CellArray.newInstance());
  const outlines = [];
  for (const [runs, opaque] of [[solid, true], [glass, false]]) {
    if (runs.length) {
      outlines.push({ ...gatherOutlines(runs, lines, p, w, colors, order), solid: opaque });
    }
  }
  return { rest, outlines };
}

/**
 * Split an object into its solid faces and points and its see-through ones. vtk.js
 * draws an object that is see-through anywhere as see-through everywhere, which makes
 * its solid parts dim. Returns each part with whether it is solid.
 */
function splitSolid(polydata) {
  const isSolid = solidPoints(polydata);
  const cells = { Verts: [[], []], Polys: [[], []] };
  for (const kind of Object.keys(cells)) {
    const array = polydata[`get${kind}`]();
    const data = array ? array.getData() : [];
    for (let at = 0; at < data.length; at += data[at] + 1) {
      let all = true;
      for (let i = 1; i <= data[at] && all; i += 1) all = isSolid(data[at + i]);
      const into = cells[kind][all ? 0 : 1];
      for (let i = 0; i <= data[at]; i += 1) into.push(data[at + i]);
    }
  }
  const parts = [];
  for (const which of [0, 1]) {
    if (cells.Verts[which].length || cells.Polys[which].length) {
      const part = PolyData.newInstance();
      part.shallowCopy(polydata);
      for (const kind of Object.keys(cells)) {
        const array = CellArray.newInstance();
        array.setData(Uint32Array.from(cells[kind][which]));
        part[`set${kind}`](array);
      }
      parts.push([part, which === 0]);
    }
  }
  return parts;
}

/** Copy what a ribbon needs to know about some lines of an object. */
function gatherOutlines(runs, lines, p, w, colors, order) {
  let total = 0;
  for (const run of runs) {
    run.start = total;
    total += run.count;
  }
  const centers = new Float64Array(3 * total);
  const half = new Float32Array(total);
  const normals = new Float32Array(3 * total);
  const rgba = new Uint8Array(8 * total).fill(255);
  const painted = new Float32Array(2 * total);
  const triangles = [];
  for (const run of runs) {
    for (let i = 0; i < run.count; i += 1) {
      const from = lines[run.from + i];
      const to = run.start + i;
      for (let k = 0; k < 3; k += 1) centers[3 * to + k] = p[3 * from + k];
      half[to] = w[from] / 2;
      painted[2 * to] = order[from];
      painted[2 * to + 1] = order[from];
      if (colors) {
        const c = colors.getData();
        const n = colors.getNumberOfComponents();
        for (let k = 0; k < n; k += 1) {
          rgba[8 * to + k] = c[n * from + k];
          rgba[8 * to + 4 + k] = c[n * from + k];
        }
      }
      if (i > 0) {
        const a = 2 * (to - 1);
        triangles.push(3, a, a + 1, a + 3, 3, a, a + 3, a + 2);
      }
    }
    const [first, last] = [run.start, run.start + run.count - 1];
    const gap = Math.hypot(
      ...[0, 1, 2].map((k) => centers[3 * first + k] - centers[3 * last + k])
    );
    const normal = planeOf(centers, run.start, run.count);
    for (let i = first; i <= last; i += 1) normals.set(normal, 3 * i);
    let size = 0;
    for (let i = first; i <= last; i += 1) {
      for (let k = 0; k < 3; k += 1) {
        size = Math.max(size, Math.abs(centers[3 * i + k] - centers[3 * first + k]));
      }
    }
    run.closed = run.count > 3 && gap <= 1e-6 * size;
  }
  return { runs, centers, half, normals, rgba, painted, triangles, total };
}

/** A ribbon for the outlines of one object, before it is laid out for a camera. */
function newRibbon(outlines) {
  const polydata = PolyData.newInstance();
  const points = Points.newInstance();
  const positions = new Float32Array(6 * outlines.total);
  points.setData(positions, 3);
  polydata.setPoints(points);
  const polys = CellArray.newInstance();
  polys.setData(Uint32Array.from(outlines.triangles));
  polydata.setPolys(polys);
  polydata.getPointData().setScalars(
    DataArray.newInstance({ name: 'Colors', values: outlines.rgba, numberOfComponents: 4 })
  );
  polydata.getPointData().addArray(
    DataArray.newInstance({ name: PAINT_ORDER, values: outlines.painted, numberOfComponents: 1 })
  );
  return { outlines, polydata, positions, laidOutFor: '' };
}

/**
 * Lay a ribbon out for a camera.
 *
 * `view` has the direction in which the camera looks (`direction`), and for a camera with
 * perspective where it is (`position`). `thicker(away)` says how much thicker an outline
 * has to be at a distance to look as thick as Manim paints it, and `pixel(away)` how
 * large a pixel is there: no outline is drawn thinner than that.
 */
function layOutRibbon(ribbon, view) {
  if (ribbon.laidOutFor === view.key) return;
  ribbon.laidOutFor = view.key;
  const { runs, centers: c, half, normals } = ribbon.outlines;
  const out = ribbon.positions;
  const v = view.direction;
  const eye = view.position;
  const side = [0, 0, 0];
  // The direction across a stretch of the line, as the camera sees it.
  function across(from, to, into) {
    const [x, y, z] = [c[3 * to] - c[3 * from], c[3 * to + 1] - c[3 * from + 1], c[3 * to + 2] - c[3 * from + 2]];
    into[0] = y * v[2] - z * v[1];
    into[1] = z * v[0] - x * v[2];
    into[2] = x * v[1] - y * v[0];
    const length = Math.hypot(into[0], into[1], into[2]);
    if (length <= 1e-9 * Math.hypot(x, y, z) || length === 0) return false;
    into[0] /= length;
    into[1] /= length;
    into[2] /= length;
    return true;
  }
  const before = [0, 0, 0];
  const after = [0, 0, 0];
  for (const run of runs) {
    const last = run.start + run.count - 1;
    for (let i = run.start; i <= last; i += 1) {
      let previous = i - 1;
      let next = i + 1;
      if (i === run.start) previous = run.closed ? last - 1 : -1;
      if (i === last) next = run.closed ? run.start + 1 : -1;
      const hasBefore = previous >= 0 && across(previous, i, before);
      const hasAfter = next >= 0 && across(i, next, after);
      let reach = 1;
      if (hasBefore && hasAfter) {
        side[0] = before[0] + after[0];
        side[1] = before[1] + after[1];
        side[2] = before[2] + after[2];
        const length = Math.hypot(side[0], side[1], side[2]);
        if (length < 1e-6) {
          side.splice(0, 3, ...after); // The line turns back on itself.
        } else {
          side[0] /= length;
          side[1] /= length;
          side[2] /= length;
          // A corner reaches further out than the line is thick.
          const cosine = side[0] * after[0] + side[1] * after[1] + side[2] * after[2];
          if (cosine * MITER_LIMIT >= 1) reach = 1 / cosine;
        }
      } else if (hasBefore) {
        side.splice(0, 3, ...before);
      } else if (hasAfter) {
        side.splice(0, 3, ...after);
      } else {
        side.splice(0, 3, 0, 0, 0); // Seen exactly from its end.
      }
      let away = 0;
      if (eye) {
        away =
          (c[3 * i] - eye[0]) * v[0] + (c[3 * i + 1] - eye[1]) * v[1] + (c[3 * i + 2] - eye[2]) * v[2];
      }
      const width = reach * Math.max(half[i] * view.thicker(away), view.pixel(away) / 2);
      const [nx, ny, nz] = [normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]];
      const flat = nx !== 0 || ny !== 0 || nz !== 0;
      for (let edge = 0; edge < 2; edge += 1) {
        const sign = edge === 0 ? width : -width;
        let [x, y, z] = [sign * side[0], sign * side[1], sign * side[2]];
        if (flat) {
          // Slide the point along the line of sight into the plane of the shape. It
          // still covers the same spot of the picture.
          let ray = v;
          if (eye) {
            ray = [c[3 * i] + x - eye[0], c[3 * i + 1] + y - eye[1], c[3 * i + 2] + z - eye[2]];
          }
          const slope = ray[0] * nx + ray[1] * ny + ray[2] * nz;
          if (slope !== 0) {
            let t = -(x * nx + y * ny + z * nz) / slope;
            // Seen from the side, the plane is too far away along the line of sight.
            const most = (4 * width) / Math.hypot(ray[0], ray[1], ray[2]);
            t = Math.min(Math.max(t, -most), most);
            x += t * ray[0];
            y += t * ray[1];
            z += t * ray[2];
          }
        }
        const to = 6 * i + 3 * edge;
        out[to] = c[3 * i] + x;
        out[to + 1] = c[3 * i + 1] + y;
        out[to + 2] = c[3 * i + 2] + z;
      }
    }
  }
  ribbon.polydata.getPoints().modified();
  ribbon.polydata.modified();
}

/**
 * How large the points of a point cloud are, in scene units. Manim paints each one as a
 * square of that size, which faces the viewer and is equally large wherever it is.
 */
function pointSizeOf(polydata) {
  const sizes = polydata.getPointData().getArrayByName('PointSize');
  return sizes ? sizes.getRange()[1] : 0;
}

// Painting in order
//
// Manim paints the pieces of a scene one over the other. In 3D, pieces in the same plane
// are equally far away, so which one shows would be decided by rounding, and they
// flicker. So each piece is drawn a tiny bit nearer than the one painted before it. The
// step is too small to see, and it grows with the slope of the plane, as rounding does.
const PAINT_STEP = '0.000004';
const PAINT_SLOPE = '0.03';
const PAINT_SHADERS = [
  ['Vertex', '//VTK::PositionVC::Dec', [
    '//VTK::PositionVC::Dec',
    `attribute float ${PAINT_ORDER}MC;`,
    'varying float paintOrderVC;',
  ]],
  ['Vertex', '//VTK::PositionVC::Impl', [
    '//VTK::PositionVC::Impl',
    `paintOrderVC = ${PAINT_ORDER}MC;`,
  ]],
  ['Fragment', '//VTK::Coincident::Dec', [
    '//VTK::Coincident::Dec',
    'varying float paintOrderVC;',
    'uniform float paintBase;',
  ]],
  ['Fragment', '//VTK::UniformFlow::Impl', [
    '//VTK::UniformFlow::Impl',
    'float paintSlope = length(vec2(dFdx(gl_FragCoord.z), dFdy(gl_FragCoord.z)));',
  ]],
  ['Fragment', '//VTK::Depth::Impl', [
    'gl_FragDepth = gl_FragCoord.z',
    `  - (paintBase + paintOrderVC) * (${PAINT_STEP} + ${PAINT_SLOPE} * paintSlope);`,
  ]],
].map(([shaderType, originalValue, lines]) => ({
  shaderType,
  originalValue,
  replaceFirst: true,
  replacementValue: lines.join('\n'),
  replaceAll: false,
}));

/**
 * Give an object a paint order if its file has none, as files from before 0.23 do.
 *
 * Such a file has the pieces of a shape in the order in which they are painted. Manim
 * can paint an outline behind the inside of its shape, as a dark edge around letters:
 * that outline comes right before an inside that starts at the same point. Every other
 * outline goes over all insides. This cannot tell the shapes of one object apart.
 */
function withPaintOrder(polydata) {
  const pointData = polydata.getPointData();
  if (pointData.getArrayByName(PAINT_ORDER)) return polydata;
  const p = polydata.getPoints().getData();
  const values = new Float32Array(p.length / 3).fill(1);
  const lines = polydata.getLines() ? polydata.getLines().getData() : [];
  const polys = polydata.getPolys() ? polydata.getPolys().getData() : [];
  const kind = new Uint8Array(p.length / 3); // 1 for points of lines, 2 for insides.
  for (let at = 0; at < lines.length; at += lines[at] + 1) {
    for (let i = 1; i <= lines[at]; i += 1) kind[lines[at + i]] = 1;
  }
  for (let at = 0; at < polys.length; at += polys[at] + 1) {
    for (let i = 1; i <= polys[at]; i += 1) kind[polys[at + i]] = 2;
  }
  const insides = new Map();
  for (let at = 0; at < lines.length; at += lines[at] + 1) {
    const first = lines[at + 1];
    let next = lines[at + lines[at]] + 1;
    while (kind[next] === 1) next += 1;
    let behind = false;
    if (kind[next] === 2) {
      if (!insides.has(next)) {
        const corners = new Set();
        for (let i = next; kind[i] === 2; i += 1) {
          corners.add(`${p[3 * i]},${p[3 * i + 1]},${p[3 * i + 2]}`);
        }
        insides.set(next, corners);
      }
      behind = insides.get(next).has(`${p[3 * first]},${p[3 * first + 1]},${p[3 * first + 2]}`);
    }
    for (let i = 1; i <= lines[at]; i += 1) values[lines[at + i]] = behind ? 0 : 2;
  }
  pointData.addArray(DataArray.newInstance({ name: PAINT_ORDER, values, numberOfComponents: 1 }));
  return polydata;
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
        const read = withPaintOrder(reader.getOutputData(0));
        const { rest, outlines } = splitOutlines(read);
        loaded.set(file, {
          parts: splitSolid(rest),
          outlines,
          pointSize: pointSizeOf(read),
          // How many places in the order of painting the object takes up.
          pieces: read.getPointData().getArrayByName(PAINT_ORDER).getRange()[1] + 1,
        });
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
  const drawn = new Map();
  const painting = new Map();
  function newActor(polydata, renderer, solid) {
    const mapper = Mapper.newInstance();
    mapper.setInputData(polydata);
    // `first` is the place of the first piece of the object among all pieces of a frame.
    const paint = { first: 0 };
    mapper.setCustomShaderAttributes([PAINT_ORDER]);
    mapper.getViewSpecificProperties().OpenGL = { ShaderReplacements: PAINT_SHADERS };
    mapper.getViewSpecificProperties().ShadersCallbacks = [
      {
        userData: paint,
        callback: (userData, cellBO) => {
          const program = cellBO.getProgram();
          if (program.isUniformUsed('paintBase')) program.setUniformf('paintBase', userData.first);
        },
      },
    ];
    const actor = Actor.newInstance();
    actor.setMapper(mapper);
    actor.setForceOpaque(solid);
    actor.setForceTranslucent(!solid);
    painting.set(actor, paint);
    // Shading is already in the colors, by Manim's rule. vtk.js adds none of its own.
    actor.getProperty().setLighting(false);
    renderer.addActor(actor);
    return actor;
  }
  /** What draws one object: its faces and points, and a ribbon for its outlines. */
  function drawnFor(item, copy, light) {
    const lit = light ? light.position.join(',') : '';
    const key = `${item.space === 'screen'}|${copy}|${lit}|${item.file}`;
    if (!drawn.has(key)) {
      const { parts, outlines, pointSize, pieces } = loaded.get(item.file);
      const renderer = item.space === 'screen' ? screen : world;
      const made = { actors: [], bodies: [], ribbons: [], pointSize, pieces };
      for (const [part, solid] of parts) {
        const shaded = light ? shade(part, light.position) : part;
        made.bodies.push(newActor(shaded, renderer, solid));
      }
      made.actors.push(...made.bodies);
      for (const some of outlines) {
        const ribbon = newRibbon(some);
        made.ribbons.push(ribbon);
        made.actors.push(newActor(ribbon.polydata, renderer, some.solid));
      }
      drawn.set(key, made);
    }
    return drawn.get(key);
  }

  // The ribbons in the picture, and whether each one turns with the scene. The same for
  // point clouds: the actor that draws one, and how large its points are.
  let ribbons = [];
  let clouds = [];
  function layOutRibbons() {
    if (shown < 0) return;
    const state = animation.states[animation.frames[shown].state];
    const high = Math.max(container.clientHeight, 1);
    // The picture can have more pixels than the page says, on sharp screens.
    const drawnHigh = window3d.getApiSpecificRenderWindow().getSize()[1];
    // Pinned objects and labels are always seen from the front, at the size of the frame.
    const still = {
      key: `still|${state.frame[1]}|${high}`,
      direction: [0, 0, -1],
      position: null,
      thicker: () => 1,
      pixel: () => state.frame[1] / high,
      share: 1 / state.frame[1],
    };
    const direction = camera.getDirectionOfProjection();
    let turning;
    if (camera.getParallelProjection()) {
      const pixel = (2 * camera.getParallelScale()) / high;
      turning = {
        key: `parallel|${direction}|${pixel}`,
        direction,
        position: null,
        thicker: () => 1,
        pixel: () => pixel,
        share: 1 / (2 * camera.getParallelScale()),
      };
    } else {
      // Manim paints an outline equally thick wherever it is. With the camera of the
      // scene that is kept. Zooming in by hand still makes outlines thicker.
      const k = state.camera;
      const tangent = Math.tan((camera.getViewAngle() * Math.PI) / 360);
      let zoom = 1;
      if (k.projection !== 'parallel') {
        const distance = Math.hypot(...[0, 1, 2].map((i) => k.position[i] - k.focalPoint[i]));
        zoom = state.frame[1] / (2 * distance * Math.tan((k.viewAngle * Math.PI) / 360));
      }
      const distance = camera.getDistance();
      const position = camera.getPosition();
      turning = {
        key: `perspective|${direction}|${position}|${distance}|${tangent}|${zoom}|${high}`,
        direction,
        position,
        thicker: (away) => away / distance / zoom,
        pixel: (away) => (2 * Math.abs(away) * tangent) / high,
        share: 1 / (zoom * 2 * distance * tangent),
      };
    }
    for (const [ribbon, turns] of ribbons) layOutRibbon(ribbon, turns ? turning : still);
    // `share` is the part of the height of the picture that one scene unit takes up.
    for (const [actor, size, turns] of clouds) {
      const pixels = size * (turns ? turning : still).share * drawnHigh;
      actor.getProperty().setPointSize(Math.max(pixels, 1));
    }
  }

  function showFrame(index) {
    const state = animation.states[animation.frames[index].state];
    shown = index;
    world.setBackground(state.background);
    for (const made of drawn.values()) {
      for (const actor of made.actors) actor.setVisibility(false);
    }
    labels = [];
    ribbons = [];
    clouds = [];
    const copies = new Map();
    // Manim paints later objects over earlier ones.
    let painted = 0;
    state.objects.forEach((item) => {
      // The same file can be in a frame more than once.
      const copy = copies.get(item.file) || 0;
      copies.set(item.file, copy + 1);
      const made = drawnFor(item, copy, state.light);
      for (const ribbon of made.ribbons) ribbons.push([ribbon, item.space === 'world']);
      if (made.pointSize > 0) {
        for (const body of made.bodies) {
          clouds.push([body, made.pointSize, item.space === 'world']);
        }
      }
      for (const actor of made.actors) {
        actor.setVisibility(true);
        painting.get(actor).first = painted;
        if (item.space === 'billboard') {
          labels.push([actor, item.center]);
        } else {
          actor.setUserMatrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
        }
      }
      painted += made.pieces;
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
    layOutRibbons();
    world.resetCameraClippingRange();
    screen.resetCameraClippingRange();
    renderWindow.render();
  }

  const watchingCamera = camera.onModified(() => {
    faceLabels();
    layOutRibbons();
  });
  // Once someone turns or zooms the scene, their view wins over the camera of the
  // animation, whether they use a mouse, a pen or their fingers.
  const takeOver = () => follow(false);
  container.addEventListener('pointerdown', takeOver, { capture: true });
  container.addEventListener('wheel', takeOver, { capture: true, passive: true });

  let closed = false;
  window3d.resize();
  showFrame(0);

  return {
    frameCount: animation.frames.length,
    frameRate: animation.frameRate,
    duration: animation.duration,
    frame: () => shown,
    time: () => animation.frames[shown].time,
    showFrame(index) {
      if (closed) return;
      const last = animation.frames.length - 1;
      showFrame(Math.min(Math.max(Math.round(index), 0), last));
    },
    /** Look from another camera, given as in scene.json. The view is then not followed. */
    setCamera(description) {
      if (closed) return;
      follow(false);
      applyCamera({ camera: description });
      faceLabels();
      layOutRibbons();
      world.resetCameraClippingRange();
      renderWindow.render();
    },
    /** Go back to the camera of the animation. */
    resetView() {
      if (closed) return;
      follow(true);
      showFrame(shown);
    },
    isFollowingCamera: () => following,
    /** Call a function whenever the view changes hands: true if the animation has it. */
    onFollowingCamera(callback) {
      onFollowing = callback;
    },
    resize() {
      if (closed) return;
      window3d.resize();
      layOutRibbons();
      renderWindow.render();
    },
    aspectRatio: first.frame[0] / first.frame[1],
    /**
     * Stop showing the scene and give back what the viewer took: its listeners, its
     * picture in the page and its 3D drawing context. After that the viewer does nothing.
     */
    close() {
      if (closed) return;
      closed = true;
      container.removeEventListener('pointerdown', takeOver, { capture: true });
      container.removeEventListener('wheel', takeOver, { capture: true });
      watchingCamera.unsubscribe();
      const context = window3d.getApiSpecificRenderWindow().get3DContext();
      const canvas = window3d.getApiSpecificRenderWindow().getCanvas();
      window3d.delete();
      // Browsers allow only a few 3D contexts at once, and free one late by themselves.
      const lose = context && context.getExtension('WEBGL_lose_context');
      if (lose) lose.loseContext();
      if (canvas) canvas.remove();
      drawn.clear();
      painting.clear();
      loaded.clear();
    },
  };
}
