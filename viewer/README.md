# Web viewer

The page that ManimVTK writes next to its exports. It shows `scene.json` and
`animation.json` with [vtk.js](https://kitware.github.io/vtk-js/).

- `src/viewer.js` knows how Manim looks at a scene: its camera, objects pinned to the
  screen, labels that face the viewer, and outlines that are as thick as Manim paints
  them. It has no page of its own, so other sites can use it.
- `src/page.js` and `src/page.html` are the page: where the data comes from, the
  controls, and the messages.

## Using it on another page

```js
import { open } from './viewer.js';

const viewer = await open(element, { data, load });
viewer.showFrame(10);
viewer.close();
```

`data` is the content of `scene.json` or `animation.json`, and `load(file)` returns the
bytes of one `.vtp` file. `close()` removes the picture from the page and gives back the
listeners and the 3D drawing context of the viewer. Browsers allow only a few such
contexts at once, so close a viewer before you open many others.

## Building

```bash
cd viewer
npm ci
npm run build
```

This writes `page.min.js`, `page.html` and `THIRD_PARTY_LICENSES.txt` to
`manimvtk/vtk/viewer/`. Commit them together with the change to the source. A test fails
if they are out of date.
