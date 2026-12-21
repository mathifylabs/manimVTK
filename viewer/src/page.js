// The page around the viewer: where the data comes from, the controls, and messages.

import { open, ViewerError } from './viewer.js';

const $ = (id) => document.getElementById(id);

function fail(error) {
  const known = error instanceof ViewerError;
  $('message').hidden = false;
  $('message-text').textContent = known
    ? error.message
    : `Something went wrong while showing this scene. ${error && error.message ? error.message : error}`;
  $('stage').hidden = true;
  $('controls').hidden = true;
  $('loading').hidden = true;
  window.manimvtkViewer = { error: $('message-text').textContent };
  if (!known) console.error(error);
}

function fromBase64(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

/** The scene, either packed into this page or in the files next to it. */
async function source() {
  const packed = $('manimvtk-data');
  if (packed) {
    let content;
    try {
      content = JSON.parse(packed.textContent);
    } catch (error) {
      throw new ViewerError('The scene inside this page is damaged. Export it again.');
    }
    return {
      data: content.data,
      load: async (file) => {
        if (!(file in content.files)) throw new Error('It is not part of this page.');
        return fromBase64(content.files[file]);
      },
    };
  }

  const name = document.documentElement.dataset.source;
  const help =
    window.location.protocol === 'file:'
      ? ' Browsers do not let a page that was opened by double-click read other files. ' +
        'Put the folder on a web server, or export a self-contained page with ' +
        '--vtk-viewer embedded.'
      : '';
  const read = async (file) => {
    let response;
    try {
      response = await fetch(file);
    } catch (error) {
      throw new ViewerError(`Could not load ${file}.${help}`);
    }
    if (!response.ok) {
      throw new ViewerError(
        `Could not load ${file} (the server answered ${response.status}). ` +
          'It has to stay next to this page.'
      );
    }
    return response;
  };
  let data;
  try {
    data = await (await read(name)).json();
  } catch (error) {
    if (error instanceof ViewerError) throw error;
    throw new ViewerError(`${name} is damaged. Export the scene again.`);
  }
  return { data, load: async (file) => (await read(file)).arrayBuffer() };
}

function clock(seconds) {
  const whole = Math.floor(seconds);
  const tenths = Math.floor((seconds - whole) * 10);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}.${tenths}`;
}

async function start() {
  const viewer = await open($('view'), await source());

  const stage = $('stage');
  stage.style.aspectRatio = String(viewer.aspectRatio);
  // As large as fits, with the proportions of Manim's frame.
  const fit = () => {
    const room = $('controls').hidden ? 0 : $('controls').offsetHeight;
    const height = Math.max(window.innerHeight - room, 100);
    stage.style.width = `${Math.min(window.innerWidth, height * viewer.aspectRatio)}px`;
    viewer.resize();
  };

  const slider = $('slider');
  const play = $('play');
  const last = viewer.frameCount - 1;
  let playing = false;
  let startedAt = 0;
  let startedFrom = 0;

  const show = (index) => {
    viewer.showFrame(index);
    slider.value = String(viewer.frame());
    $('time').textContent = `${clock(viewer.time())} / ${clock(viewer.duration)}`;
    slider.setAttribute('aria-valuetext', `${clock(viewer.time())} of ${clock(viewer.duration)}`);
  };
  const setPlaying = (on) => {
    playing = on;
    play.textContent = on ? 'Pause' : 'Play';
    play.setAttribute('aria-pressed', String(on));
    if (on) {
      // Playing means watching the animation as it was made, camera included. Whoever
      // turns the scene while it plays takes over again.
      viewer.resetView();
      if (viewer.frame() >= last) show(0);
      startedAt = performance.now();
      startedFrom = viewer.frame();
      requestAnimationFrame(tick);
    }
  };
  // The frame to show follows the clock, so that slow drawing skips frames instead of
  // slowing the animation down.
  function tick(now) {
    if (!playing) return;
    const index = startedFrom + Math.floor(((now - startedAt) / 1000) * viewer.frameRate);
    if (index >= last) {
      show(last);
      setPlaying(false);
      return;
    }
    if (index !== viewer.frame()) show(index);
    requestAnimationFrame(tick);
  }

  if (viewer.frameCount > 1) {
    $('controls').hidden = false;
    slider.max = String(last);
    play.addEventListener('click', () => setPlaying(!playing));
    slider.addEventListener('input', () => {
      setPlaying(false);
      show(Number(slider.value));
    });
  }
  // The button is only there while the view is not the one of the animation. During an
  // animation it says so, because the picture may otherwise seem to stand still.
  const reset = $('reset');
  reset.textContent = viewer.frameCount > 1 ? 'Follow animation camera' : 'Reset view';
  reset.addEventListener('click', () => viewer.resetView());
  viewer.onFollowingCamera((following) => {
    reset.hidden = following;
  });
  window.addEventListener('resize', fit);

  $('loading').hidden = true;
  fit();
  show(0);

  // For other scripts and for tests.
  window.manimvtkViewer = {
    ready: true,
    frameCount: viewer.frameCount,
    frameRate: viewer.frameRate,
    frame: viewer.frame,
    showFrame: (index) => {
      setPlaying(false);
      show(index);
    },
    duration: viewer.duration,
    play: () => setPlaying(true),
    pause: () => setPlaying(false),
    isPlaying: () => playing,
    resetView: viewer.resetView,
    setCamera: viewer.setCamera,
    isFollowingCamera: viewer.isFollowingCamera,
    close: () => {
      setPlaying(false);
      viewer.close();
    },
  };
}

start().catch(fail);
