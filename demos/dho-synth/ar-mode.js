// AR hand-tracking mode: hand motion -> strike events.
//
// Modeled on web-components' convinstrument.ts. Every webcam frame, all
// tracked hand landmarks (up to 2 hands x 21 points x 3 coords) are packed
// into one flat vector. The frame-to-frame delta of that vector is a
// "hand velocity". When its L2 norm crosses a threshold (and is below a
// sanity maximum, which rejects tracking glitches), an event fires:
//
//   - the delta's *direction* is projected through a fixed random matrix
//     onto the n1 layer-1 nodes and rectified (relu), giving the strike's
//     spatial pattern -- so different gestures hit different nodes;
//   - the delta's *norm* sets how hard it is (scaled by a gain), so faster
//     motion strikes harder.
//
// After an event, a refractory period suppresses further events, so one
// gesture doesn't fire a burst of near-identical strikes.
//
// Only touches the energy/strike path; damping and tension-mod keep
// working through the normal 2D UI. Reaches the synth only through
// window.DHOSynth (set up in main.js's buildPlanes()).

import { FilesetResolver, HandLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/+esm';

const LANDMARKS_PER_HAND = 21;
const HAND_SLOTS = 2;
const SLOT_DIM = LANDMARKS_PER_HAND * 3;
const VEC_DIM = HAND_SLOTS * SLOT_DIM;

// Live-tunable via the overlay's sliders. Module-level so values survive
// leaving and re-entering AR mode within a page session.
const config = {
  threshold: 0.1, // min ||delta|| to fire an event
  maxNorm: 1.0, // ||delta|| above this is treated as a tracking glitch
  refractoryMs: 150, // dead time after an event
  gain: 8, // peak strike weight = ||delta|| * gain
};

const SLOT_COLORS = ['#3f8a7d', '#d6a53f'];
const FLASH_COLOR = '#c3693f';
const FLASH_MS = 120;

// Gaussian random (n x d) projection matrix.
function randomProjection(n, d) {
  const rows = [];
  for (let i = 0; i < n; i++) {
    const row = new Float32Array(d);
    for (let j = 0; j < d; j++) {
      // Box-Muller
      const u = 1 - Math.random();
      const v = Math.random();
      row[j] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }
    rows.push(row);
  }
  return rows;
}

let handLandmarkerPromise = null;
function getHandLandmarker() {
  if (!handLandmarkerPromise) {
    handLandmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm',
      );
      return HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        },
        numHands: HAND_SLOTS,
        runningMode: 'VIDEO',
      });
    })();
  }
  return handLandmarkerPromise;
}

// Assigns each detected hand a stable slot (by handedness), so the two
// hands don't swap halves of the vector -- which would read as a huge
// spurious delta -- when MediaPipe reorders its detections.
function assignSlots(detections) {
  const slots = new Array(HAND_SLOTS).fill(null);
  const leftovers = [];
  for (let i = 0; i < detections.landmarks.length; i++) {
    const label = detections.handedness?.[i]?.[0]?.categoryName;
    const preferred = label === 'Left' ? 0 : label === 'Right' ? 1 : -1;
    if (preferred >= 0 && slots[preferred] === null) slots[preferred] = detections.landmarks[i];
    else leftovers.push(detections.landmarks[i]);
  }
  for (const lms of leftovers) {
    const free = slots.indexOf(null);
    if (free >= 0) slots[free] = lms;
  }
  return slots;
}

let session = null;

export async function startAR(overlayEl) {
  if (session) return;

  const bridge = window.DHOSynth;
  if (!bridge) {
    console.error('ar-mode: window.DHOSynth is not available yet');
    return;
  }

  const $ = (sel) => overlayEl.querySelector(sel);
  const video = $('#ar-video');
  const canvas = $('#ar-canvas');
  const ctx = canvas.getContext('2d');
  const status = $('#ar-status');
  const meterFill = $('#ar-meter-fill');
  const meter = $('#ar-meter');
  const eventRow = $('#ar-event');

  const teardowns = [];
  let cancelled = false;
  session = {
    teardown() {
      cancelled = true;
      for (const fn of teardowns.splice(0)) fn();
    },
  };

  // --- config sliders ---------------------------------------------------
  const sliders = [
    ['#ar-threshold', 'threshold', (v) => v.toFixed(3)],
    ['#ar-max', 'maxNorm', (v) => v.toFixed(2)],
    ['#ar-refractory', 'refractoryMs', (v) => `${Math.round(v)} ms`],
    ['#ar-gain', 'gain', (v) => v.toFixed(1)],
  ];
  function updateMeterMarks() {
    meter.style.setProperty('--threshold', `${Math.min(100, (config.threshold / config.maxNorm) * 100)}%`);
  }
  for (const [sel, key, fmt] of sliders) {
    const input = $(sel);
    const label = $(`${sel}-label`);
    input.value = config[key];
    label.textContent = fmt(config[key]);
    const onInput = () => {
      config[key] = parseFloat(input.value);
      label.textContent = fmt(config[key]);
      updateMeterMarks();
    };
    input.addEventListener('input', onInput);
    teardowns.push(() => input.removeEventListener('input', onInput));
  }
  updateMeterMarks();

  // --- projection + event display ----------------------------------------
  let n1 = 0;
  let matrix = null;
  let eventCells = [];
  function rebuildProjection() {
    n1 = bridge.state.n1;
    matrix = randomProjection(n1, VEC_DIM);
    eventRow.replaceChildren();
    eventCells = [];
    for (let j = 0; j < n1; j++) {
      const cell = document.createElement('div');
      cell.className = 'ar-event-cell';
      cell.appendChild(document.createElement('div'));
      eventRow.appendChild(cell);
      eventCells.push(cell.firstChild);
    }
  }
  rebuildProjection();
  const reshuffle = $('#ar-reshuffle');
  reshuffle.addEventListener('click', rebuildProjection);
  teardowns.push(() => reshuffle.removeEventListener('click', rebuildProjection));

  function showEvent(weights) {
    const peak = Math.max(1e-9, ...weights);
    for (let j = 0; j < eventCells.length; j++) {
      eventCells[j].style.height = `${(weights[j] / peak) * 100}%`;
    }
  }

  function trigger(delta, norm) {
    const weights = new Array(n1);
    let peak = 0;
    for (let j = 0; j < n1; j++) {
      const row = matrix[j];
      let s = 0;
      for (let k = 0; k < VEC_DIM; k++) s += row[k] * delta[k];
      weights[j] = Math.max(0, s);
      peak = Math.max(peak, weights[j]);
    }
    if (peak <= 0) return false;
    const scale = (norm * config.gain) / peak;
    for (let j = 0; j < n1; j++) weights[j] *= scale;

    bridge.getWorkletNode()?.port.postMessage({ type: 'strike', weights });
    showEvent(weights);
    return true;
  }

  // --- audio, camera, tracker -------------------------------------------
  status.textContent = 'Starting…';
  await bridge.startAudio();

  const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  const stopStream = () => stream.getTracks().forEach((t) => t.stop());
  if (cancelled) {
    stopStream();
    return;
  }
  teardowns.push(stopStream);
  video.srcObject = stream;
  await new Promise((resolve) => video.addEventListener('loadeddata', resolve, { once: true }));

  status.textContent = 'Loading hand tracker…';
  const handLandmarker = await getHandLandmarker();
  if (cancelled) return;
  status.textContent = '';

  function resize() {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = overlayEl.clientWidth * dpr;
    canvas.height = overlayEl.clientHeight * dpr;
  }
  window.addEventListener('resize', resize);
  teardowns.push(() => window.removeEventListener('resize', resize));
  resize();

  // Maps normalized image coords to canvas pixels, matching the video's
  // `object-fit: cover` + mirrored (scaleX(-1)) presentation.
  function toCanvas(lm) {
    const W = canvas.width;
    const H = canvas.height;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const s = Math.max(W / vw, H / vh);
    const offX = (W - vw * s) / 2;
    const offY = (H - vh * s) / 2;
    return [W - (lm.x * vw * s + offX), lm.y * vh * s + offY];
  }

  // --- main loop ----------------------------------------------------------
  let prev = new Float32Array(VEC_DIM);
  let prevPresent = new Array(HAND_SLOTS).fill(false);
  const delta = new Float32Array(VEC_DIM);
  let lastVideoTime = -1;
  let lastEventAt = -Infinity;
  let rafHandle = null;

  function frame() {
    rafHandle = requestAnimationFrame(frame);
    if (bridge.state.n1 !== n1) rebuildProjection();
    if (video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;

    const now = performance.now();
    const detections = handLandmarker.detectForVideo(video, now);
    const slots = assignSlots(detections);

    const cur = new Float32Array(VEC_DIM);
    const present = slots.map((s) => s !== null);
    delta.fill(0);
    let sq = 0;
    for (let h = 0; h < HAND_SLOTS; h++) {
      const lms = slots[h];
      if (!lms) continue;
      const base = h * SLOT_DIM;
      for (let i = 0; i < LANDMARKS_PER_HAND; i++) {
        const o = base + i * 3;
        cur[o] = lms[i].x;
        cur[o + 1] = lms[i].y;
        cur[o + 2] = lms[i].z;
      }
      // A hand that just appeared has no previous position; leave its
      // part of the delta at zero rather than reading entry as motion.
      if (!prevPresent[h]) continue;
      for (let k = base; k < base + SLOT_DIM; k++) {
        delta[k] = cur[k] - prev[k];
        sq += delta[k] * delta[k];
      }
    }
    const norm = Math.sqrt(sq);
    prev = cur;
    prevPresent = present;

    let fired = false;
    const refractory = now - lastEventAt < config.refractoryMs;
    if (!refractory && norm > config.threshold && norm < config.maxNorm) {
      fired = trigger(delta, norm);
      if (fired) lastEventAt = now;
    }

    meterFill.style.width = `${Math.min(100, (norm / config.maxNorm) * 100)}%`;
    meterFill.classList.toggle('refractory', now - lastEventAt < config.refractoryMs);

    // landmarks
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const flashing = now - lastEventAt < FLASH_MS;
    const r = 4 * (window.devicePixelRatio || 1);
    for (let h = 0; h < HAND_SLOTS; h++) {
      const lms = slots[h];
      if (!lms) continue;
      ctx.fillStyle = flashing ? FLASH_COLOR : SLOT_COLORS[h];
      for (const lm of lms) {
        const [x, y] = toCanvas(lm);
        ctx.beginPath();
        ctx.arc(x, y, flashing ? r * 1.6 : r, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }

  frame();
  teardowns.push(() => cancelAnimationFrame(rafHandle));
}

export function stopAR() {
  if (!session) return;
  session.teardown();
  session = null;
}
