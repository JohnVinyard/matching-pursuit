// AR hand-tracking mode. Two hands, two jobs:
//
// TRIGGER HAND (modeled on web-components' convinstrument.ts): its 21
// landmarks are packed into one flat vector each frame. When the L2 norm of
// the frame-to-frame delta crosses a threshold (and is below a sanity max,
// which rejects tracking glitches), a strike fires:
//   - the delta's *direction* goes through a fixed random matrix onto the
//     n1 layer-1 nodes, rectified (relu) -- the strike's spatial pattern;
//   - the delta's *norm* (x gain) sets how hard it is: the strike's
//     weights are scaled to *sum* to norm * gain. A click on the energy
//     plane is a tent whose weights sum to 1.6 (STRIKE_PEAK in main.js);
//     normalizing the sum rather than the peak keeps a random pattern,
//     which spreads over roughly half the nodes, from delivering many
//     times a click's energy -- more so the larger n1 is.
// A refractory period after each strike suppresses near-duplicate events.
//
// Strikes only make sense in 'impulse' (pluck) mode. The continuous modes
// (sustained, bow/pulse, wind/noise) only respond to held 'excite' weights,
// so in those the trigger hand drives a continuous, bow-like signal
// instead: every frame,
//   - pattern = relu(|M . delta| - mean): the *absolute* projection, so
//     moving back and forth along one axis keeps the same pattern (a bow
//     stroke and its return hit the same strings) while the axis/shape of
//     the motion selects which nodes;
//   - level = (||delta|| - floor) * bow gain, the pattern scaled to sum to
//     that (a held press on the energy plane sums to 1.6); the floor
//     swallows tracker jitter so a still hand is silent;
//   - smoothed per node with a fast attack and a slower (configurable)
//     release, so the sound swells with motion and dies away after it.
// A trained resonator ('learned') gets both: its excitation mixes a strike
// share with noise/bow shares.
//
// MOD HAND: continuously drives either damping or tension-mod (toggled), on
// both layers. Each finger gets an "openness" in [0, 1] -- 0 when curled
// into a loose fist, 1 when fully extended -- and a fixed random
// non-negative pattern over all n1 + n2 nodes. The output is the
// openness-weighted sum of those patterns, so a fist applies nothing, and
// opening particular fingers fades in their particular node patterns.
//
// The 2D UI is hidden behind the overlay while this runs; on exit (or when
// the mod hand leaves the frame) the modulation is zeroed. Reaches the synth
// only through window.DHOSynth (set up in main.js's buildPlanes()).

import { FilesetResolver, HandLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/+esm';

const LANDMARKS = 21;
const VEC_DIM = LANDMARKS * 3;

// MediaPipe landmark indices.
const WRIST = 0;
const MIDDLE_MCP = 9;
// [tip, reference] per finger. Openness is ||tip - reference|| / palm size,
// palm size = ||wrist - middle MCP||. Fingers measure from the wrist; the
// thumb measures from the index MCP (the thumb tip sits near the wrist
// distance-wise even when extended, but it's far from the index knuckle).
const FINGERS = [
  { name: 'thumb', tip: 4, ref: 5, closed: 0.55, open: 1.0 },
  { name: 'index', tip: 8, ref: WRIST, closed: 1.1, open: 1.85 },
  { name: 'middle', tip: 12, ref: WRIST, closed: 1.1, open: 1.9 },
  { name: 'ring', tip: 16, ref: WRIST, closed: 1.05, open: 1.8 },
  { name: 'pinky', tip: 20, ref: WRIST, closed: 1.0, open: 1.6 },
];

// Live-tunable via the overlay's controls. Module-level so values survive
// leaving and re-entering AR mode within a page session.
const config = {
  threshold: 0.1, // min ||delta|| to fire a strike
  maxNorm: 1.0, // ||delta|| above this is treated as a tracking glitch
  refractoryMs: 150, // dead time after a strike
  gain: 5, // sum of strike weights = ||delta|| * gain (a click sums to 1.6)
  bowGain: 20, // sum of continuous excite weights = (||delta|| - floor) * bowGain
  bowFloor: 0.01, // ||delta|| below this counts as a still hand
  bowAttackMs: 30, // continuous excite rise time constant
  bowReleaseMs: 250, // continuous excite fall time constant
  modGain: 1.6, // peak mod weight with the hand fully open (UI planes peak at 1.6)
  modSmoothing: 0.5, // EMA factor on finger openness, 0 = none
  modTarget: 'dampen', // 'dampen' | 'tensionmod' (worklet message types)
  triggerHand: 'Right', // MediaPipe handedness label of the trigger hand
};

// style-guide palette marks (fixed, not theme-dependent -- drawn over video)
const TRIGGER_COLOR = '#f2a3b8'; // blush (energy plane mark)
const MOD_COLOR = '#f0b51e'; // saffron (tension-mod plane mark)
const FLASH_COLOR = '#e4482a'; // vermilion
const FLASH_MS = 120;

function gaussian() {
  const u = 1 - Math.random();
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// Gaussian random (n x d) projection matrix.
function randomProjection(n, d) {
  return Array.from({ length: n }, () => Float32Array.from({ length: d }, gaussian));
}

// One non-negative random pattern over n nodes per finger, scaled so that
// all five fingers fully open peak at exactly 1.
function fingerPatterns(n) {
  const patterns = FINGERS.map(() => Float32Array.from({ length: n }, () => Math.max(0, gaussian())));
  let peak = 0;
  for (let j = 0; j < n; j++) {
    let s = 0;
    for (const p of patterns) s += p[j];
    peak = Math.max(peak, s);
  }
  for (const p of patterns) for (let j = 0; j < n; j++) p[j] /= peak || 1;
  return patterns;
}

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

// Per-finger openness in [0, 1]. Uses world landmarks (metric, isotropic),
// so the ratios don't depend on the video's aspect ratio or hand distance.
function fingerOpenness(world) {
  const palm = dist(world[WRIST], world[MIDDLE_MCP]) || 1e-6;
  return FINGERS.map((f) => {
    const ratio = dist(world[f.tip], world[f.ref]) / palm;
    return Math.min(1, Math.max(0, (ratio - f.closed) / (f.open - f.closed)));
  });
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
        numHands: 2,
        runningMode: 'VIDEO',
      });
    })();
  }
  return handLandmarkerPromise;
}

// Splits detections into { trigger, mod }, each { landmarks, world } or
// null, by handedness. If both hands get the same label (MediaPipe does
// this occasionally), the first is the trigger hand.
function assignRoles(detections) {
  const roles = { trigger: null, mod: null };
  const leftovers = [];
  for (let i = 0; i < detections.landmarks.length; i++) {
    const hand = { landmarks: detections.landmarks[i], world: detections.worldLandmarks[i] };
    const label = detections.handedness?.[i]?.[0]?.categoryName;
    const role = label === config.triggerHand ? 'trigger' : label ? 'mod' : null;
    if (role && !roles[role]) roles[role] = hand;
    else leftovers.push(hand);
  }
  for (const hand of leftovers) {
    if (!roles.trigger) roles.trigger = hand;
    else if (!roles.mod) roles.mod = hand;
  }
  return roles;
}

function makeBars(container, n, className) {
  container.replaceChildren();
  const fills = [];
  for (let j = 0; j < n; j++) {
    const cell = document.createElement('div');
    cell.className = className;
    const fill = document.createElement('div');
    cell.appendChild(fill);
    container.appendChild(cell);
    fills.push(fill);
  }
  return fills;
}

function setBars(fills, values, peak) {
  for (let j = 0; j < fills.length; j++) {
    fills[j].style.height = `${Math.min(100, ((values[j] ?? 0) / (peak || 1)) * 100)}%`;
  }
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

  const teardowns = [];
  let cancelled = false;
  session = {
    teardown() {
      cancelled = true;
      for (const fn of teardowns.splice(0)) fn();
    },
  };
  const listen = (el, type, fn) => {
    el.addEventListener(type, fn);
    teardowns.push(() => el.removeEventListener(type, fn));
  };

  // trigger-hand / loop state (declared up front: the toggles touch it)
  let prev = new Float32Array(VEC_DIM);
  let prevPresent = false;
  const delta = new Float32Array(VEC_DIM);
  let lastVideoTime = -1;
  let lastEventAt = -Infinity;
  let rafHandle = null;

  // --- sliders ----------------------------------------------------------
  const sliders = [
    ['#ar-threshold', 'threshold', (v) => v.toFixed(3)],
    ['#ar-max', 'maxNorm', (v) => v.toFixed(2)],
    ['#ar-refractory', 'refractoryMs', (v) => `${Math.round(v)} ms`],
    ['#ar-gain', 'gain', (v) => v.toFixed(1)],
    ['#ar-bow-gain', 'bowGain', (v) => v.toFixed(1)],
    ['#ar-bow-floor', 'bowFloor', (v) => v.toFixed(3)],
    ['#ar-bow-release', 'bowReleaseMs', (v) => `${Math.round(v)} ms`],
    ['#ar-mod-gain', 'modGain', (v) => v.toFixed(2)],
  ];
  function updateMeterMarks() {
    meter.style.setProperty('--threshold', `${Math.min(100, (config.threshold / config.maxNorm) * 100)}%`);
  }
  for (const [sel, key, fmt] of sliders) {
    const input = $(sel);
    const label = $(`${sel}-label`);
    input.value = config[key];
    label.textContent = fmt(config[key]);
    listen(input, 'input', () => {
      config[key] = parseFloat(input.value);
      label.textContent = fmt(config[key]);
      updateMeterMarks();
    });
  }
  updateMeterMarks();

  // --- modulation output ------------------------------------------------
  function sendMod(type, w1, w2) {
    const node = bridge.getWorkletNode();
    if (!node) return;
    node.port.postMessage({ type, layer: 1, weights: w1 });
    node.port.postMessage({ type, layer: 2, weights: w2 });
  }
  function zeroMod(type) {
    sendMod(type, new Array(bridge.state.n1).fill(0), new Array(bridge.state.n2).fill(0));
  }
  teardowns.push(() => {
    zeroMod('dampen');
    zeroMod('tensionmod');
    bridge.getWorkletNode()?.port.postMessage({ type: 'excite', weights: new Array(bridge.state.n1).fill(0) });
  });

  // --- continuous (bow) excite -----------------------------------------
  // bowTarget is set on each video frame from the trigger hand's motion;
  // bowLevel follows it every animation frame through a one-pole filter
  // (attack when rising, release when falling) and is sent as 'excite'.
  // Sent every frame while non-zero, then one final all-zero message.
  let bowTarget = new Float32Array(0);
  let bowLevel = new Float32Array(0);
  let bowActive = false;
  let lastTick = performance.now();
  function tickBow(now) {
    const dt = now - lastTick;
    lastTick = now;
    if (!bowActive) return;
    const up = 1 - Math.exp(-dt / Math.max(1, config.bowAttackMs));
    const down = 1 - Math.exp(-dt / Math.max(1, config.bowReleaseMs));
    let peak = 0;
    for (let j = 0; j < bowLevel.length; j++) {
      const d = bowTarget[j] - bowLevel[j];
      bowLevel[j] += d * (d > 0 ? up : down);
      peak = Math.max(peak, bowLevel[j], bowTarget[j]);
    }
    if (peak < 1e-3) {
      bowLevel.fill(0);
      bowActive = false;
    }
    bridge.getWorkletNode()?.port.postMessage({ type: 'excite', weights: Array.from(bowLevel) });
  }
  function setBowTarget(delta, norm) {
    const level = Math.max(0, norm - config.bowFloor) * config.bowGain;
    if (level <= 0) {
      bowTarget.fill(0);
      return;
    }
    let mean = 0;
    for (let j = 0; j < n1; j++) {
      const row = matrix[j];
      let s = 0;
      for (let k = 0; k < VEC_DIM; k++) s += row[k] * delta[k];
      bowTarget[j] = Math.abs(s);
      mean += bowTarget[j];
    }
    mean /= n1;
    let total = 0;
    for (let j = 0; j < n1; j++) {
      bowTarget[j] = Math.max(0, bowTarget[j] - mean);
      total += bowTarget[j];
    }
    if (total <= 0) {
      bowTarget.fill(0);
      return;
    }
    for (let j = 0; j < n1; j++) bowTarget[j] *= level / total;
    bowActive = true;
  }

  // --- toggles ----------------------------------------------------------
  const modBtn = $('#ar-mod-target');
  const swapBtn = $('#ar-swap');
  const MOD_LABELS = { dampen: 'Damping', tensionmod: 'Tension mod' };
  function renderToggles() {
    modBtn.textContent = `Mod hand: ${MOD_LABELS[config.modTarget]}`;
    swapBtn.textContent = `Trigger hand: ${config.triggerHand}`;
  }
  function toggleModTarget() {
    zeroMod(config.modTarget);
    config.modTarget = config.modTarget === 'dampen' ? 'tensionmod' : 'dampen';
    renderToggles();
  }
  function swapHands() {
    zeroMod(config.modTarget);
    config.triggerHand = config.triggerHand === 'Right' ? 'Left' : 'Right';
    prevPresent = false; // the trigger hand's history now belongs to the other hand
    openness.fill(0);
    renderToggles();
  }
  // Show/hide the controls panel (only offered on small screens -- see
  // #ar-panel-toggle in index.html). Starts hidden on every entry so the
  // camera view is clear; H toggles it too.
  const panel = $('#ar-panel');
  const panelToggle = $('#ar-panel-toggle');
  function setPanelOpen(open) {
    panel.classList.toggle('collapsed', !open);
    panelToggle.textContent = open ? 'Hide controls' : 'Show controls';
    panelToggle.setAttribute('aria-expanded', String(open));
  }
  setPanelOpen(false);
  listen(panelToggle, 'click', () => setPanelOpen(panel.classList.contains('collapsed')));
  listen(modBtn, 'click', toggleModTarget);
  listen(swapBtn, 'click', swapHands);
  // keyboard shortcuts, since both hands are busy in front of the camera
  listen(window, 'keydown', (e) => {
    if (e.target instanceof HTMLInputElement) return;
    if (e.key === 'm' || e.key === 'M') toggleModTarget();
    else if (e.key === 's' || e.key === 'S') swapHands();
    else if (e.key === 'h' || e.key === 'H') setPanelOpen(panel.classList.contains('collapsed'));
  });
  renderToggles();

  // --- projections + displays -------------------------------------------
  let n1 = 0;
  let n2 = 0;
  let matrix = null;
  let patterns = null;
  let eventBars = [];
  let modBars1 = [];
  let modBars2 = [];
  const fingerBars = makeBars($('#ar-fingers'), FINGERS.length, 'ar-bar');
  const openness = new Array(FINGERS.length).fill(0);

  function rebuildProjections() {
    n1 = bridge.state.n1;
    n2 = bridge.state.n2;
    matrix = randomProjection(n1, VEC_DIM);
    patterns = fingerPatterns(n1 + n2);
    bowTarget = new Float32Array(n1);
    bowLevel = new Float32Array(n1);
    bowActive = true; // flush a zero message at the new size
    eventBars = makeBars($('#ar-event'), n1, 'ar-bar');
    modBars1 = makeBars($('#ar-mod1'), n1, 'ar-bar mod');
    modBars2 = makeBars($('#ar-mod2'), n2, 'ar-bar mod');
  }
  rebuildProjections();
  listen($('#ar-reshuffle'), 'click', rebuildProjections);

  function trigger(delta, norm) {
    const weights = new Array(n1);
    let total = 0;
    for (let j = 0; j < n1; j++) {
      const row = matrix[j];
      let s = 0;
      for (let k = 0; k < VEC_DIM; k++) s += row[k] * delta[k];
      weights[j] = Math.max(0, s);
      total += weights[j];
    }
    if (total <= 0) return false;
    const scale = (norm * config.gain) / total;
    for (let j = 0; j < n1; j++) weights[j] *= scale;

    bridge.sendStrike(weights); // via main.js, so it can be recorded
    setBars(eventBars, weights, Math.max(...weights));
    return true;
  }

  function modulate(hand) {
    if (hand) {
      const target = fingerOpenness(hand.world);
      const a = config.modSmoothing;
      for (let i = 0; i < openness.length; i++) openness[i] = a * openness[i] + (1 - a) * target[i];
    } else {
      openness.fill(0);
    }
    const weights = new Array(n1 + n2).fill(0);
    for (let i = 0; i < FINGERS.length; i++) {
      const f = openness[i] * config.modGain;
      if (f === 0) continue;
      const p = patterns[i];
      for (let j = 0; j < weights.length; j++) weights[j] += f * p[j];
    }
    const w1 = weights.slice(0, n1);
    const w2 = weights.slice(n1);
    sendMod(config.modTarget, w1, w2);
    setBars(fingerBars, openness, 1);
    setBars(modBars1, w1, config.modGain);
    setBars(modBars2, w2, config.modGain);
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
  listen(window, 'resize', resize);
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

  function drawHand(lms, color, radius) {
    ctx.fillStyle = color;
    for (const lm of lms) {
      const [x, y] = toCanvas(lm);
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  // --- main loop ----------------------------------------------------------
  const eventControls = $('#ar-event-controls');
  const bowControls = $('#ar-bow-controls');
  const modeLabel = $('#ar-drive-mode');
  let shownMode = '';
  function showModeControls(events, continuous) {
    const key = `${events}:${continuous}`;
    if (key === shownMode) return;
    shownMode = key;
    eventControls.hidden = !events;
    bowControls.hidden = !continuous;
    modeLabel.textContent = events && continuous ? 'strikes + continuous' : events ? 'strikes' : 'continuous';
    meter.classList.toggle('no-threshold', !events);
  }


  function frame() {
    rafHandle = requestAnimationFrame(frame);
    if (bridge.state.n1 !== n1 || bridge.state.n2 !== n2) rebuildProjections();
    tickBow(performance.now());
    if (bowActive) setBars(eventBars, bowLevel, Math.max(...bowLevel));
    if (video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;

    const now = performance.now();
    const roles = assignRoles(handLandmarker.detectForVideo(video, now));

    // trigger hand
    let norm = 0;
    delta.fill(0);
    if (roles.trigger) {
      const lms = roles.trigger.landmarks;
      const cur = new Float32Array(VEC_DIM);
      for (let i = 0; i < LANDMARKS; i++) {
        cur[i * 3] = lms[i].x;
        cur[i * 3 + 1] = lms[i].y;
        cur[i * 3 + 2] = lms[i].z;
      }
      // a hand that just appeared has no previous position; don't read
      // its entry into the frame as motion
      if (prevPresent) {
        let sq = 0;
        for (let k = 0; k < VEC_DIM; k++) {
          delta[k] = cur[k] - prev[k];
          sq += delta[k] * delta[k];
        }
        norm = Math.sqrt(sq);
      }
      prev = cur;
    }
    prevPresent = roles.trigger !== null;

    // which kind(s) of drive the current excitation mode responds to
    const mode = bridge.state.excitationMode;
    const events = mode === 'impulse' || mode === 'learned';
    const continuous = mode !== 'impulse';
    showModeControls(events, continuous);

    const glitch = norm >= config.maxNorm;
    if (events && !glitch && now - lastEventAt >= config.refractoryMs && norm > config.threshold) {
      if (trigger(delta, norm)) lastEventAt = now;
    }
    // a glitch frame holds the previous target rather than reading as motion
    if (!continuous) bowTarget.fill(0);
    else if (!glitch) setBowTarget(delta, norm);
    meterFill.style.width = `${Math.min(100, (norm / config.maxNorm) * 100)}%`;
    meterFill.classList.toggle('refractory', now - lastEventAt < config.refractoryMs);

    // mod hand
    modulate(roles.mod);

    // landmarks
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const r = 4 * (window.devicePixelRatio || 1);
    if (roles.trigger) {
      const flashing = now - lastEventAt < FLASH_MS;
      drawHand(roles.trigger.landmarks, flashing ? FLASH_COLOR : TRIGGER_COLOR, flashing ? r * 1.6 : r);
    }
    if (roles.mod) drawHand(roles.mod.landmarks, MOD_COLOR, r);
  }

  frame();
  teardowns.push(() => cancelAnimationFrame(rafHandle));
}

export function stopAR() {
  if (!session) return;
  session.teardown();
  session = null;
}
