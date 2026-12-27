let audioCtx = null;
let workletNode = null;
let analyser = null;
let canvasCtx = null;
let convolverNode = null;
let dryGain = null;
let wetGain = null;

const DEFAULT_EXCITATION_MODE = 'impulse'; // strike/pluck

const state = {
  n1: 16,
  n2: 16,
  sparsity: 0.5,
  strategy: 'random',
  excitationMode: DEFAULT_EXCITATION_MODE,
  pulseRate: 100,
  // mirrors of the masterGain/modDepth AudioParams, whose own .value is
  // stale until the (possibly suspended) context next renders
  volume: 0.6,
  modDepth: 1,
  reverb: { file: null, mix: 0, loading: false },
  // meta control over skewedDampLambda's sampling range (see
  // effectiveDampLambdaRange below) -- only affects future randomization,
  // not whatever's currently playing. 0 = DAMP_LAMBDA_RANGE/DAMP_SKEW's own
  // defaults; -1 shifts the whole range toward longer sustains, +1 toward
  // shorter, more percussive decays.
  dampBias: 0,
};

// A single-IR convolution reverb (rather than mixing many, as parallel.py's
// NeuralReverb does) -- one impulse response is picked at random per
// randomization, with a random wet/dry mix. Individual objects in this public
// bucket are fetchable (with CORS enabled) even though listing the bucket
// itself is not.
const REVERB_BASE_URL = 'https://matching-pursuit-reverbs.s3.amazonaws.com/';
const REVERB_FILES = [
  'Block Inside.wav', 'Bottle Hall.wav', 'Cement Blocks 1.wav', 'Cement Blocks 2.wav',
  'Chateau de Logne, Outside.wav', 'Conic Long Echo Hall.wav', 'Deep Space.wav',
  'Derlon Sanctuary.wav', 'Direct Cabinet N1.wav', 'Direct Cabinet N2.wav',
  'Direct Cabinet N3.wav', 'Direct Cabinet N4.wav', 'Five Columns Long.wav',
  'Five Columns.wav', 'French 18th Century Salon.wav', 'Going Home.wav',
  'Greek 7 Echo Hall.wav', 'Highly Damped Large Room.wav', 'In The Silo Revised.wav',
  'In The Silo.wav', 'Large Bottle Hall.wav', 'Large Long Echo Hall.wav',
  'Large Wide Echo Hall.wav', 'Masonic Lodge.wav', 'Musikvereinsaal.wav',
  'Narrow Bumpy Space.wav', 'Nice Drum Room.wav', 'On a Star.wav', 'Parking Garage.wav',
  'Rays.wav', 'Right Glass Triangle.wav', 'Ruby Room.wav', 'Scala Milan Opera Hall.wav',
  'Small Drum Room.wav', 'Small Prehistoric Cave.wav', 'St Nicolaes Church.wav',
  'Trig Room.wav', 'Vocal Duo.wav',
];

const reverbBufferCache = new Map(); // filename -> Promise<AudioBuffer>

function loadReverbBuffer(file) {
  if (!reverbBufferCache.has(file)) {
    const url = REVERB_BASE_URL + encodeURIComponent(file);
    reverbBufferCache.set(
      file,
      fetch(url)
        .then((r) => r.arrayBuffer())
        .then((buf) => audioCtx.decodeAudioData(buf)),
    );
  }
  return reverbBufferCache.get(file);
}

function applyReverbMix(mix) {
  if (!dryGain || !wetGain) return;
  dryGain.gain.setValueAtTime(1 - mix, audioCtx.currentTime);
  wetGain.gain.setValueAtTime(mix, audioCtx.currentTime);
}

let reverbGeneration = 0;

// Loads a specific IR + mix (used both by randomizeReverb below and by
// restoring an exact reverb choice from a shared link). Buffers are cached
// by filename so re-picking a previously-heard IR is instant; only
// first-time picks incur a network fetch.
async function applyReverbSelection(file, mix) {
  if (!convolverNode) return; // audio graph not built yet (see ensureAudio)
  const myGen = ++reverbGeneration;

  state.reverb = { file, mix, loading: true, error: false };
  applyReverbMix(mix);
  renderReverbInfo();

  try {
    const buffer = await loadReverbBuffer(file);
    if (myGen !== reverbGeneration) return; // a newer selection beat us here
    convolverNode.buffer = buffer;
    state.reverb.loading = false;
    renderReverbInfo();
  } catch (err) {
    console.error('Failed to load reverb IR:', file, err);
    reverbBufferCache.delete(file); // don't cache the failure -- let a later pick retry
    if (myGen !== reverbGeneration) return;
    state.reverb.loading = false;
    state.reverb.error = true;
    renderReverbInfo();
  }
}

// Picks a random impulse response + wet/dry mix.
function randomizeReverb() {
  const file = REVERB_FILES[Math.floor(Math.random() * REVERB_FILES.length)];
  const mix = uniform(0, 0.7);
  return applyReverbSelection(file, mix);
}

function uniform(lo, hi) {
  return lo + Math.random() * (hi - lo);
}

// dampLambda is a continuous-time decay rate (1/sec, see stepNode's
// alpha/beta discretization): low values (~0.3, ~3.3s time constant) give
// long sustains, high values (~80, ~12ms time constant) give sharp,
// percussive hits.
const DAMP_LAMBDA_RANGE = [0.3, 80];

// Skews sampling toward the fast/percussive end of DAMP_LAMBDA_RANGE, with
// long sustains as an increasingly rare "long tail" -- roughly how decay
// times are distributed among real physical objects (most things damp out
// quickly when struck; only a few, like a bell or a taut string, ring for a
// long time). Draws a uniform(0,1) value, raises it to DAMP_SKEW (>1
// concentrates mass near 0), then maps 0 -> the fast end and 1 -> the slow
// end of the log-scaled range, so small (common) values land near fast decay
// and only rare draws near 1 reach all the way to a multi-second sustain.
// At DAMP_SKEW=2, roughly 76% of draws decay within 300ms, but ~11% still
// sustain past a second, and the full multi-second range stays reachable.
const DAMP_SKEW = 2;

function skewedDampLambda([lo, hi], skew) {
  const logLo = Math.log10(lo);
  const logHi = Math.log10(hi);
  const t = Math.pow(Math.random(), skew);
  return Math.pow(10, logHi - t * (logHi - logLo));
}

// How far (in decades of decay rate) the "Decay bias" meta-control (state.
// dampBias, -1..1) can shift DAMP_LAMBDA_RANGE at its extremes -- a "meta"
// control over randomization itself, rather than a per-node parameter:
// every node's dampLambda in the *next* randomize() still gets its own
// independent draw from skewedDampLambda (so decay times keep varying node
// to node), but the range that draw comes from is shifted up or down as a
// whole. Even very long tails are still reachable at dampBias=+1 (and vice
// versa at -1) -- this biases the odds, it doesn't hard-clip them.
const DAMP_BIAS_DECADES = 1.5;

function effectiveDampLambdaRange() {
  const factor = Math.pow(10, state.dampBias * DAMP_BIAS_DECADES);
  return [DAMP_LAMBDA_RANGE[0] * factor, DAMP_LAMBDA_RANGE[1] * factor];
}

// `gain` feeds each layer-2 node's own tanh saturation (see the processor's
// per-node `Math.tanh(z2 * node.gain)`), matching parallel.py's
// `instrument.gains`. It's randomized across a range that spans clean
// (< 1, rarely saturating) to hard-driven (> 1, saturates most of the time,
// adding buzzy harmonics) so nodes differ in harmonic character, not just
// pitch/decay. Overall loudness-vs-node-count is normalized separately in the
// processor's final mix, so this doesn't need a 1/n compensation term.
const FILTER_TAPS = 32;

// Rather than drawing all FILTER_TAPS taps directly (iid random taps give a
// flat, "wide-band" spectrum on average), only FILTER_TAPS_LOW taps are ever
// drawn at random; the full FILTER_TAPS-length kernel is reached by zero-
// padding *in the frequency domain* and transforming back, exactly as
// `compute_filters`/`fft_resample(is_lowest_band=True)` do in parallel.py.
// The forward real-FFT of FILTER_TAPS_LOW random taps only ever populates
// the lowest floor(FILTER_TAPS_LOW/2)+1 bins of the full kernel's spectrum;
// every bin above that is carried over as a *structural* zero, not just a
// small value, so the resulting kernel is guaranteed low-pass regardless of
// how the low taps are drawn -- a node's filter can vary in cutoff/shape,
// but never in which regime (low-pass) it's in.
const FILTER_TAPS_LOW = 8;

// A minimal real FFT/inverse-FFT pair (orthonormal-scaled, matching
// torch.fft.rfft/irfft(norm='ortho')), sized only for the tiny arrays
// involved here (at most FILTER_TAPS long) -- a plain O(n*k) double loop is
// plenty fast at this size, so there's no need for a real FFT library.
function realFFT(x) {
  const n = x.length;
  const nCoeffs = Math.floor(n / 2) + 1;
  const re = new Float64Array(nCoeffs);
  const im = new Float64Array(nCoeffs);
  const scale = 1 / Math.sqrt(n);
  for (let k = 0; k < nCoeffs; k++) {
    let sumRe = 0;
    let sumIm = 0;
    for (let t = 0; t < n; t++) {
      const theta = (-2 * Math.PI * k * t) / n;
      sumRe += x[t] * Math.cos(theta);
      sumIm += x[t] * Math.sin(theta);
    }
    re[k] = sumRe * scale;
    im[k] = sumIm * scale;
  }
  return { re, im };
}

// Inverse of realFFT, for an even target length `n`: `re`/`im` hold only the
// lowest `re.length` bins of the desired n-length real signal's spectrum --
// every bin from `re.length` up to the new Nyquist bin (n/2) is treated as
// implicitly zero (the zero-padding step), rather than actually allocating
// and zero-filling a full-size spectrum array.
function realIFFTEvenZeroPadded(re, im, n) {
  const nyquist = n / 2;
  const scale = 1 / Math.sqrt(n);
  const out = new Float64Array(n);
  const kMax = Math.min(nyquist, re.length);
  for (let t = 0; t < n; t++) {
    let sum = re[0];
    if (nyquist < re.length) {
      sum += re[nyquist] * Math.cos(Math.PI * t);
    }
    for (let k = 1; k < kMax; k++) {
      const theta = (2 * Math.PI * k * t) / n;
      sum += 2 * (re[k] * Math.cos(theta) - im[k] * Math.sin(theta));
    }
    out[t] = sum * scale;
  }
  return out;
}

// filterMix is the unconstrained [dry, filtered] blend weight
// (`instrument.filters_mix`), applied before the node's gain/tanh.
function randomFilter() {
  const lowTaps = Array.from({ length: FILTER_TAPS_LOW }, () => uniform(-1, 1));
  const { re, im } = realFFT(lowTaps);
  const taps = Array.from(realIFFTEvenZeroPadded(re, im, FILTER_TAPS));
  const norm = Math.sqrt(taps.reduce((acc, v) => acc + v * v, 0)) || 1;
  return {
    filterTaps: taps.map((v) => v / norm),
    filterMix: [uniform(-1, 1), uniform(-1, 1)],
  };
}

function randomNodeParams(n, isModulatorLayer) {
  const params = [];
  for (let i = 0; i < n; i++) {
    params.push({
      mass: uniform(0.3, 3),
      tensionExp: uniform(4, isModulatorLayer ? 7 : 8),
      tensionMod: 0,
      dampLambda: skewedDampLambda(effectiveDampLambdaRange(), DAMP_SKEW),
      dampMod: 0,
      excitationGain: uniform(0.5, 1.5),
      gain: uniform(0.5, 3),
      ...randomFilter(),
    });
  }
  return params;
}

// `sparsity` is the probability that any given routing weight is zeroed out
// rather than kept -- the intuition being that a mostly-sparse routing matrix
// (each layer-2 node driven/modulated by only a couple of layer-1 nodes,
// rather than a diffuse blend of all of them) should produce more distinct,
// less "averaged-together" timbres per node. Each row keeps at least one
// nonzero entry so a node is never silently orphaned by chance.
function randomRouter(n2, n1, lo, hi, sparsity) {
  const router = [];
  for (let k = 0; k < n2; k++) {
    const row = [];
    for (let j = 0; j < n1; j++) {
      row.push(Math.random() < sparsity ? 0 : uniform(lo, hi));
    }
    if (row.every((v) => v === 0)) {
      row[Math.floor(Math.random() * n1)] = uniform(lo, hi);
    }
    router.push(row);
  }
  return router;
}

// tensionRouter's range is the sole control over FM/modulation intensity --
// there's no separate "mod depth" scalar (removed: it was redundant with this
// range, since multiplying an already-routed value by a constant is
// equivalent to scaling every entry of the matrix that produced it).
//
// This was previously +-0.008, shrunk from +-0.4 specifically to tame FM that
// felt oversensitive -- but that oversensitivity turned out to be an artifact
// of a phase-continuity bug in the oscillator (since fixed), which made every
// routed tension change produce a small waveform discontinuity injecting
// broadband noise-like energy on top of the "real" FM sidebands. With that
// bug fixed, +-0.008 is too tame (clean but glassy/bell-like -- all the
// complexity that discontinuity was supplying for free is gone); +-0.1
// recovered comparable spectral richness to the old buggy behavior in a
// quick spectral-flatness check, cleanly this time. Depth-vs-richness isn't
// monotonic (classic FM sideband/Bessel-function behavior), so this is a
// starting point to dial in by ear, not a precisely derived value. Widened
// again to +-0.2 per feedback that more depth was still wanted.
const TENSION_ROUTER_RANGE = [-0.2, 0.2];

function randomRouters(n1, n2, sparsity) {
  return {
    // tensionRouter: how much layer1 node j's raw output shifts layer2 node k's tension
    tensionRouter: randomRouter(n2, n1, ...TENSION_ROUTER_RANGE, sparsity),
    // forceRouter1: layer 1's own self-routing -- how much control-plane
    // weight j (the same raw weight every layer routes from) drives layer-1
    // node k's own excitation, mirroring parallel.py's per-layer
    // `force_router` (every layer, not just the last, routes the shared
    // control signal through its own n x n matrix). Previously layer 1 only
    // ever got a direct, unrouted 1:1 pass of its own weight.
    forceRouter1: randomRouter(n1, n1, 0, 1.4, sparsity),
    // forceRouter2: how much targeting/pressing layer1 node j drives layer2 node k's excitation
    forceRouter2: randomRouter(n2, n1, 0, 1.4, sparsity),
  };
}

// Layer 1's nodes are architecturally separate, independently excitable
// resonators -- the control plane lets you strike each one individually --
// which is much closer to separate bars on a mallet instrument (or keys, or
// strings) than to the partials of one single struck note. Each node's note
// is drawn independently at random (the same per-layer tensionExp range the
// "random" strategy uses, i.e. uniform in log-frequency), rather than being
// derived from any shared fundamental -- that's what keeps different
// control-plane positions sounding like genuinely different notes instead of
// fusing into partials of one complex tone (harmonically-related pure tones
// perceptually fuse into a single voice, which is what a shared-fundamental
// series was doing here).
const PHYSICAL_TENSION_EXP_RANGE = { modulator: [4, 7], carrier: [4, 8] };

// Damping still increases with frequency (higher notes decay faster), which
// remains true regardless of whether nodes are partials of one voice or
// separate notes -- it's a general acoustic fact (higher frequencies lose
// energy to radiation/friction faster), so it scales off each node's
// frequency ratio to the bottom of its layer's range.
//
// That scaling has a side effect worth calling out: stepNode's leaky
// integrator settles to a steady-state energy of force/(mass*lambda), so
// simply multiplying lambda up for high notes doesn't just shorten them --
// it makes them proportionally quieter too (up to ~1000x quieter at the top
// of the carrier's register, since freq ratios there reach ~100x and the
// exponent is 1.5). Scaling mass *down* by that same factor cancels it out:
// mass*lambda (and so the steady-state loudness) stays roughly constant
// across the whole register, while the post-release decay rate -- which
// depends on lambda alone, not the product -- still correctly runs faster
// for higher notes.
const FREQ_DAMPING_EXPONENT = 1.5;

function physicalLayerParams(n, isModulatorLayer) {
  const [minExp, maxExp] = isModulatorLayer
    ? PHYSICAL_TENSION_EXP_RANGE.modulator
    : PHYSICAL_TENSION_EXP_RANGE.carrier;
  const minFreq = f0Hz(minExp);
  const baseDampLambda = skewedDampLambda(effectiveDampLambdaRange(), DAMP_SKEW);
  const params = [];
  for (let i = 0; i < n; i++) {
    const tensionExp = uniform(minExp, maxExp);
    const freq = f0Hz(tensionExp);
    const dampScale = Math.pow(freq / minFreq, FREQ_DAMPING_EXPONENT);
    params.push({
      mass: uniform(0.3, 3) / dampScale,
      tensionExp,
      tensionMod: 0,
      dampLambda: baseDampLambda * dampScale,
      dampMod: 0,
      excitationGain: uniform(0.5, 1.5),
      gain: uniform(0.5, 3),
      ...randomFilter(),
    });
  }
  return params;
}

// A "mostly, but not entirely, diagonal" routing matrix: each layer-2 node k
// is paired with whichever layer-1 node j sits at the nearest proportional
// position (handling n1 != n2), and that pairing always gets a full-strength
// coupling value -- sparsity never zeroes it out. Every other entry gets a
// much smaller cross-talk value, still subject to sparsity. This echoes
// parallel.py's own tension_router/force_router init (`torch.eye +
// uniform(-0.01, 0.01)`), itself a physically-motivated prior: each mode
// primarily drives its own corresponding partial, with only slight coupling
// to the others -- rather than the fully-random matrix the "random" strategy
// uses, which spreads each node's influence diffusely across every partial.
const DIAGONAL_CROSSTALK_SCALE = 0.15;

function diagonalBiasedRouter(n2, n1, lo, hi, sparsity) {
  const router = [];
  for (let k = 0; k < n2; k++) {
    const t = n2 > 1 ? k / (n2 - 1) : 0;
    const diagJ = Math.round(t * (n1 - 1));
    const row = [];
    for (let j = 0; j < n1; j++) {
      if (j === diagJ) {
        row.push(uniform(lo, hi));
      } else {
        row.push(
          Math.random() < sparsity
            ? 0
            : uniform(lo * DIAGONAL_CROSSTALK_SCALE, hi * DIAGONAL_CROSSTALK_SCALE),
        );
      }
    }
    router.push(row);
  }
  return router;
}

function physicalRouters(n1, n2, sparsity) {
  return {
    tensionRouter: diagonalBiasedRouter(n2, n1, ...TENSION_ROUTER_RANGE, sparsity),
    forceRouter1: diagonalBiasedRouter(n1, n1, 0, 1.4, sparsity),
    forceRouter2: diagonalBiasedRouter(n2, n1, 0, 1.4, sparsity),
  };
}

// --- Harp strategy ----------------------------------------------------------
// Lays the control plane out like an (auto)harp: one "string" per position,
// pitched low (left) to high (right), with every per-node property following
// a smooth, predictable progression along that axis instead of independent
// random draws. Each string is a carrier (layer-2 node) FM-modulated by its
// own modulator (the layer-1 node at the same position), struck from the
// same position -- so all three routers are diagonal, plus a small,
// structured bleed onto neighboring strings in the force routers (see
// harpRouter). There's nothing random to thin out, so the sparsity slider
// is disabled under this strategy (see syncStrategyUI).
//
// What's random is per *instrument*, not per node: where the ladder starts
// and how wide it spans, the modulator:carrier ratio, FM depth, the decay
// profile, and one shared filter/drive per layer (a shared soundboard). So a
// randomize gives a different harp, but within one harp every string is the
// same kind of string at a different pitch.

// Carrier ladder: bottom string's tensionExp, and the ladder's total span
// (in tensionExp, i.e. log10(omega0^2) -- a span of 2 is one decade of
// frequency, ~3.3 octaves). Strings are spaced evenly in tensionExp, i.e.
// geometrically in frequency -- evenly in pitch, with no tuning system.
const HARP_BASE_TENSION_EXP = [4.6, 5.6]; // bottom string ~32-100 Hz
const HARP_SPAN_TENSION_EXP = [2, 3]; // ~3.3-5 octaves bottom to top

// Modulator:carrier frequency ratio, one per instrument, applied to every
// string (log-uniform). A fixed ratio is the classic FM way to keep timbre
// consistent across a keyboard.
const HARP_MOD_RATIO = [0.5, 4];

// Real harp strings decay faster as they go up, but far more gently than
// the physical strategy's FREQ_DAMPING_EXPONENT (1.5, which spans ~1000x in
// decay rate across a 100x pitch range): bass strings ring for many seconds,
// treble ones for about one. With mass scaled down by the same factor, as in
// physicalLayerParams, loudness stays even across the strings.
const HARP_DAMPING_EXPONENT = 0.5;

// tensionRouter's diagonal: one FM depth per instrument (random sign), drawn
// from the upper part of TENSION_ROUTER_RANGE's magnitude.
const HARP_FM_DEPTH = [0.05, 0.2];

function logUniform(lo, hi) {
  return Math.exp(uniform(Math.log(lo), Math.log(hi)));
}

// Decay rate of the bottom string: log-uniform over the slower half (in log
// terms) of the current dampBias-shifted range -- harp strings ring.
function harpBaseDampLambda() {
  const [lo, hi] = effectiveDampLambdaRange();
  return logUniform(lo, Math.sqrt(lo * hi));
}

// One layer of strings at the given tensionExps, all sharing one filter,
// drive gain, base mass and decay profile.
function harpLayer(tensionExps) {
  const minFreq = f0Hz(Math.min(...tensionExps));
  const baseMass = uniform(0.3, 3);
  const baseDampLambda = harpBaseDampLambda();
  const gain = uniform(0.5, 3);
  const filter = randomFilter();
  return tensionExps.map((tensionExp) => {
    const dampScale = Math.pow(f0Hz(tensionExp) / minFreq, HARP_DAMPING_EXPONENT);
    return {
      mass: baseMass / dampScale,
      tensionExp,
      tensionMod: 0,
      dampLambda: baseDampLambda * dampScale,
      dampMod: 0,
      excitationGain: 1,
      gain,
      filterTaps: filter.filterTaps.slice(),
      filterMix: filter.filterMix.slice(),
    };
  });
}

function harpLayers(n1, n2) {
  const base = uniform(...HARP_BASE_TENSION_EXP);
  const span = uniform(...HARP_SPAN_TENSION_EXP);
  // tensionExp at fractional position t in [0, 1] along the plane
  const ladder = (t) => base + t * span;
  const position = (i, n) => (n > 1 ? i / (n - 1) : 0);
  // omega0 = sqrt(10 ** tensionExp), so a frequency ratio r is an offset of
  // 2 * log10(r) in tensionExp
  const modOffset = 2 * Math.log10(logUniform(...HARP_MOD_RATIO));
  return {
    layer1: harpLayer(Array.from({ length: n1 }, (_, j) => ladder(position(j, n1)) + modOffset)),
    layer2: harpLayer(Array.from({ length: n2 }, (_, k) => ladder(position(k, n2)))),
  };
}

// Soundboard coupling between neighboring strings, one strength per
// instrument: the fraction of a string's own drive that also reaches the
// string next to it, falling off geometrically with distance (coupling^d),
// dropped entirely below HARP_COUPLING_CUTOFF.
//
// This is coupling *at excitation*, not true sympathetic resonance: none of
// the routers feeds one carrier's output into another carrier (the force
// routers take the control plane as input, tensionRouter takes layer 1's
// output), so striking a string also drives its neighbors a little, rather
// than its ringing driving them over time. A real string-to-string path
// would need a new layer-2 -> layer-2 router in the processor.
const HARP_COUPLING = [0.05, 0.3];
const HARP_COUPLING_CUTOFF = 1e-3;

// n2 x n1, with row k centered on the column at the nearest proportional
// position (same pairing as diagonalBiasedRouter, so n1 != n2 still works):
// `value` on that diagonal, value * coupling^d at distance d from it.
// coupling = 0 gives an exactly diagonal router.
function harpRouter(n2, n1, value, coupling) {
  return Array.from({ length: n2 }, (_, k) => {
    const t = n2 > 1 ? k / (n2 - 1) : 0;
    const diagJ = Math.round(t * (n1 - 1));
    return Array.from({ length: n1 }, (_, j) => {
      const w = Math.pow(coupling, Math.abs(j - diagJ));
      return w < HARP_COUPLING_CUTOFF ? 0 : value * w;
    });
  });
}

// sparsity is ignored -- the off-diagonal structure is deterministic
function harpRouters(n1, n2) {
  const fmSign = Math.random() < 0.5 ? -1 : 1;
  const coupling = uniform(...HARP_COUPLING);
  return {
    // each modulator only modulates its own string
    tensionRouter: harpRouter(n2, n1, fmSign * uniform(...HARP_FM_DEPTH), 0),
    forceRouter1: harpRouter(n1, n1, uniform(0.7, 1.4), coupling),
    forceRouter2: harpRouter(n2, n1, uniform(0.7, 1.4), coupling),
  };
}

// --- Randomization strategies --------------------------------------------
// A strategy supplies two independent generators:
//   generateLayers(n1, n2) -> { layer1, layer2 } per-node param arrays
//     (generated together, so a strategy can relate the two layers, as
//     harp does)
//   generateRouters(n1, n2, sparsity) -> { tensionRouter, forceRouter1, forceRouter2 }
// plus `usesSparsity`: whether the sparsity slider means anything for it.
// Keeping these separate (rather than one monolithic "generate everything"
// call) is what lets the sparsity slider re-roll just the routing matrices
// (regenerateRouters) under whichever strategy is active, without disturbing
// the currently-generated node params.
// adapts an independent per-layer generator to generateLayers
function perLayer(generate) {
  return (n1, n2) => ({ layer1: generate(n1, true), layer2: generate(n2, false) });
}

const STRATEGIES = {
  random: {
    label: 'Fully random',
    generateLayers: perLayer(randomNodeParams),
    generateRouters: randomRouters,
    usesSparsity: true,
  },
  physical: {
    label: 'Physically plausible',
    generateLayers: perLayer(physicalLayerParams),
    generateRouters: physicalRouters,
    usesSparsity: true,
  },
  harp: {
    label: 'Harp',
    generateLayers: harpLayers,
    generateRouters: harpRouters,
    usesSparsity: false,
  },
};

// share-link byte for state.strategy (index into this list)
const STRATEGY_IDS = ['random', 'physical', 'harp'];

let lastParams = null;

function randomizeAll() {
  endRecordingOnInstrumentChange();
  const strategy = STRATEGIES[state.strategy];
  const params = {
    ...strategy.generateLayers(state.n1, state.n2),
    ...strategy.generateRouters(state.n1, state.n2, state.sparsity),
    // randomized instruments always run the web-native model, even if a
    // trained one was loaded before
    engine: defaultEngine(),
  };
  lastParams = params;
  syncExcitationModeUI();
  if (workletNode) {
    workletNode.port.postMessage({ type: 'setParams', params });
  }
  renderParamsPanel(params);
  randomizeReverb();
  return params;
}

// Shows the current strategy on the Randomize button and in its menu. The
// sparsity slider only means something for strategies with off-diagonal
// routing to thin out (see STRATEGIES' usesSparsity).
function syncStrategyUI() {
  const select = document.getElementById('strategySelect');
  select.value = state.strategy;
  document.getElementById('strategyLabel').textContent = select.selectedOptions[0].textContent;

  const slider = document.getElementById('sparsitySlider');
  if (!slider) return;
  const enabled = STRATEGIES[state.strategy].usesSparsity;
  slider.disabled = !enabled;
  slider.closest('.row')?.classList.toggle('disabled', !enabled);
}

// Re-rolls only the routing matrices (keeping current node params) so the
// sparsity slider can be dragged live without disturbing masses/tensions.
function regenerateRouters() {
  if (!lastParams) return;
  endRecordingOnInstrumentChange();
  const strategy = STRATEGIES[state.strategy];
  const routers = strategy.generateRouters(state.n1, state.n2, state.sparsity);
  lastParams.tensionRouter = routers.tensionRouter;
  lastParams.forceRouter1 = routers.forceRouter1;
  lastParams.forceRouter2 = routers.forceRouter2;
  if (workletNode) {
    workletNode.port.postMessage({ type: 'setParams', params: routers });
  }
  renderParamsPanel(lastParams);
}

// --- Share links -----------------------------------------------------------
// Packs the entire current instrument (topology, all per-node params, both
// routing matrices, and the surrounding UI state) into a compact binary blob,
// base64url-encoded into a `?p=...` query param. Most of the payload
// (mass/tensionExp/dampLambda/excitationGain/gain) is stored as plain
// float32 since their ranges vary too much across strategies for cheap
// linear quantization to be worth the complexity; the two things that don't
// need much precision -- the 32 random FIR filter taps and 2-value filter
// mix per node, and all three routing matrices -- are quantized down to
// int8/int16, which is most of the size savings (filter data alone would
// otherwise be 4x bigger). Doesn't compress across the URL; not needed at
// this size (a few KB even at 64x64 nodes).
//
// v2 adds forceRouter1 (layer 1's own self-routing matrix, n1xn1 -- see
// randomRouters), so v1 links no longer decode (decodeShareState's version
// check already rejects a mismatched version outright, rather than
// misreading the new layout).
//
// v3 adds the engine (see dho-processor.js's defaultEngine) right after the
// v2 header: a type byte, and for trained instruments (exported by
// parallel.py's encode_share_state_url) the training run's clock, force
// scale, learned excitation mix/bow rate and output gains.  v2 links still
// decode, as the 'legacy' engine.  v3 also stores each router with its
// own float32 scale (its largest |entry|) ahead of its int16 entries, in
// place of v2's fixed +-ROUTER_QUANT_RANGE: ~25x finer steps for the
// usual ~+-1 entries, which matters for FM -- a tension router error is a
// pitch error, and that drifts phase audibly fast at heavy FM depths.
const SHARE_VERSION = 3;
const NODE_BYTE_LENGTH = 4 * 5 + FILTER_TAPS + 2; // 5 float32 scalars + int8 taps + int8 filterMix
const ROUTER_QUANT_RANGE = 32; // generous headroom above any range we've used so far
// 'learned' is only valid for the 'resonator' engine, whose excitation is
// the trained strike/noise/bow mix rather than a UI choice
const EXCITATION_MODE_IDS = ['sustained', 'impulse', 'pulse', 'noise', 'learned'];
const ENGINE_TYPES = ['legacy', 'envelope', 'resonator'];
// u8 type, then (trained only) u16 trainSampleRate, u16 controlRate, and
// float32 timeScale, forceScale, excitationMix[3], bowHz, outputGain1, outputGain2
const TRAINED_ENGINE_BYTE_LENGTH = 2 + 2 + 4 * 8;

// mirrors dho-processor.js's defaultEngine (the processor merges whatever
// it's sent over its own defaults, so this is just for the main thread's
// bookkeeping)
function defaultEngine() {
  return {
    type: 'legacy',
    trainSampleRate: 22050,
    controlRate: 512,
    timeScale: 1,
    forceScale: 1,
    excitationMix: [1, 0, 0],
    bowHz: 100,
    outputGain1: 1,
    outputGain2: 1,
  };
}

function currentEngineType() {
  return lastParams && lastParams.engine ? lastParams.engine.type : 'legacy';
}

// The 'resonator' engine's excitation is learned, so the select is pinned
// to 'learned' and disabled; every other engine gets the usual choices.
function syncExcitationModeUI() {
  const select = document.getElementById('excitationModeSelect');
  const resonator = currentEngineType() === 'resonator';
  if (resonator) {
    state.excitationMode = 'learned';
  } else if (state.excitationMode === 'learned') {
    state.excitationMode = DEFAULT_EXCITATION_MODE;
  }
  if (select) {
    select.value = state.excitationMode;
    select.disabled = resonator;
  }
  if (workletNode) {
    workletNode.port.postMessage({ type: 'setExcitationMode', mode: state.excitationMode });
  }
}

function quantizeU8(v, lo, hi) {
  return Math.max(0, Math.min(255, Math.round(((v - lo) / (hi - lo)) * 255)));
}
function dequantizeU8(b, lo, hi) {
  return lo + (b / 255) * (hi - lo);
}
function quantizeLogU8(v, lo, hi) {
  return quantizeU8(Math.log10(v), Math.log10(lo), Math.log10(hi));
}
function dequantizeLogU8(b, lo, hi) {
  return Math.pow(10, dequantizeU8(b, Math.log10(lo), Math.log10(hi)));
}
function quantizeI8(v) {
  return Math.max(-127, Math.min(127, Math.round(v * 127)));
}
function dequantizeI8(b) {
  return b / 127;
}
function quantizeI16(v, range) {
  return Math.max(-32767, Math.min(32767, Math.round((v / range) * 32767)));
}
function dequantizeI16(v, range) {
  return (v / 32767) * range;
}

function shareByteLength(n1, n2, engineType) {
  const engineBytes = 1 + (engineType === 'legacy' ? 0 : TRAINED_ENGINE_BYTE_LENGTH);
  return 11 + engineBytes + (n1 + n2) * NODE_BYTE_LENGTH + (n2 * n1 * 2 + n1 * n1) * 2 + 3 * 4;
}

function encodeEngine(view, offset, engine) {
  view.setUint8(offset, Math.max(0, ENGINE_TYPES.indexOf(engine.type))); offset += 1;
  if (engine.type === 'legacy') return offset;
  view.setUint16(offset, engine.trainSampleRate, true); offset += 2;
  view.setUint16(offset, engine.controlRate, true); offset += 2;
  for (const v of [
    engine.timeScale, engine.forceScale, ...engine.excitationMix,
    engine.bowHz, engine.outputGain1, engine.outputGain2,
  ]) {
    view.setFloat32(offset, v, true); offset += 4;
  }
  return offset;
}

function decodeEngine(view, offset) {
  const engine = defaultEngine();
  engine.type = ENGINE_TYPES[view.getUint8(offset)] || 'legacy'; offset += 1;
  if (engine.type === 'legacy') return { engine, offset };
  engine.trainSampleRate = view.getUint16(offset, true); offset += 2;
  engine.controlRate = view.getUint16(offset, true); offset += 2;
  const f = [];
  for (let i = 0; i < 8; i++) { f.push(view.getFloat32(offset, true)); offset += 4; }
  [engine.timeScale, engine.forceScale] = f;
  engine.excitationMix = f.slice(2, 5);
  [engine.bowHz, engine.outputGain1, engine.outputGain2] = f.slice(5);
  return { engine, offset };
}

function encodeNode(view, offset, p) {
  view.setFloat32(offset, p.mass, true); offset += 4;
  view.setFloat32(offset, p.tensionExp, true); offset += 4;
  view.setFloat32(offset, p.dampLambda, true); offset += 4;
  view.setFloat32(offset, p.excitationGain, true); offset += 4;
  view.setFloat32(offset, p.gain, true); offset += 4;
  for (let i = 0; i < FILTER_TAPS; i++) {
    view.setInt8(offset, quantizeI8(p.filterTaps[i]));
    offset += 1;
  }
  view.setInt8(offset, quantizeI8(p.filterMix[0])); offset += 1;
  view.setInt8(offset, quantizeI8(p.filterMix[1])); offset += 1;
  return offset;
}

function decodeNode(view, offset) {
  const mass = view.getFloat32(offset, true); offset += 4;
  const tensionExp = view.getFloat32(offset, true); offset += 4;
  const dampLambda = view.getFloat32(offset, true); offset += 4;
  const excitationGain = view.getFloat32(offset, true); offset += 4;
  const gain = view.getFloat32(offset, true); offset += 4;
  const filterTaps = [];
  for (let i = 0; i < FILTER_TAPS; i++) {
    filterTaps.push(dequantizeI8(view.getInt8(offset)));
    offset += 1;
  }
  const filterMix = [dequantizeI8(view.getInt8(offset)), dequantizeI8(view.getInt8(offset + 1))];
  offset += 2;
  const node = { mass, tensionExp, tensionMod: 0, dampLambda, dampMod: 0, excitationGain, gain, filterTaps, filterMix };
  return { node, offset };
}

function bytesToBase64Url(bytes) {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function base64UrlToBytes(str) {
  let s = str.replace(/-/g, '+').replace(/_/g, '/');
  while (s.length % 4) s += '=';
  const binary = atob(s);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

// Encodes the currently-generated instrument (must have randomized/loaded at
// least once) plus the surrounding UI state into a shareable byte blob.
function encodeShareState() {
  if (!lastParams) return null;
  const n1 = state.n1;
  const n2 = state.n2;
  const engine = lastParams.engine || defaultEngine();
  const buffer = new ArrayBuffer(shareByteLength(n1, n2, engine.type));
  const view = new DataView(buffer);
  let offset = 0;

  view.setUint8(offset, SHARE_VERSION); offset += 1;
  view.setUint8(offset, n1); offset += 1;
  view.setUint8(offset, n2); offset += 1;
  view.setUint8(offset, Math.max(0, STRATEGY_IDS.indexOf(state.strategy))); offset += 1;
  view.setUint8(offset, Math.max(0, EXCITATION_MODE_IDS.indexOf(state.excitationMode))); offset += 1;
  const reverbIdx = REVERB_FILES.indexOf(state.reverb.file);
  view.setUint8(offset, reverbIdx >= 0 ? reverbIdx : 255); offset += 1;
  view.setUint8(offset, quantizeU8(state.sparsity, 0, 0.95)); offset += 1;
  view.setUint8(offset, quantizeU8(state.pulseRate, 20, 400)); offset += 1;
  view.setUint8(offset, quantizeU8(state.volume, 0, 10)); offset += 1;
  view.setUint8(offset, quantizeLogU8(state.modDepth, 0.1, 10)); offset += 1;
  view.setUint8(offset, quantizeU8(state.reverb.mix, 0, 1)); offset += 1;
  offset = encodeEngine(view, offset, engine);

  for (const p of lastParams.layer1) offset = encodeNode(view, offset, p);
  for (const p of lastParams.layer2) offset = encodeNode(view, offset, p);
  for (const router of [lastParams.tensionRouter, lastParams.forceRouter2, lastParams.forceRouter1]) {
    let scale = 0;
    for (const row of router) for (const v of row) scale = Math.max(scale, Math.abs(v));
    scale = scale || 1;
    view.setFloat32(offset, scale, true); offset += 4;
    // quantize against the float32-rounded scale the decoder will see
    scale = view.getFloat32(offset - 4, true);
    for (const row of router) {
      for (const v of row) { view.setInt16(offset, quantizeI16(v, scale), true); offset += 2; }
    }
  }

  return new Uint8Array(buffer);
}

function decodeShareState(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 0;
  const version = view.getUint8(offset); offset += 1;
  if (version !== 2 && version !== 3) throw new Error(`unsupported share link version ${version}`);
  const n1 = view.getUint8(offset); offset += 1;
  const n2 = view.getUint8(offset); offset += 1;
  const strategy = STRATEGY_IDS[view.getUint8(offset)] || 'random'; offset += 1;
  const excitationMode = EXCITATION_MODE_IDS[view.getUint8(offset)] || 'sustained'; offset += 1;
  const reverbFileIdx = view.getUint8(offset); offset += 1;
  const sparsity = dequantizeU8(view.getUint8(offset), 0, 0.95); offset += 1;
  const pulseRate = dequantizeU8(view.getUint8(offset), 20, 400); offset += 1;
  const volume = dequantizeU8(view.getUint8(offset), 0, 10); offset += 1;
  const modDepth = dequantizeLogU8(view.getUint8(offset), 0.1, 10); offset += 1;
  const reverbMix = dequantizeU8(view.getUint8(offset), 0, 1); offset += 1;

  let engine = defaultEngine();
  if (version >= 3) {
    const r = decodeEngine(view, offset);
    engine = r.engine;
    offset = r.offset;
  }

  const layer1 = [];
  for (let i = 0; i < n1; i++) {
    const r = decodeNode(view, offset);
    layer1.push(r.node);
    offset = r.offset;
  }
  const layer2 = [];
  for (let i = 0; i < n2; i++) {
    const r = decodeNode(view, offset);
    layer2.push(r.node);
    offset = r.offset;
  }

  function decodeRouter(n2_, n1_) {
    let scale = ROUTER_QUANT_RANGE;
    if (version >= 3) {
      scale = view.getFloat32(offset, true);
      offset += 4;
    }
    const router = [];
    for (let k = 0; k < n2_; k++) {
      const row = [];
      for (let j = 0; j < n1_; j++) {
        row.push(dequantizeI16(view.getInt16(offset, true), scale));
        offset += 2;
      }
      router.push(row);
    }
    return router;
  }
  const tensionRouter = decodeRouter(n2, n1);
  const forceRouter2 = decodeRouter(n2, n1);
  const forceRouter1 = decodeRouter(n1, n1);

  const reverbFile = reverbFileIdx < REVERB_FILES.length ? REVERB_FILES[reverbFileIdx] : null;

  return {
    n1, n2, strategy, excitationMode, pulseRate, sparsity, volume, modDepth, reverbFile, reverbMix,
    params: { layer1, layer2, tensionRouter, forceRouter1, forceRouter2, engine },
  };
}

// Input gain, in dB.  Kept out of the binary share format (so existing v2
// links, and the ones parallel.py's encode_share_state_url writes, still
// decode) and carried as its own optional `g` parameter instead, omitted
// at 0 dB.
const INPUT_GAIN_DB_RANGE = [-40, 20];

function dbToGain(db) {
  return Math.pow(10, db / 20);
}

function currentInputGainDb() {
  const slider = document.getElementById('inputGainSlider');
  return slider ? parseFloat(slider.value) : 0;
}

// Not wired to any button for now: larger instruments make impractically long
// links (~42K characters at 64x64). Still callable from the console, and
// links it has already produced still load (see shareParam).
function buildShareUrl() {
  const bytes = encodeShareState();
  if (!bytes) return null;
  const encoded = bytesToBase64Url(bytes);
  const db = currentInputGainDb();
  const gain = db !== 0 ? `&g=${db}` : '';
  return `${location.origin}${location.pathname}#p=${encoded}${gain}`;
}

// Share links carry `p` (and `g`) in the fragment, `#p=...&g=...`: browsers
// never send the fragment to the server, so its request-line limits (~8KB
// on most servers/CDNs) don't cap the instrument's size.  Links from before
// that carried them in the query string, `?p=...`, which still works; the
// fragment wins if both are present.
function shareParam(name) {
  const fromHash = new URLSearchParams(location.hash.replace(/^#/, '')).get(name);
  return fromHash !== null ? fromHash : new URLSearchParams(location.search).get(name);
}

// Parsed once at script load (before any UI/audio setup) so the page can
// restore a shared instrument on load. The link doesn't get rewritten as
// you tweak things afterward -- it's a snapshot, not a live-synced URL.
let loadedShare = null;
try {
  const p = shareParam('p');
  if (p) loadedShare = decodeShareState(base64UrlToBytes(p));
} catch (err) {
  console.error('Failed to parse shared instrument link:', err);
}

// `uri=<url>`: the instrument is instead fetched from `url` -- the same
// binary layout `p` carries base64-encoded (encodeShareState), e.g. as
// parallel.py uploads it to S3 -- so a big instrument needn't fit in a
// link at all.  `p` wins if both are present, since it needs no network.
// The page stays disabled behind a loading overlay until the fetch settles
// (see wireControls), and ensureAudio waits on it too.
const shareUri = loadedShare ? null : shareParam('uri');
// a uri-loaded instrument file is ~100KB even at 64x64; anything far bigger
// isn't one
const MAX_SHARE_FILE_BYTES = 8 * 1024 * 1024;
let shareLoadError = null;

async function loadShareFromUri(uri) {
  try {
    const url = new URL(uri, location.href);
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status} fetching ${url}`);
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength > MAX_SHARE_FILE_BYTES) {
      throw new Error(`${buffer.byteLength} bytes is too large for an instrument file`);
    }
    loadedShare = decodeShareState(new Uint8Array(buffer));
  } catch (err) {
    console.error('Failed to load shared instrument from', uri, err);
    shareLoadError = err;
  }
}

const shareReady = shareUri ? loadShareFromUri(shareUri) : Promise.resolve();

// The loading overlay for a `uri=` instrument: shows it and makes the rest
// of the page inert (no clicks, focus or touches) until the returned
// function is called -- with no error, it just goes away; with one, it
// says so, and the page is released when the visitor chooses to continue
// with a random instrument instead.  main.js runs at the end of <body>, so
// the overlay is up before the page is ever interactive.
function showShareLoading(uri) {
  const overlay = document.getElementById('share-loading');
  const others = [...document.body.children].filter((el) => el !== overlay && el.tagName !== 'SCRIPT');
  for (const el of others) el.setAttribute('inert', '');
  document.body.setAttribute('aria-busy', 'true');
  let source = uri;
  try {
    const url = new URL(uri, location.href);
    source = url.host + url.pathname;
  } catch (err) {
    // shown as given; loadShareFromUri reports the bad URL
  }
  document.getElementById('share-loading-source').textContent = source;
  overlay.hidden = false;

  const release = () => {
    overlay.hidden = true;
    for (const el of others) el.removeAttribute('inert');
  };
  return (error) => {
    document.body.removeAttribute('aria-busy');
    if (!error) {
      release();
      return;
    }
    overlay.classList.add('failed');
    document.getElementById('share-loading-title').textContent = "Couldn't load this instrument";
    document.getElementById('share-loading-detail').textContent = error.message || String(error);
    const continueBtn = document.getElementById('share-loading-continue');
    continueBtn.hidden = false;
    continueBtn.addEventListener('click', release, { once: true });
    continueBtn.focus();
  };
}

const finishShareLoading = shareUri ? showShareLoading(shareUri) : null;

// Opening a different share link in the same tab only changes the
// fragment, which doesn't reload the page -- so reload, to load the new
// instrument rather than silently keep playing the old one.
window.addEventListener('hashchange', () => location.reload());

// `g=<dB>`: the input gain, independent of `p` (see buildShareUrl), so it
// can also be added by hand to any link, e.g. one from parallel.py
let loadedInputGainDb = 0;
{
  const g = parseFloat(shareParam('g'));
  if (Number.isFinite(g)) {
    loadedInputGainDb = Math.min(INPUT_GAIN_DB_RANGE[1], Math.max(INPUT_GAIN_DB_RANGE[0], g));
  }
}

// A trained instrument never produced anything above its training run's
// Nyquist, so running the AudioContext at the training rate (and letting
// the browser resample to the device) loses nothing -- and it's by far the
// cheapest way to make big instruments playable: fewer samples per second,
// and the processor's FIR taps stay at their trained length (32) instead of
// being stretched to the playback rate (~70 at 48 kHz), with no output
// low-pass needed.  Everything else -- randomized instruments, v2 links --
// runs at the device's default rate.  The rate is fixed for the context's
// lifetime, and the context is created once, so a randomize after loading
// a trained instrument keeps the training rate (and its Nyquist).
function preferredSampleRate() {
  const engine = loadedShare && loadedShare.params.engine;
  return engine && engine.type !== 'legacy' ? engine.trainSampleRate : undefined;
}

function createAudioContext() {
  const sampleRate = preferredSampleRate();
  if (sampleRate) {
    try {
      return new AudioContext({ sampleRate });
    } catch (err) {
      console.warn(`AudioContext at ${sampleRate} Hz not supported, using the default rate`, err);
    }
  }
  return new AudioContext();
}

// The worklet's WASM DSP kernel (built from kernel/ by kernel/build.sh).
// AudioWorkletGlobalScope can't fetch, so its bytes are fetched here and
// handed over in processorOptions; null (any failure) leaves the processor
// on its JS kernel, which does the same work, only slower.
async function fetchKernelWasm() {
  try {
    const response = await fetch('dho-kernel.wasm');
    return response.ok ? await response.arrayBuffer() : null;
  } catch (err) {
    console.warn('dho-kernel.wasm unavailable, using the JS kernel', err);
    return null;
  }
}

// which kernel the worklet reported running: 'wasm', 'js', or null (not yet)
let dspKernel = null;

let audioSetup = null; // Promise, once setup has begun

// Builds the audio graph and the first instrument, once: every caller waits
// on the same setup. Runs at page load (see wireControls), where the
// browser keeps the context suspended until the visitor interacts with the
// page -- see wireAudioUnlock. A failed setup can be retried by calling
// this again.
function ensureAudio() {
  if (!audioSetup) {
    audioSetup = setupAudio().catch((err) => {
      audioCtx?.close().catch(() => {});
      audioCtx = null;
      workletNode = null;
      audioSetup = null;
      throw err;
    });
  }
  return audioSetup;
}

async function setupAudio() {
  // a `uri=` instrument decides the context's sample rate and what plays
  await shareReady;

  audioCtx = createAudioContext();
  audioCtx.addEventListener('statechange', () => {
    // e.g. iOS interrupting audio for a call: needs a fresh interaction
    if (audioCtx && audioCtx.state !== 'running') userActivated = false;
    renderAudioHint();
  });
  if (userActivated) resumeAudio(); // interacted while the page was loading
  const [wasmBytes] = await Promise.all([
    fetchKernelWasm(),
    audioCtx.audioWorklet.addModule('dho-processor.js'),
  ]);

  workletNode = new AudioWorkletNode(audioCtx, 'dho-processor', {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [2],
    processorOptions: { wasmBytes },
  });
  workletNode.port.onmessage = (event) => {
    if (event.data && event.data.type === 'kernel') {
      dspKernel = event.data.kernel;
      console.info(`dho-processor: ${dspKernel} DSP kernel @ ${audioCtx.sampleRate} Hz`);
    }
  };

  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 2048;

  // single-IR convolution reverb: workletNode splits into a dry path and a
  // convolved wet path, both summed into analyser -> destination. The
  // scope taps the post-reverb signal, i.e. what's actually audible.
  convolverNode = audioCtx.createConvolver();
  // normalize (default true) auto-scales each IR to a comparable loudness --
  // useful here since random picks range from small drum rooms to huge halls
  // with very different raw impulse energy.
  convolverNode.normalize = true;
  dryGain = audioCtx.createGain();
  wetGain = audioCtx.createGain();
  dryGain.gain.value = 1;
  wetGain.gain.value = 0;

  workletNode.connect(dryGain);
  workletNode.connect(convolverNode);
  convolverNode.connect(wetGain);
  dryGain.connect(analyser);
  wetGain.connect(analyser);
  analyser.connect(audioCtx.destination);

  workletNode.parameters.get('inputGain').setValueAtTime(dbToGain(currentInputGainDb()), audioCtx.currentTime);
  workletNode.port.postMessage({ type: 'configure', n1: state.n1, n2: state.n2 });
  workletNode.port.postMessage({ type: 'setExcitationMode', mode: state.excitationMode });
  workletNode.port.postMessage({ type: 'setPulseRate', rate: state.pulseRate });
  // already holds a share link's values, if there was one (syncControlsFromShare)
  workletNode.parameters.get('masterGain').setValueAtTime(state.volume, audioCtx.currentTime);
  workletNode.parameters.get('modDepth').setValueAtTime(state.modDepth, audioCtx.currentTime);

  if (loadedShare) {
    lastParams = loadedShare.params;
    workletNode.port.postMessage({ type: 'setParams', params: lastParams });
    syncExcitationModeUI();
    renderParamsPanel(lastParams);
    if (loadedShare.reverbFile) {
      applyReverbSelection(loadedShare.reverbFile, loadedShare.reverbMix);
    } else {
      applyReverbMix(loadedShare.reverbMix);
    }
  } else {
    randomizeAll();
  }

  drawScope();
}

// Copies a decoded instrument's surrounding settings (decodeShareState's
// result) into `state` and the menu's controls -- not its audio params,
// which need the worklet (see ensureAudio's `loadedShare` branch and
// applyInstrument).
function syncControlsFromShare(share) {
  const byId = (id) => document.getElementById(id);
  // the UI only ever generates/shares square instruments (n1 === n2 -- see
  // nodeCountSelect), but decodeShareState still reads them as two
  // separate fields; a v2+ link should always have them equal, so either
  // one picks the right <option>.
  state.n1 = share.n1;
  state.n2 = share.n2;
  state.strategy = share.strategy;
  state.excitationMode = share.excitationMode;
  state.pulseRate = share.pulseRate;
  state.sparsity = share.sparsity;
  state.volume = share.volume;
  state.modDepth = share.modDepth;

  byId('nodeCountSelect').value = share.n1;
  byId('excitationModeSelect').value = share.excitationMode;
  byId('excitationModeSelect').disabled = share.params.engine.type === 'resonator';
  byId('pulseRateSlider').value = share.pulseRate;
  byId('pulseRateLabel').textContent = `${share.pulseRate.toFixed(0)} Hz`;
  byId('sparsitySlider').value = share.sparsity;
  byId('sparsityLabel').textContent = share.sparsity.toFixed(2);
  byId('volumeSlider').value = share.volume;
  byId('modDepthSlider').value = share.modDepth;
  byId('modDepthLabel').textContent = share.modDepth.toFixed(2);
  byId('reverbMixSlider').value = share.reverbMix;
}

// --- Presets & performances (localStorage) -----------------------------------
// Both live in this origin's localStorage as JSON arrays. An instrument is
// stored as the same binary blob a share link carries (encodeShareState),
// base64url-encoded -- ~42K characters at 64x64 nodes -- plus the input
// gain, which share links also keep outside the blob. A performance is a
// snapshot of the instrument at the moment recording started, plus every
// strike sent while recording (see sendStrike): only strikes/plucks for
// now, since they're sparse discrete events; continuous excite, damping
// and tension-mod gestures aren't captured.
const PRESETS_KEY = 'dho-synth:presets';
const PERFORMANCES_KEY = 'dho-synth:performances';
// browsers allow roughly 5M UTF-16 characters of localStorage per origin
const STORAGE_BUDGET_CHARS = 5 * 1024 * 1024;

function readStore(key) {
  try {
    const items = JSON.parse(localStorage.getItem(key));
    return Array.isArray(items) ? items : [];
  } catch (err) {
    return [];
  }
}

function writeStore(key, items) {
  try {
    localStorage.setItem(key, JSON.stringify(items));
    return true;
  } catch (err) {
    alert(err && err.name === 'QuotaExceededError'
      ? 'Browser storage is full. Delete some presets or performances (Saved tab) and try again.'
      : `Couldn't save: ${err && err.message}`);
    return false;
  }
}

function storeId() {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function defaultItemName(kind) {
  return `${kind} ${new Date().toLocaleString()}`;
}

// The current instrument (and everything a share link carries), or null
// before one has been generated/loaded.
function snapshotInstrument() {
  const bytes = encodeShareState();
  if (!bytes) return null;
  return {
    data: bytesToBase64Url(bytes),
    inputGainDb: currentInputGainDb(),
    n1: state.n1,
    n2: state.n2,
    strategy: state.strategy,
    engine: currentEngineType(),
  };
}

// Loads a stored instrument snapshot live: starts audio if needed, resizes
// the worklet and planes if the node count differs, and applies params,
// controls, input gain and reverb -- the runtime counterpart of
// ensureAudio's `loadedShare` branch. The AudioContext's sample rate is
// fixed at creation (see preferredSampleRate), so a trained instrument
// loaded this way runs at whatever rate the context already has.
async function applyInstrument(instrument) {
  const share = decodeShareState(base64UrlToBytes(instrument.data));
  await startAudio();
  endRecordingOnInstrumentChange();

  const resized = share.n1 !== state.n1 || share.n2 !== state.n2;
  syncControlsFromShare(share);
  if (resized) workletNode.port.postMessage({ type: 'configure', n1: state.n1, n2: state.n2 });
  resetPlanes();

  lastParams = share.params;
  workletNode.port.postMessage({ type: 'setParams', params: lastParams });
  workletNode.port.postMessage({ type: 'setPulseRate', rate: state.pulseRate });
  syncExcitationModeUI();
  syncStrategyUI();
  renderParamsPanel(lastParams);
  workletNode.parameters.get('masterGain').setValueAtTime(share.volume, audioCtx.currentTime);
  workletNode.parameters.get('modDepth').setValueAtTime(share.modDepth, audioCtx.currentTime);

  const gainSlider = document.getElementById('inputGainSlider');
  gainSlider.value = instrument.inputGainDb || 0;
  gainSlider.dispatchEvent(new Event('input')); // updates its label and the AudioParam

  if (share.reverbFile) {
    applyReverbSelection(share.reverbFile, share.reverbMix);
  } else {
    reverbGeneration++; // supersede any IR load still in flight (e.g. a first randomize's)
    if (convolverNode) convolverNode.buffer = null;
    state.reverb = { file: null, mix: share.reverbMix, loading: false };
    applyReverbMix(share.reverbMix);
    renderReverbInfo();
  }
}

// --- strikes: the one path every strike takes, so it can be recorded -----
// A recorded event is [ms since the first event, [j, w, j, w, ...]] -- only
// the nonzero weights, rounded to 4 decimals (a tent touches ~2 nodes; an
// AR strike about half of them).
let recording = null; // { startedAt, instrument, events }

function sendStrike(weights, { record = true } = {}) {
  if (!workletNode) return;
  // With audio locked (a touch only unlocks it on release), strikes would
  // queue up and all sound at once later, so drop them. Once the visitor has
  // interacted, resuming is already under way, so the first note still plays.
  if (audioCtx.state !== 'running' && !userActivated) return;
  workletNode.port.postMessage({ type: 'strike', weights });
  if (record && recording) {
    const flat = [];
    weights.forEach((w, j) => {
      if (Math.abs(w) > 1e-4) flat.push(j, Math.round(w * 1e4) / 1e4);
    });
    recording.events.push([performance.now() - recording.startedAt, flat]);
    renderRecordButton();
  }
}

function strikeWeightsFromEvent(flat, n1) {
  const weights = new Array(n1).fill(0);
  for (let i = 0; i < flat.length; i += 2) {
    if (flat[i] < n1) weights[flat[i]] = flat[i + 1];
  }
  return weights;
}

function renderRecordButton() {
  const btn = document.getElementById('recordBtn');
  if (!btn) return;
  btn.classList.toggle('recording', !!recording);
  // icon-only (index.html swaps the icon on .recording), so the text goes here
  btn.setAttribute('aria-label', recording ? 'Stop recording' : 'Record');
  btn.title = recording ? `Stop recording (${recording.events.length})` : 'Record';
}

async function startRecording() {
  await startAudio();
  const instrument = snapshotInstrument();
  if (!instrument) return;
  stopPlayback();
  recording = { startedAt: performance.now(), instrument, events: [] };
  renderRecordButton();
}

// Ends the current recording, offering to save it if anything was struck.
function stopRecording(reason) {
  const rec = recording;
  recording = null;
  renderRecordButton();
  if (!rec) return;
  if (rec.events.length === 0) {
    alert(`${reason ? `${reason} ` : ''}Nothing was recorded: only strikes/plucks are recorded (Strike excitation mode, or a trained instrument).`);
    return;
  }
  const name = prompt(`${reason ? `${reason} ` : ''}Name this performance:`, defaultItemName('Performance'));
  if (name === null) return;
  // trim leading silence
  const t0 = rec.events[0][0];
  const events = rec.events.map(([t, flat]) => [Math.round(t - t0), flat]);
  const items = readStore(PERFORMANCES_KEY);
  items.unshift({
    id: storeId(),
    name: name.trim() || defaultItemName('Performance'),
    created: Date.now(),
    instrument: rec.instrument,
    durationMs: events[events.length - 1][0],
    events,
  });
  if (writeStore(PERFORMANCES_KEY, items)) renderLibrary();
}

// A recording is tied to the instrument it started on, so anything that
// replaces the instrument (randomize, re-rolled routers, node count, a
// loaded preset) ends it first.
function endRecordingOnInstrumentChange() {
  if (recording) stopRecording('The instrument changed, so recording stopped.');
}

// --- playback ---------------------------------------------------------------
let playback = null; // { id, timers }

function stopPlayback() {
  if (!playback) return;
  for (const t of playback.timers) clearTimeout(t);
  playback = null;
  renderLibrary();
}

async function playPerformance(perf) {
  if (recording) {
    alert('Stop recording before playing a performance.');
    return;
  }
  stopPlayback();
  await applyInstrument(perf.instrument);
  const n1 = state.n1;
  const timers = perf.events.map(([t, flat]) =>
    setTimeout(() => sendStrike(strikeWeightsFromEvent(flat, n1), { record: false }), t));
  timers.push(setTimeout(stopPlayback, perf.durationMs + 50));
  playback = { id: perf.id, timers };
  renderLibrary();
}

// --- presets ----------------------------------------------------------------
async function savePreset() {
  await startAudio();
  const instrument = snapshotInstrument();
  if (!instrument) return;
  const name = prompt('Name this preset:', defaultItemName('Preset'));
  if (name === null) return;
  const items = readStore(PRESETS_KEY);
  items.unshift({ id: storeId(), name: name.trim() || defaultItemName('Preset'), created: Date.now(), instrument });
  if (writeStore(PRESETS_KEY, items)) renderLibrary();
}

function deleteStoredItem(key, item, kind) {
  if (!confirm(`Delete ${kind} "${item.name}"? This can't be undone.`)) return;
  if (key === PERFORMANCES_KEY && playback && playback.id === item.id) stopPlayback();
  writeStore(key, readStore(key).filter((it) => it.id !== item.id));
  renderLibrary();
}

// --- Saved tab --------------------------------------------------------------
function formatKB(chars) {
  return `${((chars * 2) / 1024).toFixed(0)} KB`;
}

function formatDuration(ms) {
  const s = Math.round(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function instrumentSummary(instrument) {
  const engine = instrument.engine && instrument.engine !== 'legacy' ? `, trained (${instrument.engine})` : '';
  return `${instrument.n1} nodes, ${instrument.strategy}${engine}`;
}

// One Saved-tab entry as a miniature print: series line (kind and number left,
// date right), wide-caps title, data lines, then a ruled footer of actions.
function libraryItem(item, series, metaLines, actions) {
  const li = document.createElement('li');
  const head = document.createElement('div');
  head.className = 'series';
  const left = document.createElement('span');
  left.textContent = series;
  const right = document.createElement('span');
  right.textContent = new Date(item.created).toLocaleDateString();
  head.append(left, right);
  const name = document.createElement('div');
  name.className = 'library-name';
  name.textContent = item.name; // user-entered: never innerHTML
  const sub = document.createElement('div');
  sub.className = 'library-meta';
  for (const line of metaLines) {
    const d = document.createElement('div');
    d.textContent = line;
    sub.appendChild(d);
  }
  const buttons = document.createElement('div');
  buttons.className = 'library-actions';
  for (const [label, onClick, cls] of actions) {
    const b = document.createElement('button');
    b.textContent = label;
    if (cls) b.className = cls;
    b.addEventListener('click', onClick);
    buttons.appendChild(b);
  }
  li.append(head, name, sub, buttons);
  return li;
}

function renderLibrary() {
  const presetList = document.getElementById('presetList');
  const perfList = document.getElementById('performanceList');
  if (!presetList || !perfList) return;

  const presets = readStore(PRESETS_KEY);
  const seriesNo = (i, n) => `${String(i + 1).padStart(2, '0')} / ${String(n).padStart(2, '0')}`;
  presetList.replaceChildren(...presets.map((p, i) => libraryItem(
    p,
    `Preset · ${seriesNo(i, presets.length)}`,
    [
      instrumentSummary(p.instrument),
      `${new Date(p.created).toLocaleTimeString()} · ${formatKB(JSON.stringify(p).length)}`,
    ],
    [
      ['Load', () => applyInstrument(p.instrument)],
      ['Delete', () => deleteStoredItem(PRESETS_KEY, p, 'preset'), 'danger'],
    ],
  )));
  document.getElementById('presetEmpty').hidden = presets.length > 0;

  const perfs = readStore(PERFORMANCES_KEY);
  perfList.replaceChildren(...perfs.map((p, i) => {
    const playing = playback && playback.id === p.id;
    return libraryItem(
      p,
      `Performance · ${seriesNo(i, perfs.length)}`,
      [
        `${formatDuration(p.durationMs)} · ${p.events.length} strikes`,
        instrumentSummary(p.instrument),
        `${new Date(p.created).toLocaleTimeString()} · ${formatKB(JSON.stringify(p).length)}`,
      ],
      [
        playing ? ['Stop', stopPlayback, 'active'] : ['Play', () => playPerformance(p)],
        ['Load instrument', () => applyInstrument(p.instrument)],
        ['Delete', () => deleteStoredItem(PERFORMANCES_KEY, p, 'performance'), 'danger'],
      ],
    );
  }));
  document.getElementById('performanceEmpty').hidden = perfs.length > 0;

  const usage = document.getElementById('storageUsage');
  try {
    let used = 0;
    for (const key of [PRESETS_KEY, PERFORMANCES_KEY]) used += (localStorage.getItem(key) || '').length;
    usage.textContent =
      `Using about ${formatKB(used)} of roughly ${formatKB(STORAGE_BUDGET_CHARS)} of this browser's storage for this site.`;
  } catch (err) {
    usage.textContent = "This browser isn't allowing this page to use local storage, so nothing can be saved.";
  }
}

function wireLibrary() {
  document.getElementById('savePresetBtn').addEventListener('click', savePreset);
  document.getElementById('recordBtn').addEventListener('click', () => {
    if (recording) stopRecording();
    else startRecording();
  });
  // another tab of this page may have changed the library
  window.addEventListener('storage', (e) => {
    if (e.key === PRESETS_KEY || e.key === PERFORMANCES_KEY) renderLibrary();
  });
  renderRecordButton();
  renderLibrary();
}

// Spatial control planes: each plane lays its target nodes left-to-right and
// turns pointer position into a per-node weight vector via a triangular
// "tent" kernel centered on the pointer's X position -- a single click
// targets one node, dragging sweeps/crossfades between neighbors, and
// multiple simultaneous touches (independent pointerIds) can target several
// nodes at once. Three planes exist, grouped by control *type* rather than
// mirroring the network's per-layer structure: energy (into layer 1), and
// one plane each for damping and tension-mod, which drive both layers at once
// -- see buildPlanes() below for how they're wired up and ordered on the page.
const STRIKE_PEAK = 1.6;

function nodePositions(n) {
  const positions = [];
  for (let j = 0; j < n; j++) positions.push((j + 0.5) / n);
  return positions;
}

// The "tent kernel": one active point at normalized x contributes a weight to
// every node, falling off linearly to zero at the node's neighbors. Shared by
// createPlane (which sums this over all its active points) and strikeAt.
function tentWeights(x, n) {
  const positions = nodePositions(n);
  const halfWidth = 1 / n;
  const weights = new Array(n).fill(0);
  for (let j = 0; j < n; j++) {
    const dist = Math.abs(x - positions[j]);
    weights[j] = Math.max(0, 1 - dist / halfWidth) * STRIKE_PEAK;
  }
  return weights;
}

// `getNodeCount` sets how many markers the plane shows. `sendMessage` gets the
// weights for that many nodes, plus a `weightsFor(n)` that lays the same
// pointers over any other node count, for planes driving layers whose sizes
// may differ.
function createPlane(elementId, getNodeCount, sendMessage, onCrossing) {
  const el = document.getElementById(elementId);
  const pointers = new Map(); // id -> { x, level }: normalized x and pressure, both in [0, 1]
  const lastCell = new Map(); // id -> nearest node index, for onCrossing

  function computeWeights(n = getNodeCount()) {
    const weights = new Array(n).fill(0);
    for (const { x, level } of pointers.values()) {
      const tent = tentWeights(x, n);
      for (let j = 0; j < n; j++) weights[j] += tent[j] * level;
    }
    return weights;
  }

  function send() {
    const weights = computeWeights();
    if (workletNode) sendMessage(weights, computeWeights);
    updateMarkerRow(`#${elementId} .node-marker`, weights);
  }

  // Fires whenever a point newly lands, or drags across into a different
  // nearest node -- an edge-triggered "you just struck this node" event, as
  // opposed to `send()`'s continuous "here's the current weight level."
  function checkCrossing(id, x) {
    if (!onCrossing) return;
    const n = getNodeCount();
    const cell = n > 1 ? Math.round(x * (n - 1)) : 0;
    if (lastCell.get(id) !== cell) {
      lastCell.set(id, cell);
      onCrossing(computeWeights());
    }
  }

  // The single entry point for "a point (a real PointerEvent, or a synthetic
  // id for an AR-tracked fingertip) is active at normalized x" -- both input
  // sources funnel through here, so there's exactly one path for weight
  // computation, message-sending and marker updates.
  function setPointer(id, x) {
    pointers.set(id, { x, level: 1 });
    checkCrossing(id, x);
    send();
  }

  // The same for a discrete, pressure-sensitive hit (a MIDI pad). Unlike a
  // crossing, it strikes only its own node(s), at its own level, so playing a
  // second pad doesn't re-strike the ones still held.
  function press(id, x, level) {
    pointers.set(id, { x, level });
    if (onCrossing) onCrossing(tentWeights(x, getNodeCount()).map((w) => w * level));
    send();
  }

  // Changes how hard an already active point is pressing, without striking.
  function setLevel(id, level) {
    const p = pointers.get(id);
    if (!p) return;
    p.level = level;
    send();
  }

  function clearPointer(id) {
    pointers.delete(id);
    lastCell.delete(id);
    send();
  }

  function normalizedX(e) {
    const rect = el.getBoundingClientRect();
    return Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
  }

  el.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    el.classList.add('active');
    setPointer(e.pointerId, normalizedX(e));
  });
  el.addEventListener('pointermove', (e) => {
    if (!pointers.has(e.pointerId)) return;
    setPointer(e.pointerId, normalizedX(e));
  });
  const release = (e) => {
    clearPointer(e.pointerId);
    if (pointers.size === 0) el.classList.remove('active');
  };
  el.addEventListener('pointerup', release);
  el.addEventListener('pointercancel', release);

  return {
    setPointer,
    press,
    setLevel,
    clearPointer,
    clearPointers: () => {
      pointers.clear();
      lastCell.clear();
    },
    rebuildMarkers() {
      el.querySelectorAll('.node-marker').forEach((m) => m.remove());
      for (const pos of nodePositions(getNodeCount())) {
        const marker = document.createElement('div');
        marker.className = 'node-marker';
        marker.style.left = `${pos * 100}%`;
        el.appendChild(marker);
      }
    },
  };
}

let planes = [];

function buildPlanes() {
  const energyPlane = createPlane(
    'energyPlane',
    () => state.n1,
    (weights) => {
      workletNode.port.postMessage({ type: 'excite', weights });
    },
    (weights) => {
      // only meaningful in 'impulse' mode -- the continuous 'excite' weights
      // above still update in every mode (used for visuals, and as the
      // amplitude source for 'pulse' mode's periodic ticks in the processor).
      // A trained resonator always strikes too: its learned excitation mix
      // weights the strike against the held noise/bow drive.
      const strikes = state.excitationMode === 'impulse' || currentEngineType() === 'resonator';
      if (strikes) sendStrike(weights);
    },
  );
  // Damping and tension-mod are per-layer in the model, but each plane drives
  // both layers from the same gesture. Layer sizes can differ, so each layer
  // gets weights computed for its own node count.
  const createBothLayersPlane = (elementId, type) => createPlane(
    elementId,
    () => Math.max(state.n1, state.n2),
    (_weights, weightsFor) => {
      workletNode.port.postMessage({ type, layer: 1, weights: weightsFor(state.n1) });
      workletNode.port.postMessage({ type, layer: 2, weights: weightsFor(state.n2) });
    },
  );
  const dampingPlane = createBothLayersPlane('dampingPlane', 'dampen');
  const tensionModPlane = createBothLayersPlane('tensionModPlane', 'tensionmod');
  planes = [energyPlane, dampingPlane, tensionModPlane];
  for (const plane of planes) plane.rebuildMarkers();

  // Minimal bridge for ar-mode.js (a classic script, main.js, can't export
  // anything an ES module could `import`) to reach the plane objects and
  // shared state/worklet it needs to drive the same setPointer/clearPointer
  // entry points real pointer events use -- intentionally just these three
  // things, not a general API.
  window.DHOSynth = {
    planes: { energyPlane, dampingPlane, tensionModPlane },
    state,
    startAudio,
    strikeAt,
    sendStrike,
    currentEngineType,
    currentKernel: () => dspKernel,
    getWorkletNode: () => workletNode,
    getAudioContext: () => audioCtx,
  };
}

// A strike at normalized position x along layer 1's row, scaled by
// `strength` (0..1) -- for inputs that measure how hard they hit (motion
// mode's flick speed), unlike the energy plane's fixed-strength crossings.
// Sent in every excitation mode: an explicit hit is a hit, and the legacy
// engine's strike handler bumps energy regardless of mode.
function strikeAt(x, strength) {
  if (!workletNode) return;
  const weights = tentWeights(x, state.n1).map((w) => w * strength);
  sendStrike(weights);
}

// Resolves once audio is set up and running; call from a user interaction.
async function startAudio() {
  await ensureAudio();
  if (audioCtx.state !== 'running') await audioCtx.resume();
}

// --- unlocking audio --------------------------------------------------------
// Browsers hold an AudioContext suspended until the visitor interacts with
// the page, and iOS can suspend it again later (a call, the screen locking),
// so any interaction anywhere resumes it, for the life of the page.
let userActivated = false; // has an interaction unlocked audio since it last stopped?

function resumeAudio() {
  audioCtx.resume().catch((err) => console.warn('Could not resume audio', err));
}

function renderAudioHint(failed = false) {
  const hint = document.getElementById('audio-hint');
  hint.textContent = failed
    ? "Audio couldn't load. Tap anywhere to retry"
    : 'Tap anywhere to enable sound';
  hint.hidden = !failed && !!audioCtx && audioCtx.state === 'running';
}

function setUpAudioInBackground() {
  ensureAudio().then(
    () => renderAudioHint(),
    (err) => {
      console.error('Audio setup failed:', err);
      renderAudioHint(true);
    },
  );
}

function wireAudioUnlock() {
  const unlock = (e) => {
    // Not every event counts as an interaction to the browser: a mouse press
    // does, but a touch or pen only does on release, and Escape never does.
    if (e.type === 'pointerdown' && e.pointerType !== 'mouse') return;
    if (e.type === 'keydown' && e.key === 'Escape') return;
    if (audioCtx && audioCtx.state === 'running') return;
    userActivated = true;
    // resume within the event itself: Safari won't honour it after an await
    if (audioCtx) resumeAudio();
    else if (!audioSetup) setUpAudioInBackground(); // an earlier setup failed
  };
  // capture phase, so this runs before the control being touched responds
  for (const type of ['pointerdown', 'pointerup', 'touchend', 'click', 'keydown']) {
    window.addEventListener(type, unlock, { capture: true, passive: true });
  }
}

function resetPlanes() {
  for (const plane of planes) {
    plane.clearPointers();
    plane.rebuildMarkers();
  }
}

function f0Hz(tensionExp) {
  // omega0 = sqrt(tension), tension = 10 ** tensionExp; f0 = omega0 / (2*pi)
  return Math.sqrt(10 ** tensionExp) / (2 * Math.PI);
}

// Compact inline sparkline of a node's 32 FIR taps, so a filter's rough shape
// (broadband/noisy vs. lopsided toward dry) is visible at a glance without a
// 32-column table.
function filterSparkline(taps) {
  const w = 64;
  const h = 20;
  const points = taps
    .map((v, i) => {
      const x = (i / (taps.length - 1)) * w;
      const y = h / 2 - v * (h / 2 - 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
    <line x1="0" y1="${h / 2}" x2="${w}" y2="${h / 2}" style="stroke:var(--line)" stroke-width="1" />
    <polyline points="${points}" fill="none" style="stroke:var(--petrol)" stroke-width="1.2" />
  </svg>`;
}

function renderNodeTable(container, title, nodeParams, showFilter) {
  const filterCols = showFilter ? '<th>filter mix (dry/filt)</th><th>filter taps</th>' : '';
  const rows = nodeParams
    .map((p, i) => {
      const filterCells = showFilter
        ? `
        <td>${p.filterMix[0].toFixed(2)} / ${p.filterMix[1].toFixed(2)}</td>
        <td>${filterSparkline(p.filterTaps)}</td>`
        : '';
      return `
      <tr>
        <td>${i}</td>
        <td>${p.mass.toFixed(2)}</td>
        <td>${p.tensionExp.toFixed(2)}</td>
        <td>${f0Hz(p.tensionExp).toFixed(1)}</td>
        <td>${p.dampLambda.toFixed(2)}</td>
        <td>${p.excitationGain.toFixed(2)}</td>
        <td${p.gain > 1 ? ' class="gain-hot"' : ''}>${p.gain.toFixed(2)}</td>
        ${filterCells}
      </tr>`;
    })
    .join('');
  container.innerHTML = `
    <h3>${title}</h3>
    <table>
      <thead>
        <tr><th>node</th><th>mass</th><th>tensionExp</th><th>f0 (Hz)</th><th>dampLambda</th><th>excGain</th><th>gain (tanh)</th>${filterCols}</tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// Style-guide data colours, mixed into the page ground so the ramp works in
// both colour schemes: a range spanning zero is diverging (vermilion below,
// petrol above), otherwise sequential ground -> petrol.
const MATRIX_MAX_MIX = 0.9; // how far the extremes go toward the pure colour

function matrixCellColor(v, lo, hi) {
  let t;
  let hue = '--petrol';
  if (lo < 0 && hi > 0) {
    t = v < 0 ? v / lo : v / hi;
    if (v < 0) hue = '--verm';
  } else {
    t = (v - lo) / (hi - lo);
  }
  const pct = Math.round(Math.min(1, Math.max(0, t)) * MATRIX_MAX_MIX * 100);
  return `color-mix(in oklab, var(${hue}) ${pct}%, var(--bg))`;
}

// A routing matrix as a colour-only heatmap (row = target node, column =
// source node), scaled to the panel width; each cell's tooltip spells out
// its nodes and value.
function renderMatrix(container, title, matrix, [source, target], lo, hi, decimals = 2) {
  const cols = matrix[0]?.length ?? 0;
  const cells = matrix
    .map((row, k) => row
      .map((v, j) => `<div style="background:${matrixCellColor(v, lo, hi)}" title="${source} node ${j} → ${target} node ${k}: ${v.toFixed(decimals)}"></div>`)
      .join(''))
    .join('');
  const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => matrixCellColor(lo + t * (hi - lo), lo, hi));
  container.innerHTML = `
    <h3>${title}</h3>
    <div class="matrix-heatmap" style="grid-template-columns:repeat(${cols}, 1fr)">${cells}</div>
    <div class="matrix-legend">${lo.toFixed(2)} <span style="background:linear-gradient(to right, ${stops.join(', ')})"></span> ${hi.toFixed(2)}</div>`;
}

function renderParamsPanel(params) {
  const byId = (id) => document.getElementById(id);
  renderNodeTable(byId('layer1Table'), 'Layer 1', params.layer1, true);
  renderNodeTable(byId('layer2Table'), 'Layer 2', params.layer2, true);
  renderMatrix(byId('tensionRouterGrid'), 'Tension router', params.tensionRouter, ['Layer 1', 'layer 2'], ...TENSION_ROUTER_RANGE, 4);
  renderMatrix(byId('forceRouter1Grid'), 'Force router, layer 1 self-routing', params.forceRouter1, ['Layer 1', 'layer 1'], 0, 1.4);
  renderMatrix(byId('forceRouter2Grid'), 'Force router, layer 1 → layer 2', params.forceRouter2, ['Layer 1', 'layer 2'], 0, 1.4);
}

function renderReverbInfo() {
  const container = document.getElementById('reverbInfo');
  if (!container) return;
  const { file, mix, loading, error } = state.reverb;
  const status = loading
    ? ' <span style="color:var(--soft)">(loading...)</span>'
    : error
      ? ' <span style="color:var(--error)">(failed to load -- dry only)</span>'
      : '';
  container.innerHTML = `
    <h3>Reverb</h3>
    <p>
      IR: <strong>${file || '(none yet)'}</strong>${status} &nbsp;&mdash;&nbsp; mix: ${mix.toFixed(2)}
    </p>`;

  const slider = document.getElementById('reverbMixSlider');
  if (slider) slider.value = mix;
}

function updateMarkerRow(selector, weights) {
  const markers = document.querySelectorAll(selector);
  markers.forEach((marker, j) => {
    const w = weights[j] || 0;
    const level = Math.min(1, w / STRIKE_PEAK);
    marker.style.opacity = 0.3 + level * 0.7;
    marker.style.transform = `translate(-50%, -50%) scale(${1 + level * 0.6})`;
  });
}

// 'waveform' (oscilloscope, time-domain) or 'spectrogram' (scrolling
// frequency-domain). Both read from the same AnalyserNode -- it exposes
// time-domain and frequency-domain views of the same underlying analysis
// independently, so no extra audio graph nodes are needed.
let scopeMode = 'waveform';

// A theme colour (a hex custom property in index.html) as [r, g, b].
function themeColor(name) {
  const hex = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const v = parseInt(hex.slice(1), 16);
  return [v >> 16, (v >> 8) & 255, v & 255];
}

function clearScope() {
  const canvas = document.getElementById('scope');
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

function setScopeMode(mode) {
  scopeMode = mode;
  clearScope(); // avoid a stale frame/scroll-trail from the previous mode
}

// Spectrogram frequency axis is log-scaled (20Hz - Nyquist), since the
// synth's audible content sits mostly in the lower part of the spectrum --
// a linear Hz axis would squash almost everything interesting into a thin
// strip at the bottom.
const SPECTROGRAM_MIN_FREQ = 20;

// Draws the output behind the page header. The canvas is transparent wherever
// there's no signal, so silence leaves the header clean; how faint the whole
// thing is comes from #scope's CSS opacity.
const SCOPE_MAX_DPR = 2;
const SCOPE_SILENT_PEAK = 0.004; // waveforms below this fade out

function drawScope() {
  const canvas = document.getElementById('scope');
  canvasCtx = canvas.getContext('2d');
  const timeData = new Float32Array(analyser.fftSize);
  const freqData = new Uint8Array(analyser.frequencyBinCount);
  const logMin = Math.log10(SPECTROGRAM_MIN_FREQ);
  let dpr = 1;

  new ResizeObserver(() => {
    dpr = Math.min(SCOPE_MAX_DPR, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
  }).observe(canvas);

  function drawWaveformFrame() {
    const w = canvas.width;
    const h = canvas.height;
    analyser.getFloatTimeDomainData(timeData);
    canvasCtx.clearRect(0, 0, w, h);
    let peak = 0;
    for (const v of timeData) peak = Math.max(peak, Math.abs(v));
    if (peak < 1e-5) return;
    canvasCtx.globalAlpha = Math.min(1, peak / SCOPE_SILENT_PEAK);
    canvasCtx.lineWidth = 2 * dpr;
    canvasCtx.lineJoin = 'round';
    canvasCtx.strokeStyle = `rgb(${themeColor('--scope-ink')})`;
    canvasCtx.beginPath();
    for (let i = 0; i < timeData.length; i++) {
      const x = (i / timeData.length) * w;
      const y = h / 2 + timeData[i] * h * 0.45;
      if (i === 0) canvasCtx.moveTo(x, y);
      else canvasCtx.lineTo(x, y);
    }
    canvasCtx.stroke();
    canvasCtx.globalAlpha = 1;
  }

  function drawSpectrogramFrame() {
    const w = canvas.width;
    const h = canvas.height;
    analyser.getByteFrequencyData(freqData);
    // scroll the existing image left ('copy' replaces rather than blends, so
    // transparent pixels stay transparent), then paint a fresh right edge
    const step = Math.max(1, Math.round(dpr));
    canvasCtx.globalCompositeOperation = 'copy';
    canvasCtx.drawImage(canvas, -step, 0);
    canvasCtx.globalCompositeOperation = 'source-over';
    const [r, g, b] = themeColor('--scope-ink');
    const nyquist = audioCtx.sampleRate / 2;
    const logMax = Math.log10(nyquist);
    const column = canvasCtx.createImageData(step, h);
    for (let y = 0; y < h; y++) {
      const t = 1 - y / (h - 1);
      const freq = Math.pow(10, logMin + t * (logMax - logMin));
      const bin = Math.min(freqData.length - 1, Math.round((freq / nyquist) * (freqData.length - 1)));
      for (let x = 0; x < step; x++) column.data.set([r, g, b, freqData[bin]], (y * step + x) * 4);
    }
    canvasCtx.putImageData(column, w - step, 0);
  }

  function draw() {
    requestAnimationFrame(draw);
    if (scopeMode === 'waveform') drawWaveformFrame();
    else drawSpectrogramFrame();
  }
  draw();
}

// The menu drawer, holding every control besides the planes, the tabs and the
// header's scope view and record buttons. It stays open while adjusting controls, and closes on
// entering a play mode.
function wireDrawer() {
  const menuBtn = document.getElementById('menuBtn');
  const drawer = document.getElementById('drawer');
  const isOpen = () => drawer.classList.contains('open');
  const setOpen = (open) => {
    if (open === isOpen()) return;
    const hadFocus = drawer.contains(document.activeElement);
    drawer.classList.toggle('open', open);
    menuBtn.setAttribute('aria-expanded', String(open));
    if (open) drawer.focus();
    else if (hadFocus) menuBtn.focus();
  };

  menuBtn.addEventListener('click', () => setOpen(!isOpen()));
  document.getElementById('drawer-scrim').addEventListener('click', () => setOpen(false));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') setOpen(false);
  });
  drawer.addEventListener('click', (e) => {
    if (e.target.closest('#enterArBtn, #enterFullscreenBtn, #enterMotionBtn')) setOpen(false);
  });
}

function wireTabs() {
  const buttons = document.querySelectorAll('.tab-btn');
  const panels = {
    play: document.getElementById('tab-play'),
    params: document.getElementById('tab-params'),
    library: document.getElementById('tab-library'),
  };
  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => b.classList.toggle('active', b === btn));
      for (const [key, el] of Object.entries(panels)) el.hidden = key !== target;
    });
  });
}

// Sub-tabs within a tab (Parameters, Saved): each .subtab-btn shows the
// panel whose id is its data-subtab, and hides those of the other buttons in
// the same .subtabs bar.
function wireSubtabs() {
  for (const bar of document.querySelectorAll('.subtabs')) {
    const buttons = bar.querySelectorAll('.subtab-btn');
    buttons.forEach((btn) => {
      btn.addEventListener('click', () => {
        buttons.forEach((b) => {
          b.classList.toggle('active', b === btn);
          document.getElementById(b.dataset.subtab).hidden = b !== btn;
        });
      });
    });
  }
}

// AR mode (ar-mode.js) is a separate ES module, loaded lazily via dynamic
// import only when actually opened, so its MediaPipe cost is never paid by
// default. Hand-landmark motion fires strikes, random-projected onto the
// layer-1 nodes; it reaches the worklet via window.DHOSynth.
function wireARMode() {
  const enterBtn = document.getElementById('enterArBtn');
  const overlay = document.getElementById('ar-overlay');
  const exitBtn = document.getElementById('ar-exit');
  let arModule = null;

  enterBtn.addEventListener('click', async () => {
    overlay.hidden = false;
    arModule = arModule || await import('./ar-mode.js');
    await arModule.startAR(overlay);
  });
  exitBtn.addEventListener('click', () => {
    arModule?.stopAR();
    overlay.hidden = true;
  });
}

// Full-screen touch mode (fullscreen-mode.js) is a separate ES module,
// loaded lazily via dynamic import only when actually opened, same pattern
// as AR mode. It drives the existing plane objects' setPointer/
// clearPointer entry points (via window.DHOSynth) exactly as real pointer
// events and AR mode do -- it never touches worklet messages directly.
function wireFullscreenMode() {
  const enterBtn = document.getElementById('enterFullscreenBtn');
  const overlay = document.getElementById('fullscreen-overlay');
  const exitBtn = document.getElementById('fullscreen-exit');
  let fullscreenModule = null;

  enterBtn.addEventListener('click', async () => {
    overlay.hidden = false;
    fullscreenModule = fullscreenModule || await import('./fullscreen-mode.js');
    await fullscreenModule.startFullscreen(overlay);
  });
  exitBtn.addEventListener('click', () => {
    fullscreenModule?.stopFullscreen();
    overlay.hidden = true;
  });
}

// Whether to offer motion mode. Desktop browsers expose the motion APIs even
// with no sensors behind them, and iOS won't deliver a reading to probe for
// until permission is granted, so go by the device instead: its primary input
// is touch (a phone or tablet, not a laptop with a touchscreen), and the page
// is served securely, without which browsers withhold the sensors.
function motionModeAvailable() {
  return window.isSecureContext
    && 'DeviceMotionEvent' in window
    && window.matchMedia('(pointer: coarse)').matches;
}

// Motion mode (motion-mode.js, on top of the instrument-agnostic
// motion-input.js) plays the phone like a drumstick: pointing selects a
// layer-1 node, a downward flick strikes it, holding the screen sustains.
// Lazily imported like the other modes; reaches the synth only through
// window.DHOSynth (energy plane setPointer/clearPointer, strikeAt).
function wireMotionMode() {
  const enterBtn = document.getElementById('enterMotionBtn');
  const overlay = document.getElementById('motion-overlay');
  const exitBtn = document.getElementById('motion-exit');
  let motionModule = null;

  enterBtn.hidden = !motionModeAvailable(); // hidden in the markup until known
  enterBtn.addEventListener('click', async () => {
    overlay.hidden = false;
    motionModule = motionModule || await import('./motion-mode.js');
    await motionModule.startMotionMode(overlay);
  });
  exitBtn.addEventListener('click', () => {
    motionModule?.stopMotionMode();
    overlay.hidden = true;
  });
}

// MIDI pad input (midi-input.js), loaded the first time it's enabled. It
// plays the energy plane alongside every other input, so unlike the play
// modes it's a toggle with no overlay of its own.
const MIDI_LAYOUT_KEY = 'dho-synth:midi-layout';

function wireMidiInput() {
  const btn = document.getElementById('midiBtn');
  const options = document.getElementById('midiOptions');
  const layoutSelect = document.getElementById('midiLayoutSelect');
  const status = document.getElementById('midiStatus');
  let midiModule = null;
  let enabled = false;

  // storage can be blocked outright; the choice then just isn't remembered
  try {
    const saved = localStorage.getItem(MIDI_LAYOUT_KEY);
    if ([...layoutSelect.options].some((o) => o.value === saved)) layoutSelect.value = saved;
  } catch (err) { /* keep the default */ }
  layoutSelect.addEventListener('change', () => {
    try { localStorage.setItem(MIDI_LAYOUT_KEY, layoutSelect.value); } catch (err) { /* as above */ }
  });

  const onStatus = (text) => {
    status.textContent = text;
    status.hidden = false;
  };

  // temporary: a running log of what arrives, newest first
  const logEl = document.getElementById('midiLog');
  const log = (text) => {
    const line = document.createElement('div');
    line.textContent = `${(performance.now() / 1000).toFixed(2)} ${text}`;
    logEl.prepend(line);
    while (logEl.childNodes.length > 100) logEl.lastChild.remove();
  };

  btn.addEventListener('click', async () => {
    btn.disabled = true; // while the browser asks for permission
    try {
      if (enabled) {
        midiModule.stopMidi();
        enabled = false;
        status.hidden = true;
      } else {
        midiModule = midiModule || await import('./midi-input.js');
        await midiModule.startMidi({ getLayout: () => layoutSelect.value, onStatus, log });
        enabled = true;
      }
    } catch (err) {
      onStatus(err.message);
    }
    btn.disabled = false;
    btn.textContent = enabled ? 'Disable MPC MIDI input' : 'Enable MPC MIDI input';
    options.hidden = !enabled;
    logEl.hidden = !enabled;
  });
}

async function wireControls() {
  wireAudioUnlock();
  wireDrawer();
  wireTabs();
  wireSubtabs();
  wireLibrary();
  wireARMode();
  wireFullscreenMode();
  wireMotionMode();
  wireMidiInput();

  const randomizeBtn = document.getElementById('randomizeBtn');
  const nodeCountSelect = document.getElementById('nodeCountSelect');
  const volumeSlider = document.getElementById('volumeSlider');
  const inputGainSlider = document.getElementById('inputGainSlider');
  const inputGainLabel = document.getElementById('inputGainLabel');
  const sparsitySlider = document.getElementById('sparsitySlider');
  const sparsityLabel = document.getElementById('sparsityLabel');
  const modDepthSlider = document.getElementById('modDepthSlider');
  const modDepthLabel = document.getElementById('modDepthLabel');
  const dampBiasSlider = document.getElementById('dampBiasSlider');
  const dampBiasLabel = document.getElementById('dampBiasLabel');
  const reverbMixSlider = document.getElementById('reverbMixSlider');
  const scopeModeBtn = document.getElementById('scopeModeBtn');
  const strategySelect = document.getElementById('strategySelect');
  const excitationModeSelect = document.getElementById('excitationModeSelect');
  const pulseRateSlider = document.getElementById('pulseRateSlider');
  const pulseRateLabel = document.getElementById('pulseRateLabel');

  // a `uri=` instrument is still being fetched: the page is disabled
  // behind the loading overlay (see showShareLoading) until it settles, and
  // until everything below is wired to it
  await shareReady;

  // Restore UI state (not audio params yet -- those need workletNode, which
  // doesn't exist until ensureAudio() runs at the end of this function;
  // see the `loadedShare` branch there) from a shared link, if one was parsed
  // at script load or fetched from its `uri`.
  nodeCountSelect.value = state.n1;
  excitationModeSelect.value = state.excitationMode;
  if (loadedShare) {
    syncControlsFromShare(loadedShare);
  }

  syncStrategyUI();
  strategySelect.addEventListener('change', () => {
    state.strategy = strategySelect.value;
    syncStrategyUI();
    randomizeAll();
  });

  excitationModeSelect.addEventListener('change', () => {
    state.excitationMode = excitationModeSelect.value;
    if (workletNode) {
      workletNode.port.postMessage({ type: 'setExcitationMode', mode: state.excitationMode });
    }
  });

  pulseRateSlider.addEventListener('input', () => {
    state.pulseRate = parseFloat(pulseRateSlider.value);
    pulseRateLabel.textContent = `${state.pulseRate.toFixed(0)} Hz`;
    if (workletNode) {
      workletNode.port.postMessage({ type: 'setPulseRate', rate: state.pulseRate });
    }
  });

  scopeModeBtn.addEventListener('click', () => {
    const next = scopeMode === 'waveform' ? 'spectrogram' : 'waveform';
    setScopeMode(next);
    scopeModeBtn.dataset.mode = next;
    const label = next === 'waveform' ? 'Show spectrogram' : 'Show waveform';
    scopeModeBtn.title = label;
    scopeModeBtn.setAttribute('aria-label', label);
  });

  randomizeBtn.addEventListener('click', () => {
    randomizeAll();
  });

  // The instrument is always "square" (n1 === n2) -- a single node-count
  // control, rather than independent layer-1/layer-2 sliders, picked from a
  // short list of powers of two. 32/64 are untested territory for real-time
  // performance (every routing matrix is n x n or n2 x n1, so the per-sample
  // cost of all three routers combined scales with n^2) -- if the audio
  // glitches/underruns at the higher counts, that's the likely reason.
  function reconfigure() {
    endRecordingOnInstrumentChange();
    const n = parseInt(nodeCountSelect.value, 10);
    state.n1 = n;
    state.n2 = n;
    resetPlanes();
    if (workletNode) {
      workletNode.port.postMessage({ type: 'configure', n1: state.n1, n2: state.n2 });
      randomizeAll();
    }
  }
  nodeCountSelect.addEventListener('change', reconfigure);

  const formatDb = (db) => `${db > 0 ? '+' : ''}${db.toFixed(1)} dB`;
  inputGainSlider.min = INPUT_GAIN_DB_RANGE[0];
  inputGainSlider.max = INPUT_GAIN_DB_RANGE[1];
  inputGainSlider.value = loadedInputGainDb;
  inputGainLabel.textContent = formatDb(loadedInputGainDb);
  inputGainSlider.addEventListener('input', () => {
    const db = parseFloat(inputGainSlider.value);
    inputGainLabel.textContent = formatDb(db);
    if (!workletNode) return;
    workletNode.parameters.get('inputGain').setValueAtTime(dbToGain(db), audioCtx.currentTime);
  });

  volumeSlider.addEventListener('input', () => {
    state.volume = parseFloat(volumeSlider.value);
    if (!workletNode) return;
    workletNode.parameters.get('masterGain').setValueAtTime(state.volume, audioCtx.currentTime);
  });

  sparsitySlider.addEventListener('input', () => {
    state.sparsity = parseFloat(sparsitySlider.value);
    sparsityLabel.textContent = state.sparsity.toFixed(2);
    regenerateRouters();
  });

  modDepthSlider.addEventListener('input', () => {
    const depth = parseFloat(modDepthSlider.value);
    modDepthLabel.textContent = depth.toFixed(2);
    state.modDepth = depth;
    if (workletNode) {
      workletNode.parameters.get('modDepth').setValueAtTime(depth, audioCtx.currentTime);
    }
  });

  // Purely a bias on the *next* randomize() -- nothing currently playing is
  // touched, so there's no workletNode/live-parameter update here, unlike
  // sparsity (regenerateRouters) and mod depth (a live AudioParam) above.
  dampBiasSlider.addEventListener('input', () => {
    state.dampBias = parseFloat(dampBiasSlider.value);
    dampBiasLabel.textContent = state.dampBias.toFixed(2);
  });

  reverbMixSlider.addEventListener('input', () => {
    const mix = parseFloat(reverbMixSlider.value);
    state.reverb.mix = mix;
    applyReverbMix(mix);
    renderReverbInfo();
  });

  buildPlanes();

  if (finishShareLoading) finishShareLoading(shareLoadError);

  setUpAudioInBackground();
}

window.addEventListener('DOMContentLoaded', wireControls);
