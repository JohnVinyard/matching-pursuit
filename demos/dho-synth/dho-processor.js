// AudioWorkletProcessor implementing a two-layer bank of damped harmonic
// oscillators (DHOs), where layer 1's raw output modulates layer 2's tension
// through a learned-style routing matrix -- a lightweight, pseudo-physics
// stand-in for spring-mass FM synthesis. The raw control-plane weights that
// drive excitation are themselves routed through a per-layer n x n matrix
// before reaching each layer's nodes (forceRouter1 for layer 1, forceRouter2
// for layer 2's cross-layer excitation) -- mirroring parallel.py, where
// every layer (not just the last) routes the shared control signal through
// its own force_router, rather than layer 1 getting a direct, unrouted pass.
//
// Per-node recurrence (mirrors `damped_harmonic_oscillator` /
// `execute_parallel_layer` in parallel.py), adapted for real-time use:
//
//   energy[n]   = (force[n] / mass + energy[n-1]) * decayCoef   // leaky integrator "excitation" envelope
//   shapeAlpha  = 1 / (2 * mass)                                // fixed unit "static damping" term
//   tensionEff  = 10 ** (tensionExp + tensionMod [+ routed tension from layer 1])
//   omega       = sqrt(|tensionEff - shapeAlpha^2|)
//   phi         = atan2(shapeAlpha, omega)
//   phase[n]    = phase[n-1] + omega * dt                       // integrated, not omega * absolute time
//   z           = (1 / cos(phi)) * energy * cos(phase - phi)
//
// The last line is evaluated as the algebraically identical
//   z = energy * (cos(phase) + (shapeAlpha / omega) * sin(phase))
// (expand cos(phase - phi) and use tan(phi) = shapeAlpha / omega), which
// needs no atan2, cos(phi) or division by it.
//
// `decayCoef` is derived from a continuous-time decay rate (1/sec) so envelope
// timing stays correct regardless of sample rate, unlike the training code's
// synthetic, clip-length-relative time axis. Likewise, phase is integrated
// per-node rather than computed as omega * absolute elapsed time (which is
// what the training code does, fine for a bounded offline clip): with a
// continuously-running real-time instrument, any change in omega -- from
// tensionMod, routed FM, anything -- would otherwise jump the cos() argument
// by roughly Δomega * t, producing an audible click that gets worse the
// longer the instrument has been running.
//
// Each layer-2 node's raw z is then passed through its own random 32-tap FIR
// filter (`instrument.filters` / `fft_convolve` in parallel.py -- done here as
// a plain time-domain convolution since 32 taps is cheap and, unlike an IIR
// design, is unconditionally stable for arbitrary random coefficients), dry/
// filtered-blended via a per-node mix (`instrument.filters_mix`), and *then*
// passed through its own gain + tanh (`torch.tanh(x * instrument.gains[...,
// None])`) before being summed into the output -- filter and nonlinearity are
// both per-node, not single stages applied to the mix.
//
// Performance structure. process() works on a whole render quantum at a
// time, node by node, rather than sample by sample across all nodes:
//   1. every layer-1 node is run for the whole block (layer 1 depends on
//      nothing but its own controls), then FIR-filtered as a block;
//   2. layer 1's output is routed into layer 2's tension as one
//      (n2 x n1) @ (n1 x block) product;
//   3. every layer-2 node is run for the whole block -- layer-2 nodes don't
//      depend on each other, only on the routed tension from step 2.
// Layer 1 has no audio-rate modulation, so whenever its gesture controls
// (damping/tension-mod strips) are settled, its decay, omega and per-sample
// phase rotation are constant over the block: they're computed once and the
// sample loop is transcendental-free (a 2x2 phasor rotation). While a
// gesture's smoothing is still moving, the exact per-sample path runs
// instead. All per-node state lives in flat typed arrays (see Layer).
//
// Steps 1-3 (the "kernel") exist twice: in WebAssembly (kernel/src/lib.rs,
// built to dho-kernel.wasm by kernel/build.sh -- several times faster, with
// SIMD FIR filters and routing), and in JS here (renderJs and the methods
// it calls), used when the WASM module isn't available.  Both run on the
// same arrays: with WASM, they're views into its linear memory (see
// Arena), so message handling below works the same either way.  The two
// must be kept in step.

const FILTER_TAPS = 32;

const LN10 = Math.LN10;
const TWO_PI = 2 * Math.PI;

// Guard against the phi -> +-90deg singularity (1/cos(phi) blowing up) that
// can occur near critical damping -- an existing property of the closed-form
// solution, not something introduced here.  With r = shapeAlpha / omega,
// cos(phi) = 1 / sqrt(1 + r^2), so |cos(phi)| < MIN_COS_PHI exactly when
// r^2 > MIN_COS_PHI_R2; only then does the clamp need computing.
const MIN_COS_PHI = 1e-3;
const MIN_COS_PHI_R2 = 1 / (MIN_COS_PHI * MIN_COS_PHI) - 1;

// The amplitude correction the MIN_COS_PHI clamp implies for the
// cos + r * sin form: (cos(phi) / MIN_COS_PHI) when clamped, else 1.
function phiClampScale(r) {
  const r2 = r * r;
  return r2 > MIN_COS_PHI_R2 ? 1 / (MIN_COS_PHI * Math.sqrt(1 + r2)) : 1;
}

// Per-node excitation (and, separately, damping-boost) weights are driven
// spatially from the main thread -- clicking/tapping/sweeping the bottom half
// of the control plane targets specific layer-1 nodes' force, the top half
// targets their damping -- rather than either being a single global
// AudioParam. Both are smoothed here with a short one-pole filter to avoid
// zipper clicks when the target vector jumps between messages.
const WEIGHT_SMOOTHING_TAU = 0.003;

// A gesture weight within this of its target is snapped to it, so the
// node's coefficients become constant and it can take the fast block path.
const SETTLE_EPS = 1e-6;

// Additional decay rate (1/sec) added at full press-weight when the top
// "increase damping" zone targets a node -- large enough to noticeably
// quicken even a node at the slow end of its natural dampLambda range
// (~0.3, a multi-second sustain) down to a short, percussive decay.
const DAMP_MOD_MAX = 100;

// Additional tensionExp (log10 of tension = omega0^2) added at full
// press-weight when the "tension mod" zone targets a node -- a "deformation"
// gesture: pressing always *raises* tension/pitch, releasing lets it settle
// back to the node's base value. 0.2 in log10(tension) works out to roughly
// a fourth pitch bend at full press (tension is omega0^2, so a pitch ratio r
// needs a tension-exponent delta of 2*log10(r)) -- turned down a bit from
// 0.3 (roughly a fourth-to-fifth) so bends read as less dramatic by default.
const TENSION_MOD_MAX = 0.2;

// Excitation modes shape *how* energy plane weights turn into a driving
// signal for layer 1's leaky-integrator envelope:
//   sustained -- the original behavior: a continuous force proportional to
//     the (smoothed) weight, like bowing/blowing with steady pressure.
//   impulse   -- no continuous force at all; energy is instead bumped
//     directly and instantaneously (a 'strike' message from the main thread,
//     sent on press and on crossing into a new node while dragging), then
//     free-decays per the node's own dampLambda -- a plucked/struck model.
//   pulse     -- also no continuous force; instead the processor itself
//     injects periodic energy bumps at `pulseRate`, amplitude-scaled by
//     whichever nodes are currently held -- a bowed-string stick-slip model.
//   noise     -- the same continuous drive as 'sustained', but multiplied by
//     fresh white noise each sample instead of being a smooth push -- a
//     breath/turbulence model (wind instruments).
const STRIKE_ENERGY_SCALE = 3;
const PULSE_ENERGY_SCALE = 0.4;

// How a node's routed control force becomes its per-sample drive (see
// fillDrive): the excitation modes above, plus the resonator engine's
// trained strike/noise/bow mix.
const DRIVE_NONE = 0;
const DRIVE_SUSTAINED = 1;
const DRIVE_NOISE = 2;
const DRIVE_PULSE = 3;
const DRIVE_RESONATOR = 4;

function driveModeFor(excitationMode) {
  if (excitationMode === 'sustained') return DRIVE_SUSTAINED;
  if (excitationMode === 'noise') return DRIVE_NOISE;
  if (excitationMode === 'pulse') return DRIVE_PULSE;
  return DRIVE_NONE; // 'impulse': strikes only
}

// Engines -- which model the processor runs, set per instrument via
// setParams' `engine` (see defaultEngine):
//   legacy    -- the original web-native model above (envelope x cosine,
//                continuous force), used for instruments randomized here
//                and for v2 share links.  Behavior unchanged, apart from
//                the omega floor/ceiling below.
//   envelope  -- an instrument trained in parallel.py with --integrator
//                control_rate: the same envelope x cosine oscillator, but
//                with parallel.py's output stages (layer 1's tanh(gain) *
//                output_gain before it becomes FM, layer 2 summed with its
//                output_gain rather than averaged) and force scaling.
//   resonator -- trained with --integrator sample_rate: each node is a
//                true resonator, z = exp(-alpha + i*omega) * z + drive /
//                mass, output Re(z) + (x / omega) Im(z) (parallel.py's
//                sample_rate_oscillator), driven by the trained mix of
//                strike / noise / bow excitations.
// Trained engines also carry the training run's clock (timeScale, the
// factor between parallel.py's synthetic time and real seconds, and
// trainSampleRate) so the oscillator's static damping term and the
// excitations' energy match training, and `forceScale`, the trained force
// a full press (weight 1) maps to.
function defaultEngine() {
  return {
    type: 'legacy',
    trainSampleRate: 22050,
    controlRate: 512,
    timeScale: 1,
    forceScale: 1,
    excitationMix: [1, 0, 0], // [strike, noise, bow]
    bowHz: 100,
    outputGain1: 1,
    outputGain2: 1,
  };
}

// parallel.py's MIN_OMEGA_HZ: the lowest frequency a node rings at
const MIN_OMEGA_HZ = 20;
const MIN_OMEGA = TWO_PI * MIN_OMEGA_HZ;
// parallel.py caps omega at 0.95 of its own (training) Nyquist
const MAX_OMEGA_FRACTION = 0.95;

// A node's angular frequency in rad/s: sqrt(|tension - shapeAlpha^2|),
// floored at MIN_OMEGA_HZ and capped below Nyquist -- parallel.py's
// compute_omega.  Trained engines cap at the *training* run's Nyquist,
// since the model never heard anything above it (and running a node
// above the playback Nyquist would alias); see process()'s maxOmega.
function nodeOmega(tensionExp, shapeAlpha2, maxOmega) {
  const omega = Math.sqrt(Math.abs(Math.exp(LN10 * tensionExp) - shapeAlpha2));
  return omega < MIN_OMEGA ? MIN_OMEGA : omega > maxOmega ? maxOmega : omega;
}

// the polyBLEP correction for a unit step at phase 0 (sample_rate_dho.poly_blep)
function polyBlep(t, dt) {
  if (t < dt) {
    const a = t / dt;
    return 2 * a - a * a - 1;
  }
  if (t > 1 - dt) {
    const b = (t - 1) / dt;
    return b * b + 2 * b + 1;
  }
  return 0;
}

// A trained instrument's FIR taps are defined at the training rate; at
// another playback rate the same taps would span a different length of
// time and filter a different band.  Resample them (linearly -- they're
// low-pass by construction, see compute_filters) to the playback rate,
// scaled by 1 / ratio so the passband gain stays the same.
function resampleTaps(taps, ratio) {
  if (Math.abs(ratio - 1) < 1e-6) return Float64Array.from(taps);
  const m = Math.max(1, Math.round(taps.length * ratio));
  const out = new Float64Array(m);
  for (let t = 0; t < m; t++) {
    const pos = t / ratio;
    const i = Math.floor(pos);
    const frac = pos - i;
    const a = i < taps.length ? taps[i] : 0;
    const b = i + 1 < taps.length ? taps[i + 1] : 0;
    out[t] = (a + frac * (b - a)) / ratio;
  }
  return out;
}

// Training never produced anything above its own Nyquist (FM sidebands
// above it alias back down there), so when playing faster than the
// training rate, a trained instrument's output is low-passed there: a
// 4th-order Butterworth, as two biquads.  null when not needed.  (main.js
// runs the AudioContext at the training rate for trained instruments when
// the browser allows, in which case this is never needed.)
const BUTTERWORTH_Q = [0.5412, 1.3066];
function makeOutputFilter(engine) {
  if (engine.type === 'legacy' || sampleRate <= engine.trainSampleRate * 1.01) return null;
  const w0 = (2 * Math.PI * 0.5 * engine.trainSampleRate) / sampleRate;
  const cos = Math.cos(w0);
  return BUTTERWORTH_Q.map((q) => {
    const alpha = Math.sin(w0) / (2 * q);
    const a0 = 1 + alpha;
    return {
      b0: (1 - cos) / 2 / a0, b1: (1 - cos) / a0, b2: (1 - cos) / 2 / a0,
      a1: (-2 * cos) / a0, a2: (1 - alpha) / a0,
      s1: 0, s2: 0,
    };
  });
}

// Linear below LIMIT_KNEE, then a tanh shoulder up to 1: a safety limiter
// for the trained engines' output, which (unlike legacy's per-node-average
// mix) is meant to peak around 1, where a plain tanh would already be
// audibly saturating.
const LIMIT_KNEE = 0.8;
function softLimit(x) {
  const a = Math.abs(x);
  if (a <= LIMIT_KNEE) return x;
  const y = LIMIT_KNEE + (1 - LIMIT_KNEE) * Math.tanh((a - LIMIT_KNEE) / (1 - LIMIT_KNEE));
  return x < 0 ? -y : y;
}

// Largest block the kernels render at once; process() splits a longer
// render quantum into chunks of at most this many samples.  Must match
// BMAX in kernel/src/lib.rs.
const BMAX = 128;

// Longest FIR kernel a node can have (taps beyond it are dropped).  32 taps
// at the training rate resample to ~70 at 48 kHz and ~280 at 192 kHz.
const MAX_TAPS = 512;

// Where per-node arrays live.  Either plain typed arrays (the JS kernel
// only), or views into the WASM kernel's linear memory, carved from a
// region this processor reserves there with memory.grow -- the Rust side
// allocates nothing, so nothing else ever uses that region.  Growing
// memory detaches every existing view, so all arrays are (re)allocated
// together, in configure(), after any growth.
const HEAP_ALLOC = { alloc: (Type, len) => new Type(len), reset() {} };

class Arena {
  constructor(memory) {
    this.memory = memory;
    this.base = 0;
    this.cap = 0;
    this.top = 0;
  }

  // Makes room for `bytes` and starts allocating from the top again.
  reset(bytes) {
    if (bytes > this.cap) {
      // a fresh region; any previous one is abandoned (reconfigures are rare)
      const pages = Math.ceil(bytes / 65536);
      this.base = this.memory.grow(pages) * 65536;
      this.cap = pages * 65536;
    }
    this.top = this.base;
  }

  alloc(Type, len) {
    this.top = (this.top + 15) & ~15;
    const offset = this.top;
    this.top += len * Type.BYTES_PER_ELEMENT;
    if (this.top > this.base + this.cap) throw new Error('dho-processor: WASM arena overflow');
    return new Type(this.memory.buffer, offset, len);
  }
}

// Counts what a sequence of allocations needs, for Arena.reset.
class SizingAlloc {
  constructor() {
    this.bytes = 0;
  }

  alloc(Type, len) {
    this.bytes = ((this.bytes + 15) & ~15) + len * Type.BYTES_PER_ELEMENT;
    return new Type(len);
  }
}

// The order LayerDesc's fields appear in, in kernel/src/lib.rs: the Layer
// property each one is the byte offset of, or a number field.
const LAYER_DESC_FIELDS = [
  'n', 'M', 'hs', 'ts', 'mass', 'tensionExp', 'tensionMod', 'dampLambda', 'dampMod',
  'excitationGain', 'gain', 'energy', 'phase', 'zr', 'zi', 'pendingDrive',
  'routedForceTarget', 'routedForce', 'dampTarget', 'damp', 'tensionTarget', 'tension',
  'taps', 'hist', 'firLen',
];
const LAYER_DESC_NUMBERS = new Set(['n', 'M', 'hs', 'ts']);

// One layer's nodes, as flat per-node arrays (structure-of-arrays) rather
// than one object per node.
class Layer {
  constructor(n, allocator) {
    const f64 = (fill = 0) => allocator.alloc(Float64Array, n).fill(fill);
    this.n = n;
    // parameters
    this.mass = f64(1);
    this.tensionExp = f64(5);
    this.tensionMod = f64();
    this.dampLambda = f64(2);
    this.dampMod = f64();
    this.excitationGain = f64(1);
    // per-node gain feeding a tanh saturation, matching `instrument.gains` /
    // `torch.tanh(x * instrument.gains[..., None])` in parallel.py -- applied
    // to each node's own output *before* summing, not as one final limiter.
    this.gain = f64(1);

    // oscillator state: the envelope engines' energy and running phase
    // (kept in (-pi, pi]), the 'resonator' engine's complex phasor z, and
    // any strike force waiting to be added on its next sample
    this.energy = f64();
    this.phase = f64();
    this.zr = f64();
    this.zi = f64();
    this.pendingDrive = f64();

    // control smoothing: the routed force (see recomputeRoutedForce), and
    // the damping / tension-mod gesture strips, each target + current value
    this.routedForceTarget = f64();
    this.routedForce = f64();
    this.dampTarget = f64();
    this.damp = f64();
    this.tensionTarget = f64();
    this.tension = f64();

    // FIR filters.  Each node's raw taps and dry/filtered mix are kept as
    // given, and folded into one effective kernel (mix[1] * taps, plus
    // mix[0] on tap 0), stored row-major in `taps` with row stride `ts`.
    // `firLen` is each row's length up to its last nonzero tap (1 for a
    // dry-only node), and M the longest -- the history length.  Each node's
    // history row (stride `hs`) holds its last M inputs, oldest first,
    // followed by room for one block, so the convolution of a block reads
    // contiguous memory: y[i] = sum_t taps[t] * row[M + i - t].
    // identity filter (all-zero except tap 0) and dry-only mix by default,
    // so an un-randomized node passes its signal through unchanged.
    this.rawTaps = [];
    for (let i = 0; i < n; i++) {
      const t = new Float64Array(FILTER_TAPS);
      t[0] = 1;
      this.rawTaps.push(t);
    }
    this.mixDry = new Float64Array(n).fill(1);
    this.mixWet = new Float64Array(n);
    this.ts = MAX_TAPS;
    this.hs = MAX_TAPS + BMAX;
    this.taps = allocator.alloc(Float32Array, n * this.ts);
    this.hist = allocator.alloc(Float32Array, n * this.hs);
    this.firLen = allocator.alloc(Int32Array, n);
    this.M = 0;
    this.rebuildFilters(null);
  }

  // Rebuilds the folded kernels; clears the history of each node in
  // `changed` (a Set of indices whose taps were replaced), or all of it
  // when null or when the kernel width changes.
  rebuildFilters(changed) {
    const n = this.n;
    let M = 1;
    for (let i = 0; i < n; i++) M = Math.max(M, this.rawTaps[i].length);
    if (M > MAX_TAPS) {
      console.warn(`dho-processor: FIR kernels truncated from ${M} to ${MAX_TAPS} taps`);
      M = MAX_TAPS;
    }
    if (M !== this.M || !changed) {
      this.M = M;
      this.hist.fill(0);
    } else {
      for (const i of changed) this.hist.fill(0, i * this.hs, (i + 1) * this.hs);
    }
    this.taps.fill(0);
    for (let i = 0; i < n; i++) {
      const raw = this.rawTaps[i];
      const base = i * this.ts;
      let len = 0;
      for (let t = 0; t < raw.length && t < M; t++) {
        const v = Math.fround(this.mixWet[i] * raw[t] + (t === 0 ? this.mixDry[i] : 0));
        this.taps[base + t] = v;
        if (v !== 0) len = t + 1;
      }
      this.firLen[i] = len;
    }
  }

  // Writes this layer's LayerDesc (see kernel/src/lib.rs) into u32[at..].
  writeDesc(u32, at) {
    for (let f = 0; f < LAYER_DESC_FIELDS.length; f++) {
      const key = LAYER_DESC_FIELDS[f];
      u32[at + f] = LAYER_DESC_NUMBERS.has(key) ? this[key] : this[key].byteOffset;
    }
  }

  silence() {
    this.energy.fill(0);
    this.zr.fill(0);
    this.zi.fill(0);
    this.pendingDrive.fill(0);
  }
}

// Writes a router sent from the main thread (array-of-arrays, row k =
// target node k's weights over source nodes j) into `flat`, a flat,
// row-major (nRows x nCols) Float32Array, the layout process() indexes into.
function flattenRouter(rows, nRows, nCols, flat) {
  flat.fill(0);
  if (!rows) return;
  for (let k = 0; k < nRows; k++) {
    const row = rows[k];
    if (!row) continue;
    for (let j = 0; j < nCols; j++) flat[k * nCols + j] = row[j] || 0;
  }
}

class DHOProcessor extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      {
        // pre-tanh multiplier on the final mix -- since it's applied before
        // the closing soft clip, a large value doesn't just get "too loud",
        // it saturates into a gentle compressor/limiter, which is exactly
        // what's needed to compensate for how quiet some settings can be
        // (high sparsity, unlucky random gain/damping draws, etc.) without
        // risking clipping/instability -- tanh bounds the output regardless
        // of how large this gets.
        name: 'masterGain',
        defaultValue: 0.6,
        minValue: 0,
        maxValue: 10,
        automationRate: 'k-rate',
      },
      {
        // input gain: scales every force entering the instrument --
        // sustained/noise forces, strikes and pulses, on both layers --
        // before the nodes, so (unlike masterGain, which comes after each
        // node's tanh) it sets how hard the per-node tanh saturations are
        // driven.  For matching a trained instrument's operating level: if
        // the demo's control levels are louder than the training data's,
        // the same instrument distorts here when it didn't in training.
        // Everything up to the per-node tanh is linear in the forces, so
        // this scales layer 1's output, and with it the FM it applies to
        // layer 2, by the same factor (as louder input would in training).
        name: 'inputGain',
        defaultValue: 1,
        minValue: 0,
        maxValue: 100,
        automationRate: 'k-rate',
      },
      {
        // live scalar on the routed tension-modulation (FM) contribution --
        // 1 = depth as generated by tensionRouter, down to 0.1 = mostly
        // tamed, up to 10 = well beyond the random router range for
        // deliberately extreme FM. TENSION_ROUTER_RANGE in main.js still
        // sets what a "normal" randomized depth looks like at modDepth=1.
        name: 'modDepth',
        defaultValue: 1,
        minValue: 0.1,
        maxValue: 10,
        automationRate: 'k-rate',
      },
    ];
  }

  constructor(options) {
    super();

    // The WASM kernel (kernel/src/lib.rs), if main.js could fetch it and
    // this browser can run it; otherwise the JS kernel below does the same
    // work.  AudioWorkletGlobalScope has no fetch, so main.js passes the
    // module's bytes in.
    this.wasm = null;
    this.arena = null;
    const bytes = options && options.processorOptions && options.processorOptions.wasmBytes;
    if (bytes) {
      try {
        const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
        this.wasm = instance.exports;
        this.arena = new Arena(this.wasm.memory);
        this.wasm.seed((Math.random() * 0x100000000) >>> 0);
      } catch (err) {
        console.warn('dho-processor: WASM kernel unavailable, using the JS kernel', err);
        this.wasm = null;
        this.arena = null;
      }
    }

    this.configure(8, 8);
    this.port.postMessage({ type: 'kernel', kernel: this.wasm ? 'wasm' : 'js' });
    this.weightSmoothing = 1 - Math.exp(-1 / (sampleRate * WEIGHT_SMOOTHING_TAU));

    // latest inputGain AudioParam value, kept for 'strike' messages, which
    // are handled between process() calls and so can't read parameters
    this.inputGain = 1;

    this.excitationMode = 'sustained';
    this.pulseRate = 100; // Hz
    this.pulsePhase = 0;

    this.engine = defaultEngine();
    this.outputFilter = null;
    // the 'resonator' engine's bow (sawtooth) phase, in cycles -- one bow
    // for the whole instrument, as in parallel.py
    this.bowPhase = 0;

    this.port.onmessage = (event) => this.handleMessage(event.data);
  }

  configure(n1, n2) {
    this.n1 = n1;
    this.n2 = n2;
    if (this.arena) {
      // size everything first: growing memory would detach earlier views
      const sizing = new SizingAlloc();
      this.allocateState(sizing);
      this.arena.reset(sizing.bytes + 1024);
      this.allocateState(this.arena);
    } else {
      this.allocateState(HEAP_ALLOC);
    }
  }

  // Every array the kernels touch, from `allocator` (see Arena).
  allocateState(allocator) {
    const { n1, n2 } = this;
    this.layer1 = new Layer(n1, allocator);
    this.layer2 = new Layer(n2, allocator);
    // Routing matrices are flat, row-major Float32Arrays (row k = target
    // node k's weights over source nodes j, i.e. router[k * nCols + j]).
    // tensionRouter: influence of layer1 node j's output on layer2 node k's tension
    this.tensionRouter = allocator.alloc(Float32Array, n2 * n1);
    // forceRouter1: layer 1's own self-routing -- how much raw control
    // weight j (the same weight every layer routes from) drives layer-1
    // node k's own excitation. Mirrors parallel.py, where *every* layer
    // (not just the last) routes the shared control signal through its own
    // n x n force_router.
    this.forceRouter1 = new Float32Array(n1 * n1);
    // forceRouter2: how much pressing/targeting layer1 node j drives layer2 node k's excitation
    this.forceRouter2 = new Float32Array(n2 * n1);
    this.targetWeights = new Float32Array(n1);

    // per-block buffers: instrument-wide pulse ticks and bow sawtooth (made
    // in JS, read by either kernel), layer 1's output and the routed
    // tension (f32, as the kernels' SIMD stages want them), the layer-2 mix
    this.ticks = allocator.alloc(Uint8Array, BMAX);
    this.saw = allocator.alloc(Float64Array, BMAX);
    this.z1 = allocator.alloc(Float32Array, n1 * BMAX);
    this.routed = allocator.alloc(Float32Array, n2 * BMAX);
    this.mix = allocator.alloc(Float64Array, BMAX);
    // the JS kernel's own scratch
    this.drive = new Float64Array(BMAX);
    this.kick = new Float64Array(BMAX);
    this.buf = new Float32Array(BMAX);
    // the WASM kernel's descriptors: a BlockDesc (f64 fields, then u32
    // fields from byte 88), and a LayerDesc per layer
    const block = allocator.alloc(Float64Array, 32);
    this.blockF64 = block;
    this.blockU32 = new Uint32Array(block.buffer, block.byteOffset, 64);
    this.layerDescs = allocator.alloc(Uint32Array, 2 * 32);
  }

  handleMessage(msg) {
    if (msg.type === 'configure') {
      this.configure(msg.n1, msg.n2);
    } else if (msg.type === 'setParams') {
      const p = msg.params;
      if (p.engine) {
        // a different model's state means nothing to the new one -- start silent
        this.engine = { ...defaultEngine(), ...p.engine };
        this.outputFilter = makeOutputFilter(this.engine);
        this.layer1.silence();
        this.layer2.silence();
      }
      this.applyNodeParams(this.layer1, p.layer1);
      this.applyNodeParams(this.layer2, p.layer2);
      if (p.tensionRouter) flattenRouter(p.tensionRouter, this.n2, this.n1, this.tensionRouter);
      if (p.forceRouter1) flattenRouter(p.forceRouter1, this.n1, this.n1, this.forceRouter1);
      if (p.forceRouter2) flattenRouter(p.forceRouter2, this.n2, this.n1, this.forceRouter2);
      this.recomputeRoutedForce();
    } else if (msg.type === 'excite') {
      for (let j = 0; j < this.n1 && j < msg.weights.length; j++) {
        this.targetWeights[j] = msg.weights[j];
      }
      this.recomputeRoutedForce();
    } else if (msg.type === 'dampen') {
      const layer = msg.layer === 2 ? this.layer2 : this.layer1;
      for (let j = 0; j < layer.n && j < msg.weights.length; j++) {
        layer.dampTarget[j] = msg.weights[j];
      }
    } else if (msg.type === 'tensionmod') {
      const layer = msg.layer === 2 ? this.layer2 : this.layer1;
      for (let j = 0; j < layer.n && j < msg.weights.length; j++) {
        layer.tensionTarget[j] = msg.weights[j];
      }
    } else if (msg.type === 'strike' && this.engine.type !== 'legacy') {
      // trained engines: a strike is parallel.py's impulse excitation -- the
      // routed force, landing on *both* layers (each through its own force
      // router, as every layer routes the shared forces in parallel.py).
      // The resonator weights it by the trained strike share and adds it
      // as the next sample's drive; the envelope engine adds force / mass
      // to the envelope, as one frame of parallel.py's `sequential` does.
      const eng = this.engine;
      const scale = this.inputGain * eng.forceScale;
      const layers = [[this.layer1, this.forceRouter1], [this.layer2, this.forceRouter2]];
      for (const [layer, router] of layers) {
        for (let k = 0; k < layer.n; k++) {
          const force = this.routeWeights(router, k, msg.weights) * scale * layer.excitationGain[k];
          if (eng.type === 'resonator') {
            layer.pendingDrive[k] += force * eng.excitationMix[0];
          } else {
            layer.energy[k] += force / layer.mass[k];
          }
        }
      }
    } else if (msg.type === 'strike') {
      // one-shot energy bump for 'impulse' mode -- applied immediately
      // (handleMessage runs on the audio thread between process() calls),
      // not stored as a continuous target the way 'excite' weights are.
      // Routed through forceRouter1 like every other layer-1 excitation
      // pathway, so a strike on node j can also land on whichever nodes
      // forceRouter1 couples it to.
      const l1 = this.layer1;
      for (let k = 0; k < this.n1; k++) {
        l1.energy[k] += this.routeWeights(this.forceRouter1, k, msg.weights) * STRIKE_ENERGY_SCALE * this.inputGain;
      }
      // ...and layer 2 too, through forceRouter2, the same routing its
      // continuous drive uses. Layer 1 is only heard as FM on layer 2, so a
      // strike that skipped layer 2 was silent unless layer 2 was already
      // ringing from a held press. (The trained engines' strike above has
      // always landed on both layers.)
      const l2 = this.layer2;
      for (let k = 0; k < this.n2; k++) {
        l2.energy[k] += this.routeWeights(this.forceRouter2, k, msg.weights) *
          l2.excitationGain[k] * STRIKE_ENERGY_SCALE * this.inputGain;
      }
    } else if (msg.type === 'setExcitationMode') {
      this.excitationMode = msg.mode;
    } else if (msg.type === 'setPulseRate') {
      this.pulseRate = msg.rate;
    }
  }

  // row k of an (? x n1) router dotted with a raw weight vector
  routeWeights(router, k, weights) {
    let routed = 0;
    const base = k * this.n1;
    for (let j = 0; j < this.n1 && j < weights.length; j++) routed += router[base + j] * weights[j];
    return routed;
  }

  applyNodeParams(layer, params) {
    if (!params) return;
    let filtersChanged = false;
    const changed = new Set();
    for (let i = 0; i < layer.n; i++) {
      const src = params[i];
      if (!src) continue;
      if (src.mass !== undefined) layer.mass[i] = src.mass;
      if (src.tensionExp !== undefined) layer.tensionExp[i] = src.tensionExp;
      if (src.tensionMod !== undefined) layer.tensionMod[i] = src.tensionMod;
      if (src.dampLambda !== undefined) layer.dampLambda[i] = src.dampLambda;
      if (src.dampMod !== undefined) layer.dampMod[i] = src.dampMod;
      if (src.excitationGain !== undefined) layer.excitationGain[i] = src.excitationGain;
      if (src.gain !== undefined) layer.gain[i] = src.gain;
      if (src.filterTaps !== undefined) {
        // usually FILTER_TAPS long, but a trained instrument's taps are
        // resampled to the playback rate
        layer.rawTaps[i] = this.engine.type === 'legacy'
          ? Float64Array.from(src.filterTaps)
          : resampleTaps(src.filterTaps, sampleRate / this.engine.trainSampleRate);
        changed.add(i);
        filtersChanged = true;
      }
      if (src.filterMix !== undefined) {
        layer.mixDry[i] = src.filterMix[0];
        layer.mixWet[i] = src.filterMix[1];
        filtersChanged = true;
      }
    }
    if (filtersChanged) layer.rebuildFilters(changed);
  }

  // Recomputes the O(n^2) routed-force targets from the current (raw) target
  // weights and router matrices. Called on 'excite'/'setParams' -- i.e. at
  // UI-event rate -- not from process(), which just smooths each layer's
  // routedForce toward these targets every sample. That's equivalent to
  // routing the smoothed weights, since the routing matrix and the one-pole
  // smoothing recurrence are both linear, so they commute.
  recomputeRoutedForce() {
    for (let k = 0; k < this.n1; k++) {
      this.layer1.routedForceTarget[k] = this.routeWeights(this.forceRouter1, k, this.targetWeights);
    }
    for (let k = 0; k < this.n2; k++) {
      this.layer2.routedForceTarget[k] = this.routeWeights(this.forceRouter2, k, this.targetWeights);
    }
  }

  // Fills this.drive (and, in pulse mode, this.kick) for node j over the
  // block, advancing its routed-force smoothing.  `driveScale` turns the
  // smoothed routed force into the per-sample drive term (already divided
  // by mass); `kickScale` into a pulse tick's direct energy bump.  Returns
  // whether this.kick was filled.
  fillDrive(layer, j, mode, driveScale, kickScale, noiseScale, bowScale, B) {
    const drive = this.drive;
    const ws = this.weightSmoothing;
    const target = layer.routedForceTarget[j];
    let rf = layer.routedForce[j];
    let kicked = false;
    if (mode === DRIVE_SUSTAINED) {
      for (let i = 0; i < B; i++) {
        rf += (target - rf) * ws;
        drive[i] = rf * driveScale;
      }
    } else if (mode === DRIVE_NOISE) {
      for (let i = 0; i < B; i++) {
        rf += (target - rf) * ws;
        drive[i] = rf * driveScale * (Math.random() * 2 - 1);
      }
    } else if (mode === DRIVE_RESONATOR) {
      const saw = this.saw;
      for (let i = 0; i < B; i++) {
        rf += (target - rf) * ws;
        const f = rf * driveScale;
        drive[i] = f !== 0 ? f * (noiseScale * (Math.random() * 2 - 1) + bowScale * saw[i]) : 0;
      }
    } else {
      drive.fill(0);
      if (mode === DRIVE_PULSE) {
        const kick = this.kick;
        const ticks = this.ticks;
        for (let i = 0; i < B; i++) {
          rf += (target - rf) * ws;
          kick[i] = ticks[i] ? rf * kickScale : 0;
        }
        kicked = true;
      } else {
        for (let i = 0; i < B; i++) rf += (target - rf) * ws;
      }
    }
    layer.routedForce[j] = rf;
    return kicked;
  }

  // In-place FIR filter of x[off, off + B) through node j's folded kernel.
  firBlock(layer, j, x, off, B) {
    const L = layer.firLen[j];
    const M = layer.M;
    const taps = layer.taps;
    const tb = j * layer.ts;
    if (L <= 1) {
      // dry-only (or silent) node: no history is needed, since any change
      // of taps clears it anyway
      const t0 = L === 1 ? taps[tb] : 0;
      for (let i = 0; i < B; i++) x[off + i] *= t0;
      return;
    }
    const h = layer.hist;
    const hb = j * layer.hs;
    for (let i = 0; i < B; i++) h[hb + M + i] = x[off + i];
    for (let i = 0; i < B; i++) {
      const q = hb + M + i;
      let s = 0;
      for (let t = 0; t < L; t++) s += taps[tb + t] * h[q - t];
      x[off + i] = s;
    }
    // keep the last M inputs as the next block's history
    h.copyWithin(hb, hb + B, hb + B + M);
  }

  // Envelope-engine (legacy / 'envelope') oscillator for node j over the
  // block, written to out[off, off + B).  `fm`, when given, is the routed
  // tension (already scaled by modDepth) at fm[fmOff + i]; this.drive /
  // this.kick must already be filled (see fillDrive).
  envelopeBlock(layer, j, kicked, fm, fmOff, out, off, B, dt, maxOmega) {
    const drive = this.drive;
    const kick = this.kick;
    const ws = this.weightSmoothing;
    const sa = this.engine.timeScale / (2 * layer.mass[j]);
    const sa2 = sa * sa;
    const baseLambda = layer.dampLambda[j] + layer.dampMod[j];
    const baseTension = layer.tensionExp[j] + layer.tensionMod[j];

    // gesture strips: snap to target once settled, so coefficients are
    // constant and can be hoisted out of the sample loop
    const dTarget = layer.dampTarget[j];
    let dw = layer.damp[j];
    const dampSettled = Math.abs(dTarget - dw) < SETTLE_EPS;
    if (dampSettled) dw = dTarget;
    const tTarget = layer.tensionTarget[j];
    let tw = layer.tension[j];
    const tensionSettled = Math.abs(tTarget - tw) < SETTLE_EPS;
    if (tensionSettled) tw = tTarget;

    // Zero-order-hold discretization of d(energy)/dt = -lambda*energy + force/mass,
    // so steady-state energy stays sample-rate independent (see
    // `parallel_sr_independent` in parallel.py). Using the training code's
    // per-control-frame recurrence directly at full audio rate would integrate
    // the driving force far too often and blow up.
    // dampMod (a per-node base value, plus any live gesture-driven boost)
    // shifts the decay rate additively before use, matching
    // `damp = torch.abs(damping + damp_mod)` in parallel.py.
    let a = 0;
    let b = 0;
    if (dampSettled) {
      const lambda = Math.abs(baseLambda + dw * DAMP_MOD_MAX);
      a = Math.exp(-lambda * dt);
      b = lambda > 1e-8 ? (1 - a) / lambda : dt;
    }

    let e = layer.energy[j];
    let ph = layer.phase[j];
    if (!fm && dampSettled && tensionSettled) {
      // fast path: constant omega, so the phase advance is a fixed rotation
      // of the phasor (cos(phase), sin(phase))
      const omega = nodeOmega(baseTension + tw * TENSION_MOD_MAX, sa2, maxOmega);
      const r = sa / omega;
      const g = phiClampScale(r);
      const gr = g * r;
      const c = Math.cos(omega * dt);
      const s = Math.sin(omega * dt);
      let pr = Math.cos(ph);
      let pi = Math.sin(ph);
      if (kicked) {
        for (let i = 0; i < B; i++) {
          e = a * (e + kick[i]) + b * drive[i];
          const t = c * pr - s * pi;
          pi = s * pr + c * pi;
          pr = t;
          out[off + i] = e * (g * pr + gr * pi);
        }
      } else {
        for (let i = 0; i < B; i++) {
          e = a * e + b * drive[i];
          const t = c * pr - s * pi;
          pi = s * pr + c * pi;
          pr = t;
          out[off + i] = e * (g * pr + gr * pi);
        }
      }
      ph = Math.atan2(pi, pr);
    } else {
      for (let i = 0; i < B; i++) {
        if (!dampSettled) {
          dw += (dTarget - dw) * ws;
          const lambda = Math.abs(baseLambda + dw * DAMP_MOD_MAX);
          a = Math.exp(-lambda * dt);
          b = lambda > 1e-8 ? (1 - a) / lambda : dt;
        }
        if (!tensionSettled) tw += (tTarget - tw) * ws;
        e = a * (kicked ? e + kick[i] : e) + b * drive[i];
        let x = baseTension + tw * TENSION_MOD_MAX;
        if (fm) x += fm[fmOff + i];
        const omega = nodeOmega(x, sa2, maxOmega);
        // integrate phase (phase += omega * dt) rather than using omega *
        // absolute elapsed time -- see the header comment
        ph += omega * dt;
        if (ph > Math.PI) ph -= TWO_PI;
        const r = sa / omega;
        out[off + i] = e * phiClampScale(r) * (Math.cos(ph) + r * Math.sin(ph));
      }
    }
    layer.energy[j] = e;
    layer.phase[j] = ph;
    layer.damp[j] = dw;
    layer.tension[j] = tw;
  }

  // 'resonator' engine oscillator for node j over the block: per sample,
  // parallel.py's sample_rate_oscillator,
  //   z[n] = exp(-alpha + i * omega * dt) * z[n-1] + drive[n] / mass
  //   out  = Re(z) + (x / omega) * Im(z),   x = timeScale / (2 * mass)
  // alpha is the node's decay rate (dampLambda, 1/sec, plus any gesture
  // boost) per sample.  x and omega are both in real-time units here (the
  // share export scales tension by timeScale^2), so x / omega is the same
  // ratio as in training.  Arguments as for envelopeBlock; this.drive is
  // already divided by mass.
  resonatorBlock(layer, j, fm, fmOff, out, off, B, dt, maxOmega) {
    const drive = this.drive;
    const ws = this.weightSmoothing;
    const m = layer.mass[j];
    const sa = this.engine.timeScale / (2 * m);
    const sa2 = sa * sa;
    const baseLambda = layer.dampLambda[j] + layer.dampMod[j];
    const baseTension = layer.tensionExp[j] + layer.tensionMod[j];

    const dTarget = layer.dampTarget[j];
    let dw = layer.damp[j];
    const dampSettled = Math.abs(dTarget - dw) < SETTLE_EPS;
    if (dampSettled) dw = dTarget;
    const tTarget = layer.tensionTarget[j];
    let tw = layer.tension[j];
    const tensionSettled = Math.abs(tTarget - tw) < SETTLE_EPS;
    if (tensionSettled) tw = tTarget;

    let decay = 0;
    if (dampSettled) decay = Math.exp(-Math.abs(baseLambda + dw * DAMP_MOD_MAX) * dt);

    // a strike landed since the last sample: it's the next sample's drive
    drive[0] += layer.pendingDrive[j] / m;
    layer.pendingDrive[j] = 0;

    let zr = layer.zr[j];
    let zi = layer.zi[j];
    if (!fm && dampSettled && tensionSettled) {
      const omega = nodeOmega(baseTension + tw * TENSION_MOD_MAX, sa2, maxOmega);
      const r = sa / omega;
      const c = Math.cos(omega * dt) * decay;
      const s = Math.sin(omega * dt) * decay;
      for (let i = 0; i < B; i++) {
        const nzr = c * zr - s * zi + drive[i];
        zi = s * zr + c * zi;
        zr = nzr;
        out[off + i] = zr + r * zi;
      }
    } else {
      for (let i = 0; i < B; i++) {
        if (!dampSettled) {
          dw += (dTarget - dw) * ws;
          decay = Math.exp(-Math.abs(baseLambda + dw * DAMP_MOD_MAX) * dt);
        }
        if (!tensionSettled) tw += (tTarget - tw) * ws;
        let x = baseTension + tw * TENSION_MOD_MAX;
        if (fm) x += fm[fmOff + i];
        const omega = nodeOmega(x, sa2, maxOmega);
        const c = Math.cos(omega * dt) * decay;
        const s = Math.sin(omega * dt) * decay;
        const nzr = c * zr - s * zi + drive[i];
        zi = s * zr + c * zi;
        zr = nzr;
        out[off + i] = zr + (sa / omega) * zi;
      }
    }
    layer.zr[j] = zr;
    layer.zi[j] = zi;
    layer.damp[j] = dw;
    layer.tension[j] = tw;
  }

  // Both engines families in one pass; for the trained engines ('envelope',
  // 'resonator'; see defaultEngine) this is parallel.py's
  // LayerController.forward, per sample.  Both layers are driven by the
  // same control weights through their own force routers; layer 1's
  // output, tanh(filtered * gain) * output_gain, is routed into layer 2's
  // log10 tension as FM; layer 2's per-node tanh(filtered * gain) *
  // output_gain is summed (not averaged) into the output.  The legacy
  // engine routes layer 1's filtered output unsaturated, and averages
  // layer 2 (by sqrt(n2)) into a final tanh.
  // Fills the WASM kernel's BlockDesc (everything but the block length)
  // and LayerDescs -- see kernel/src/lib.rs for the layout.
  writeBlockDesc(k) {
    const f = this.blockF64;
    f[0] = k.dt;
    f[1] = k.maxOmega;
    f[2] = k.modDepth;
    f[3] = k.forceScale;
    f[4] = k.driveMul;
    f[5] = k.noiseScale;
    f[6] = k.bowScale;
    f[7] = this.engine.timeScale;
    f[8] = this.engine.outputGain1;
    f[9] = this.weightSmoothing;
    f[10] = PULSE_ENERGY_SCALE;
    const u = this.blockU32;
    // u[22] is the block length, set per chunk
    u[23] = k.legacy ? 1 : 0;
    u[24] = k.resonator ? 1 : 0;
    u[25] = k.mode1;
    u[26] = k.mode2;
    const descs = this.layerDescs;
    this.layer1.writeDesc(descs, 0);
    this.layer2.writeDesc(descs, 32);
    u[27] = descs.byteOffset;
    u[28] = descs.byteOffset + 32 * 4;
    u[29] = this.tensionRouter.byteOffset;
    u[30] = this.z1.byteOffset;
    u[31] = this.routed.byteOffset;
    u[32] = this.mix.byteOffset;
    u[33] = this.ticks.byteOffset;
    u[34] = this.saw.byteOffset;
  }

  // The JS kernel: one chunk of B <= BMAX samples, layer 1 into z1, the
  // tension routing into routed, layer 2's per-node outputs summed into
  // mix -- the same work as `process` in kernel/src/lib.rs.
  renderJs(B, k) {
    const { dt, maxOmega, modDepth, forceScale, driveMul, noiseScale, bowScale, legacy, resonator, mode1, mode2 } = k;
    const n1 = this.n1;
    const n2 = this.n2;
    const l1 = this.layer1;
    const l2 = this.layer2;
    const outputGain1 = this.engine.outputGain1;

    // --- layer 1, node by node --------------------------------------------
    const z1 = this.z1;
    for (let j = 0; j < n1; j++) {
      const m = l1.mass[j];
      const fs = forceScale * l1.excitationGain[j];
      const kicked = this.fillDrive(
        l1, j, mode1, (fs * driveMul) / m, legacy ? fs * PULSE_ENERGY_SCALE : fs / m, noiseScale, bowScale, B);
      const off = j * B;
      if (resonator) this.resonatorBlock(l1, j, null, 0, z1, off, B, dt, maxOmega);
      else this.envelopeBlock(l1, j, kicked, null, 0, z1, off, B, dt, maxOmega);
      // layer 1's own FIR filter shapes the signal that goes on to modulate
      // layer 2's tension -- consistent with execute_parallel_layer, where
      // every layer's filter is applied before its output feeds the next
      // layer, not just the final/audible one.
      this.firBlock(l1, j, z1, off, B);
      if (!legacy) {
        const g = l1.gain[j];
        for (let i = 0; i < B; i++) z1[off + i] = Math.tanh(z1[off + i] * g) * outputGain1;
      }
    }

    // --- tension routing: routed = modDepth * tensionRouter @ z1 -----------
    // z1 is the actual audio-rate oscillator output from layer 1, so this
    // genuinely has to run on every sample; done here as one matrix product
    // over the block, skipping zero router entries.
    const routed = this.routed;
    routed.fill(0);
    const tr = this.tensionRouter;
    for (let k = 0; k < n2; k++) {
      const rb = k * B;
      for (let j = 0; j < n1; j++) {
        const t = tr[k * n1 + j] * modDepth;
        if (t === 0) continue;
        const zb = j * B;
        for (let i = 0; i < B; i++) routed[rb + i] += t * z1[zb + i];
      }
    }

    // --- layer 2, node by node, summed into the mix ----------------------
    const mix = this.mix;
    mix.fill(0);
    const buf = this.buf;
    for (let k = 0; k < n2; k++) {
      const m = l2.mass[k];
      const fs = forceScale * l2.excitationGain[k];
      const kicked = this.fillDrive(
        l2, k, mode2, (fs * driveMul) / m, legacy ? fs * PULSE_ENERGY_SCALE : fs / m, noiseScale, bowScale, B);
      // FM from routed row k, routed[k * B + i]
      if (resonator) this.resonatorBlock(l2, k, routed, k * B, buf, 0, B, dt, maxOmega);
      else this.envelopeBlock(l2, k, kicked, routed, k * B, buf, 0, B, dt, maxOmega);
      // per-node FIR filter + dry/filtered blend, applied before the
      // nonlinearity (mirrors filters -> filters_mix -> tanh(gain) in
      // execute_parallel_layer).  Only layer 2 is ever mixed into the
      // audible output -- layer 1 exists purely to drive tension routing.
      this.firBlock(l2, k, buf, 0, B);
      const g = l2.gain[k];
      for (let i = 0; i < B; i++) mix[i] += Math.tanh(buf[i] * g);
    }

  }

  process(inputs, outputs, parameters) {
    const output = outputs[0];
    const channel = output && output[0];
    if (!channel) return true;
    const total = channel.length;

    const masterGain = parameters.masterGain[0];
    const modDepth = parameters.modDepth[0];
    const inputGain = parameters.inputGain[0];
    this.inputGain = inputGain;
    const dt = 1 / sampleRate;
    const eng = this.engine;
    const legacy = eng.type === 'legacy';
    const resonator = eng.type === 'resonator';
    const n2 = this.n2;

    const nyquist = legacy ? 0.5 / dt : Math.min(0.5 / dt, 0.5 * eng.trainSampleRate);
    const maxOmega = TWO_PI * MAX_OMEGA_FRACTION * nyquist;

    // --- per-block drive settings ---------------------------------------
    // forceScale: routed control weight -> force (before excitationGain);
    // driveMul: force -> the oscillator's drive term (before / mass).
    let forceScale;
    let driveMul = 1;
    let noiseScale = 0;
    let bowScale = 0;
    let mode1;
    let mode2;
    if (legacy) {
      forceScale = inputGain;
      mode1 = driveModeFor(this.excitationMode);
      // legacy layer 2 is always continuously driven, whatever the mode
      mode2 = DRIVE_SUSTAINED;
    } else {
      forceScale = inputGain * eng.forceScale;
      if (resonator) {
        mode1 = mode2 = DRIVE_RESONATOR;
        // parallel.py scales noise and bow so one control frame of either
        // carries a strike's energy (1 / sqrt(control_rate), plus sqrt(3) to
        // make each unit variance).  Running faster than the training rate, a
        // resonator's per-sample decay is proportionally smaller, so it
        // accumulates more of a sustained drive: noise power by rateScale^-1,
        // a periodic (bow) drive's amplitude by rateScale^-1.  Undo both.
        const rateScale = eng.trainSampleRate / sampleRate;
        const sustainScale = 1 / Math.sqrt(eng.controlRate);
        noiseScale = Math.sqrt(3) * sustainScale * Math.sqrt(rateScale) * eng.excitationMix[1];
        bowScale = Math.sqrt(3) * sustainScale * rateScale * eng.excitationMix[2];
      } else {
        mode1 = mode2 = driveModeFor(this.excitationMode);
        // the envelope engine's continuous force: parallel.py adds force / mass
        // to the envelope once per control frame, i.e. trainSampleRate /
        // controlRate times a second (see envelopeBlock's units)
        driveMul = eng.trainSampleRate / eng.controlRate;
      }
    }

    const pulse = !resonator && this.excitationMode === 'pulse';
    // the bow's rate, capped as sample_rate_dho.sawtooth_excitation does
    // (to [1e-5, 0.5] cycles per *training* sample)
    const bowHz = Math.min(Math.max(eng.bowHz, 1e-5 * eng.trainSampleRate), 0.5 * eng.trainSampleRate);
    const bowInc = Math.min(bowHz * dt, 0.5);
    const k = {
      dt, maxOmega, modDepth, forceScale, driveMul, noiseScale, bowScale, legacy, resonator, mode1, mode2,
    };
    if (this.wasm) this.writeBlockDesc(k);

    for (let start = 0; start < total; start += BMAX) {
      const B = Math.min(BMAX, total - start);
      // --- instrument-wide per-sample streams -------------------------------
      // 'pulse' mode ticks on its own clock, independent of any incoming
      // messages -- each tick is a periodic energy bump rather than a
      // continuous force, amplitude-scaled by whichever nodes are currently
      // held.
      if (pulse) {
        const ticks = this.ticks;
        for (let i = 0; i < B; i++) {
          this.pulsePhase += this.pulseRate * dt;
          if (this.pulsePhase >= 1) {
            this.pulsePhase -= 1;
            ticks[i] = 1;
          } else {
            ticks[i] = 0;
          }
        }
      }
      if (resonator && bowScale !== 0) {
        const saw = this.saw;
        for (let i = 0; i < B; i++) {
          this.bowPhase += bowInc;
          this.bowPhase -= Math.floor(this.bowPhase);
          saw[i] = 2 * this.bowPhase - 1 - polyBlep(this.bowPhase, bowInc);
        }
      }

      // --- the kernel: layer 1, tension routing, layer 2 into this.mix ----
      if (this.wasm) {
        this.blockU32[22] = B;
        this.wasm.process(this.blockF64.byteOffset);
      } else {
        this.renderJs(B, k);
      }

      // --- output ------------------------------------------------------------
      const mix = this.mix;
      if (legacy) {
        // average rather than sum so overall loudness doesn't scale with node
        // count, then a final soft clip as a safety margin (not a modeled
        // nonlinearity -- the per-node tanh above is the faithful one).
        const scale = n2 > 0 ? masterGain / Math.sqrt(n2) : 0;
        for (let i = 0; i < B; i++) channel[start + i] = Math.tanh(mix[i] * scale);
      } else {
        const scale = eng.outputGain2 * masterGain;
        const stages = this.outputFilter;
        for (let i = 0; i < B; i++) {
          let x = mix[i] * scale;
          if (stages) {
            for (let s = 0; s < stages.length; s++) {
              const st = stages[s];
              // transposed direct form II
              const y = st.b0 * x + st.s1;
              st.s1 = st.b1 * x - st.a1 * y + st.s2;
              st.s2 = st.b2 * x - st.a2 * y;
              x = y;
            }
          }
          channel[start + i] = softLimit(x);
        }
      }
    }

    // mirror to any additional output channels (e.g. stereo)
    for (let c = 1; c < output.length; c++) {
      output[c].set(channel);
    }
    return true;
  }
}

registerProcessor('dho-processor', DHOProcessor);
