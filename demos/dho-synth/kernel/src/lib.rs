//! WebAssembly DSP kernel for dho-processor.js: one call to `process` renders
//! one block (at most BMAX samples) of the two-layer DHO instrument.  It is a
//! port of the JS kernel in dho-processor.js (fillDrive, envelopeBlock,
//! resonatorBlock, firBlock and the layer loops in process()) -- see there
//! for what each stage models.  The two must be kept in step.
//!
//! The JS side owns the memory layout: every per-node array lives in this
//! module's linear memory (dho-processor.js's Arena), and JS describes where
//! with a `LayerDesc` per layer and a `BlockDesc` per block -- plain structs
//! of byte offsets and scalars, written through typed-array views.  This
//! module allocates nothing.
//!
//! Precision: oscillator state and coefficients are f64 (a slow decay's
//! per-sample factor, e.g. 1 - 6e-6, isn't representable in f32).  The FIR
//! filters and the tension routing -- the multiply-accumulate bulk -- run in
//! f32 with 128-bit SIMD (4 lanes), as the JS kernel's f32 buffers do.

use core::arch::wasm32::*;
use core::sync::atomic::{AtomicU64, Ordering};
use std::f64::consts::{LN_10, PI};

/// Largest block `process` handles (the Web Audio render quantum).
pub const BMAX: usize = 128;

const TWO_PI: f64 = 2.0 * PI;
const DAMP_MOD_MAX: f64 = 100.0;
const TENSION_MOD_MAX: f64 = 0.2;
const SETTLE_EPS: f64 = 1e-6;
const MIN_OMEGA: f64 = TWO_PI * 20.0;
const MIN_COS_PHI: f64 = 1e-3;
const MIN_COS_PHI_R2: f64 = 1.0 / (MIN_COS_PHI * MIN_COS_PHI) - 1.0;

const DRIVE_SUSTAINED: u32 = 1;
const DRIVE_NOISE: u32 = 2;
const DRIVE_PULSE: u32 = 3;
const DRIVE_RESONATOR: u32 = 4;

/// One layer's arrays, as byte offsets into linear memory.  Field order must
/// match LAYER_DESC_FIELDS in dho-processor.js.
#[repr(C)]
pub struct LayerDesc {
    n: u32,
    /// current FIR kernel width (history length), <= the taps row stride
    m: u32,
    /// per-node history stride (f32 elements): m history samples + a block
    hs: u32,
    /// per-node taps stride (f32 elements)
    ts: u32,
    mass: u32,
    tension_exp: u32,
    tension_mod: u32,
    damp_lambda: u32,
    damp_mod: u32,
    excitation_gain: u32,
    gain: u32,
    energy: u32,
    phase: u32,
    zr: u32,
    zi: u32,
    pending: u32,
    rf_target: u32,
    rf: u32,
    damp_target: u32,
    damp: u32,
    tension_target: u32,
    tension: u32,
    taps: u32,
    hist: u32,
    fir_len: u32,
}

/// Per-block settings.  Layout must match writeBlockDesc in dho-processor.js
/// (f64 fields first, then u32 fields starting at byte 88).
#[repr(C)]
pub struct BlockDesc {
    dt: f64,
    max_omega: f64,
    mod_depth: f64,
    force_scale: f64,
    drive_mul: f64,
    noise_scale: f64,
    bow_scale: f64,
    time_scale: f64,
    output_gain1: f64,
    weight_smoothing: f64,
    pulse_energy_scale: f64,
    b: u32,
    legacy: u32,
    resonator: u32,
    mode1: u32,
    mode2: u32,
    layer1: u32,
    layer2: u32,
    tension_router: u32,
    z1: u32,
    routed: u32,
    mix: u32,
    ticks: u32,
    saw: u32,
}

#[inline(always)]
unsafe fn get(p: u32, j: usize) -> f64 {
    *(p as usize as *const f64).add(j)
}
#[inline(always)]
unsafe fn set(p: u32, j: usize, v: f64) {
    *(p as usize as *mut f64).add(j) = v;
}
#[inline(always)]
unsafe fn f32s<'a>(p: u32, len: usize) -> &'a mut [f32] {
    core::slice::from_raw_parts_mut(p as usize as *mut f32, len)
}
#[inline(always)]
unsafe fn f64s<'a>(p: u32, len: usize) -> &'a mut [f64] {
    core::slice::from_raw_parts_mut(p as usize as *mut f64, len)
}

// --- noise --------------------------------------------------------------
// xorshift64*: the JS kernel's Math.random() stand-in (same distribution,
// uniform in [-1, 1), not the same sequence).
static RNG: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

#[no_mangle]
pub extern "C" fn seed(s: u32) {
    RNG.store(0x9E37_79B9_7F4A_7C15 ^ ((s as u64) << 17 | 1), Ordering::Relaxed);
}

/// Test builds only (`--features const-noise`): constant "noise", to match
/// a JS kernel run with Math.random pinned to 0.8.
#[cfg(feature = "const-noise")]
#[inline(always)]
fn rand_sym(_state: &mut u64) -> f64 {
    0.8 * 2.0 - 1.0
}

#[cfg(not(feature = "const-noise"))]
#[inline(always)]
fn rand_sym(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
    (r as f64) * (2.0 / 9_007_199_254_740_992.0) - 1.0
}

// --- shared math -------------------------------------------------------
#[inline(always)]
fn node_omega(tension_exp: f64, sa2: f64, max_omega: f64) -> f64 {
    let w = ((LN_10 * tension_exp).exp() - sa2).abs().sqrt();
    if w < MIN_OMEGA {
        MIN_OMEGA
    } else if w > max_omega {
        max_omega
    } else {
        w
    }
}

#[inline(always)]
fn phi_clamp_scale(r: f64) -> f64 {
    let r2 = r * r;
    if r2 > MIN_COS_PHI_R2 {
        1.0 / (MIN_COS_PHI * (1.0 + r2).sqrt())
    } else {
        1.0
    }
}

struct Scratch {
    drive: [f64; BMAX],
    kick: [f64; BMAX],
}

/// fillDrive in dho-processor.js
#[allow(clippy::too_many_arguments)]
unsafe fn fill_drive(
    l: &LayerDesc, j: usize, mode: u32, drive_scale: f64, kick_scale: f64,
    d: &BlockDesc, ticks: &[u8], saw: &[f64], s: &mut Scratch, rng: &mut u64,
) -> bool {
    let b = d.b as usize;
    let ws = d.weight_smoothing;
    let target = get(l.rf_target, j);
    let mut rf = get(l.rf, j);
    let mut kicked = false;
    match mode {
        DRIVE_SUSTAINED => {
            for i in 0..b {
                rf += (target - rf) * ws;
                s.drive[i] = rf * drive_scale;
            }
        }
        DRIVE_NOISE => {
            for i in 0..b {
                rf += (target - rf) * ws;
                s.drive[i] = rf * drive_scale * rand_sym(rng);
            }
        }
        DRIVE_RESONATOR => {
            for i in 0..b {
                rf += (target - rf) * ws;
                let f = rf * drive_scale;
                s.drive[i] = if f != 0.0 {
                    f * (d.noise_scale * rand_sym(rng) + d.bow_scale * saw[i])
                } else {
                    0.0
                };
            }
        }
        _ => {
            s.drive[..b].fill(0.0);
            if mode == DRIVE_PULSE {
                for i in 0..b {
                    rf += (target - rf) * ws;
                    s.kick[i] = if ticks[i] != 0 { rf * kick_scale } else { 0.0 };
                }
                kicked = true;
            } else {
                for _ in 0..b {
                    rf += (target - rf) * ws;
                }
            }
        }
    }
    set(l.rf, j, rf);
    kicked
}

/// Gesture-strip smoothing state for one node over a block: snapped to its
/// target once settled (then constant over the block).
struct Gesture {
    target: f64,
    value: f64,
    settled: bool,
}

#[inline(always)]
unsafe fn gesture(target_p: u32, value_p: u32, j: usize) -> Gesture {
    let target = get(target_p, j);
    let mut value = get(value_p, j);
    let settled = (target - value).abs() < SETTLE_EPS;
    if settled {
        value = target;
    }
    Gesture { target, value, settled }
}

/// envelopeBlock in dho-processor.js
unsafe fn envelope_block(
    l: &LayerDesc, j: usize, kicked: bool, fm: Option<&[f32]>, out: &mut [f32],
    d: &BlockDesc, s: &Scratch,
) {
    let b = d.b as usize;
    let dt = d.dt;
    let ws = d.weight_smoothing;
    let sa = d.time_scale / (2.0 * get(l.mass, j));
    let sa2 = sa * sa;
    let base_lambda = get(l.damp_lambda, j) + get(l.damp_mod, j);
    let base_tension = get(l.tension_exp, j) + get(l.tension_mod, j);
    let mut dw = gesture(l.damp_target, l.damp, j);
    let mut tw = gesture(l.tension_target, l.tension, j);

    let coefs = |dw: f64| {
        let lambda = (base_lambda + dw * DAMP_MOD_MAX).abs();
        let a = (-lambda * dt).exp();
        let bb = if lambda > 1e-8 { (1.0 - a) / lambda } else { dt };
        (a, bb)
    };
    let (mut a, mut bc) = if dw.settled { coefs(dw.value) } else { (0.0, 0.0) };

    let mut e = get(l.energy, j);
    let mut ph = get(l.phase, j);
    if fm.is_none() && dw.settled && tw.settled {
        let omega = node_omega(base_tension + tw.value * TENSION_MOD_MAX, sa2, d.max_omega);
        let r = sa / omega;
        let g = phi_clamp_scale(r);
        let gr = g * r;
        let (sn, cs) = (omega * dt).sin_cos();
        let (mut pi, mut pr) = ph.sin_cos();
        for i in 0..b {
            if kicked {
                e += s.kick[i];
            }
            e = a * e + bc * s.drive[i];
            let t = cs * pr - sn * pi;
            pi = sn * pr + cs * pi;
            pr = t;
            out[i] = (e * (g * pr + gr * pi)) as f32;
        }
        ph = pi.atan2(pr);
    } else {
        for i in 0..b {
            if !dw.settled {
                dw.value += (dw.target - dw.value) * ws;
                (a, bc) = coefs(dw.value);
            }
            if !tw.settled {
                tw.value += (tw.target - tw.value) * ws;
            }
            if kicked {
                e += s.kick[i];
            }
            e = a * e + bc * s.drive[i];
            let mut x = base_tension + tw.value * TENSION_MOD_MAX;
            if let Some(fm) = fm {
                x += fm[i] as f64;
            }
            let omega = node_omega(x, sa2, d.max_omega);
            ph += omega * dt;
            if ph > PI {
                ph -= TWO_PI;
            }
            let r = sa / omega;
            let (sn, cs) = ph.sin_cos();
            out[i] = (e * phi_clamp_scale(r) * (cs + r * sn)) as f32;
        }
    }
    set(l.energy, j, e);
    set(l.phase, j, ph);
    set(l.damp, j, dw.value);
    set(l.tension, j, tw.value);
}

/// resonatorBlock in dho-processor.js
unsafe fn resonator_block(
    l: &LayerDesc, j: usize, fm: Option<&[f32]>, out: &mut [f32], d: &BlockDesc, s: &mut Scratch,
) {
    let b = d.b as usize;
    let dt = d.dt;
    let ws = d.weight_smoothing;
    let m = get(l.mass, j);
    let sa = d.time_scale / (2.0 * m);
    let sa2 = sa * sa;
    let base_lambda = get(l.damp_lambda, j) + get(l.damp_mod, j);
    let base_tension = get(l.tension_exp, j) + get(l.tension_mod, j);
    let mut dw = gesture(l.damp_target, l.damp, j);
    let mut tw = gesture(l.tension_target, l.tension, j);
    let decay_of = |dw: f64| (-(base_lambda + dw * DAMP_MOD_MAX).abs() * dt).exp();
    let mut decay = if dw.settled { decay_of(dw.value) } else { 0.0 };

    s.drive[0] += get(l.pending, j) / m;
    set(l.pending, j, 0.0);

    let mut zr = get(l.zr, j);
    let mut zi = get(l.zi, j);
    if fm.is_none() && dw.settled && tw.settled {
        let omega = node_omega(base_tension + tw.value * TENSION_MOD_MAX, sa2, d.max_omega);
        let r = sa / omega;
        let (sn, cs) = (omega * dt).sin_cos();
        let (c, sn) = (cs * decay, sn * decay);
        for i in 0..b {
            let nzr = c * zr - sn * zi + s.drive[i];
            zi = sn * zr + c * zi;
            zr = nzr;
            out[i] = (zr + r * zi) as f32;
        }
    } else {
        for i in 0..b {
            if !dw.settled {
                dw.value += (dw.target - dw.value) * ws;
                decay = decay_of(dw.value);
            }
            if !tw.settled {
                tw.value += (tw.target - tw.value) * ws;
            }
            let mut x = base_tension + tw.value * TENSION_MOD_MAX;
            if let Some(fm) = fm {
                x += fm[i] as f64;
            }
            let omega = node_omega(x, sa2, d.max_omega);
            let (sn, cs) = (omega * dt).sin_cos();
            let (c, sn) = (cs * decay, sn * decay);
            let nzr = c * zr - sn * zi + s.drive[i];
            zi = sn * zr + c * zi;
            zr = nzr;
            out[i] = (zr + (sa / omega) * zi) as f32;
        }
    }
    set(l.zr, j, zr);
    set(l.zi, j, zi);
    set(l.damp, j, dw.value);
    set(l.tension, j, tw.value);
}

/// firBlock in dho-processor.js: in-place FIR of x through node j's folded
/// kernel.  The node's history row holds its last m inputs followed by room
/// for a block, so y[i] = sum_t taps[t] * row[m + i - t] reads contiguous
/// memory; four outputs are computed per SIMD lane group.
unsafe fn fir_block(l: &LayerDesc, j: usize, x: &mut [f32], b: usize) {
    let len = *(l.fir_len as usize as *const i32).add(j) as usize;
    let taps = f32s(l.taps + (j * l.ts as usize * 4) as u32, l.ts as usize);
    if len <= 1 {
        let t0 = if len == 1 { taps[0] } else { 0.0 };
        for v in x[..b].iter_mut() {
            *v *= t0;
        }
        return;
    }
    let m = l.m as usize;
    let row = f32s(l.hist + (j * l.hs as usize * 4) as u32, m + b);
    row[m..m + b].copy_from_slice(&x[..b]);
    let base = row.as_ptr().add(m);
    let mut i = 0;
    // 16 outputs at a time: 4 accumulators share each tap's splat
    while i + 16 <= b {
        let (mut a0, mut a1, mut a2, mut a3) = (f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0));
        for (t, &tap) in taps[..len].iter().enumerate() {
            let tv = f32x4_splat(tap);
            let p = base.add(i).sub(t);
            a0 = f32x4_add(a0, f32x4_mul(tv, v128_load(p as *const v128)));
            a1 = f32x4_add(a1, f32x4_mul(tv, v128_load(p.add(4) as *const v128)));
            a2 = f32x4_add(a2, f32x4_mul(tv, v128_load(p.add(8) as *const v128)));
            a3 = f32x4_add(a3, f32x4_mul(tv, v128_load(p.add(12) as *const v128)));
        }
        let o = x.as_mut_ptr().add(i);
        v128_store(o as *mut v128, a0);
        v128_store(o.add(4) as *mut v128, a1);
        v128_store(o.add(8) as *mut v128, a2);
        v128_store(o.add(12) as *mut v128, a3);
        i += 16;
    }
    while i < b {
        let mut s = 0.0f32;
        for (t, &tap) in taps[..len].iter().enumerate() {
            s += tap * *base.add(i).sub(t);
        }
        x[i] = s;
        i += 1;
    }
    // keep the last m inputs as the next block's history
    row.copy_within(b..b + m, 0);
}

#[inline(always)]
fn drive_scales(legacy: bool, fs: f64, drive_mul: f64, m: f64, pulse_energy_scale: f64) -> (f64, f64) {
    ((fs * drive_mul) / m, if legacy { fs * pulse_energy_scale } else { fs / m })
}

/// Renders one block: layer 1 into z1, the tension routing into `routed`,
/// and layer 2's per-node tanh outputs summed into `mix` (f64).  The output
/// stage (master gain, limiter, output filter) stays in JS.
///
/// # Safety
/// `desc` must point at a valid BlockDesc whose offsets describe arrays of
/// the sizes dho-processor.js allocates.
#[no_mangle]
pub unsafe extern "C" fn process(desc: u32) {
    let d = &*(desc as usize as *const BlockDesc);
    let l1 = &*(d.layer1 as usize as *const LayerDesc);
    let l2 = &*(d.layer2 as usize as *const LayerDesc);
    let b = (d.b as usize).min(BMAX);
    let (n1, n2) = (l1.n as usize, l2.n as usize);
    let legacy = d.legacy != 0;
    let resonator = d.resonator != 0;
    let ticks = core::slice::from_raw_parts(d.ticks as usize as *const u8, b);
    let saw = f64s(d.saw, b);
    let z1 = f32s(d.z1, n1 * b);
    let routed = f32s(d.routed, n2 * b);
    let mix = f64s(d.mix, b);
    let mut s = Scratch { drive: [0.0; BMAX], kick: [0.0; BMAX] };
    let mut rng = RNG.load(Ordering::Relaxed);

    // layer 1
    for j in 0..n1 {
        let m = get(l1.mass, j);
        let fs = d.force_scale * get(l1.excitation_gain, j);
        let (ds, ks) = drive_scales(legacy, fs, d.drive_mul, m, d.pulse_energy_scale);
        let kicked = fill_drive(l1, j, d.mode1, ds, ks, d, ticks, saw, &mut s, &mut rng);
        let row = &mut z1[j * b..(j + 1) * b];
        if resonator {
            resonator_block(l1, j, None, row, d, &mut s);
        } else {
            envelope_block(l1, j, kicked, None, row, d, &s);
        }
        fir_block(l1, j, row, b);
        if !legacy {
            let g = get(l1.gain, j);
            for v in row.iter_mut() {
                *v = ((*v as f64 * g).tanh() * d.output_gain1) as f32;
            }
        }
    }

    // tension routing: routed = mod_depth * tension_router @ z1
    let tr = core::slice::from_raw_parts(d.tension_router as usize as *const f32, n2 * n1);
    routed.fill(0.0);
    let md = d.mod_depth as f32;
    for k in 0..n2 {
        let out = routed.as_mut_ptr().add(k * b);
        for j in 0..n1 {
            let t = tr[k * n1 + j] * md;
            if t == 0.0 {
                continue;
            }
            let tv = f32x4_splat(t);
            let src = z1.as_ptr().add(j * b);
            let mut i = 0;
            while i + 4 <= b {
                let o = out.add(i) as *mut v128;
                v128_store(o, f32x4_add(v128_load(o), f32x4_mul(tv, v128_load(src.add(i) as *const v128))));
                i += 4;
            }
            while i < b {
                *out.add(i) += t * *src.add(i);
                i += 1;
            }
        }
    }

    // layer 2, summed into mix
    mix.fill(0.0);
    let mut buf = [0.0f32; BMAX];
    for k in 0..n2 {
        let m = get(l2.mass, k);
        let fs = d.force_scale * get(l2.excitation_gain, k);
        let (ds, ks) = drive_scales(legacy, fs, d.drive_mul, m, d.pulse_energy_scale);
        let kicked = fill_drive(l2, k, d.mode2, ds, ks, d, ticks, saw, &mut s, &mut rng);
        let fm = &routed[k * b..(k + 1) * b];
        if resonator {
            resonator_block(l2, k, Some(fm), &mut buf[..b], d, &mut s);
        } else {
            envelope_block(l2, k, kicked, Some(fm), &mut buf[..b], d, &s);
        }
        fir_block(l2, k, &mut buf[..b], b);
        let g = get(l2.gain, k);
        for i in 0..b {
            mix[i] += (buf[i] as f64 * g).tanh();
        }
    }
    RNG.store(rng, Ordering::Relaxed);
}
