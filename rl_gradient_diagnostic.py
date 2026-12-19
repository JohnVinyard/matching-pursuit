"""
Would a sampled (REINFORCE / evolution-strategies style) gradient help
parallel.py anywhere exact backprop doesn't?

No RL here, only a test of the premise.  For each trial a random known
instrument is synthesized with parallel.py's own code (the same fixed
SYNTHETIC_*_RANGEs the self-supervised modes use).  Then one group of its
parameters (a "probe") is perturbed away from the truth, and two gradient
estimates are taken at the perturbed point:

  backprop  -- the exact gradient of the reconstruction loss
  smoothed  -- the antithetic Gaussian-smoothing estimate a policy-gradient
               method with a Gaussian policy (std sigma) would follow:
                 g = sum_i (L(theta + sigma e_i) - L(theta - sigma e_i)) e_i
                     / (2 sigma N),   e_i ~ N(0, I)
               i.e. the gradient of the loss blurred by a Gaussian of width
               sigma.  It uses only loss *values*, never derivatives.

Each is scored by whether it points back towards the truth:
cos(-g, theta_true - theta) > 0.  This is done at several perturbation
sizes, for each --loss.

Probes (units in brackets; --deltas-* set the perturbation sizes):
  pitch    every node's tension in every layer, shifted together (1 dim)
           [semitones]
  tension  each node's tension independently (n_layers * n_nodes dims)
           [semitones]
  timing   each event's onset time (--n-events dims) [ms].  Events are
           struck at audio rate at their exact fractional sample position
           (parallel_cont.py's band-limited impulses), so time is
           differentiable at all
  bow      the bow frequency, with the excitation pinned to pure bow for
           this probe (1 dim) [semitones]
  fm       log10 of layer 0's output gain, which is the depth of the FM it
           applies to layer 1 (1 dim) [decades]
  damping  each node's raw damping, compute_damping's input
           (n_layers * n_nodes dims) [raw units].  This is the control:
           backprop should do fine here

Everything else is held at the truth.  The forces are fixed events (a
`timing` probe aside), and the noise excitation uses common random numbers:
the same noise for the target and for every perturbed copy, so loss
differences come only from the probed parameters.

Outputs, in --out:
  summary.csv  one row per (probe, loss, delta, estimator), see `evaluate`
  slices_<probe>.png  the loss along one random direction through the
                      truth, for each loss.  Bumps and plateaus show up
                      directly here.
"""

import csv
import dataclasses
import math
import os
import time
from argparse import ArgumentParser
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

import numpy as np
import torch

import parallel as P
from modules.reverb import NeuralReverb
from config.dotenv import Config
from util import device
from sample_rate_dho import _upsample


SEMITONE_DECADES_OF_TENSION = 2 * math.log10(2) / 12   # frequency ~ sqrt(tension)
CONTROL_RATE = 512                                     # as make_model_kwargs


# ---------------------------------------------------------------- noise (CRN)

_NOISE_SEED = [0]


def crn_noise_excitation(envelope: torch.Tensor, n: int, generator=None) -> torch.Tensor:
    """
    parallel.noise_excitation, but with the same noise for every batch item
    and every call with the same _NOISE_SEED: the target and each perturbed
    copy hear identical noise
    """
    g = torch.Generator(device=envelope.device)
    g.manual_seed(_NOISE_SEED[0])
    shape = (1, *envelope.shape[1:-1], n)
    noise = (torch.rand(shape, generator=g, device=envelope.device, dtype=envelope.dtype) * 2 - 1) * math.sqrt(3)
    return _upsample(envelope, n) * noise


P.noise_excitation = crn_noise_excitation


# ---------------------------------------------------------------- events

def render_events(times: torch.Tensor, nodes: torch.Tensor, amps: torch.Tensor,
                  n_nodes: int, n: int) -> torch.Tensor:
    """
    times: (batch, k) onsets in samples (fractional), nodes: (k,) long,
    amps: (k,) -> (batch, n_nodes, n) audio-rate forces, each event a
    band-limited impulse at its exact position (as parallel_cont.render)
    """
    length = 2 * n
    k = torch.arange(n + 1, device=times.device, dtype=torch.float64)
    cycles = torch.remainder(k * times.double()[..., None] / length, 1.).to(times.dtype)
    ramps = torch.polar(torch.ones_like(cycles), -2 * math.pi * cycles)     # (b, k, bins)
    weights = torch.zeros(len(nodes), n_nodes, device=times.device)
    weights[torch.arange(len(nodes)), nodes] = amps
    spec = torch.einsum('kc,bkf->bcf', weights.to(ramps.dtype), ramps)
    return torch.fft.irfft(spec, n=length, dim=-1)[..., :n]


# ---------------------------------------------------------------- the setup

@dataclasses.dataclass
class Setup:
    hyper: P.HyperParameters
    static: P.StaticTensors
    params: List[P.InstrumentDefinitionTensors]
    event_times: torch.Tensor   # (1, k) samples
    event_nodes: torch.Tensor
    event_amps: torch.Tensor
    tension_mod: torch.Tensor
    damp_mod: torch.Tensor
    rooms: torch.Tensor
    wet_dry: torch.Tensor       # already includes the target's 1 / peak


def random_setup(n_samples: int, n_nodes: int, n_layers: int, n_events: int, verb: NeuralReverb) -> Setup:
    n_frames = n_samples // CONTROL_RATE
    hyper = P.HyperParameters(
        n_samples=n_samples, n_frames=n_frames, base_resonance=P.BASE_RESONANCE, mass_coeff=P.MASS_COEFF)
    static = P.StaticTensors(
        time=torch.linspace(0, 10, n_samples, device=device),
        damping=torch.ones(1, n_nodes, 1, device=device),
        initial_displacement=torch.ones(1, n_nodes, 1, device=device))
    excitation = P.random_synthetic_excitation(1, device)
    params = [
        P.random_synthetic_instrument(
            batch_size=1, n_nodes=n_nodes, filter_size=P.FILTER_SIZE,
            base_resonance=P.BASE_RESONANCE, device=device, excitation=excitation)
        for _ in range(n_layers)]
    _, tension_mod, damp_mod = P.random_synthetic_control_signals(1, n_nodes, n_frames, device)
    # onsets in the first 3/4 of the clip, so the tails are heard too
    event_times = torch.rand(1, n_events, device=device) * 0.75 * n_samples
    event_nodes = torch.randint(0, n_nodes, (n_events,), device=device)
    event_amps = torch.empty(n_events, device=device).uniform_(0.5, 1.)
    rooms = torch.rand(1, verb.n_rooms, device=device) ** P.SYNTHETIC_ROOM_EXPONENT
    wet_dry = torch.empty(1, 2, device=device).uniform_(*P.SYNTHETIC_WET_DRY_RANGE)
    return Setup(hyper, static, params, event_times, event_nodes, event_amps,
                 tension_mod, damp_mod, rooms, wet_dry)


def expand(x: torch.Tensor, b: int) -> torch.Tensor:
    return x.expand(b, *x.shape[1:]) if x is not None and x.shape[0] == 1 else x


def synthesize(setup: Setup, verb: NeuralReverb, b: int,
               params: List[P.InstrumentDefinitionTensors] = None,
               event_times: torch.Tensor = None) -> torch.Tensor:
    """(b, 1, n_samples), the overrides (already batch b) replacing the setup's own"""
    params = params or setup.params
    params = [P.InstrumentDefinitionTensors(**{
        f.name: expand(getattr(p, f.name), b) for f in dataclasses.fields(p)}) for p in params]
    event_times = setup.event_times if event_times is None else event_times
    forces = render_events(
        expand(event_times, b), setup.event_nodes, setup.event_amps,
        setup.static.damping.shape[1], setup.hyper.n_samples)
    return P.synthesize_known_signal(
        hyper=setup.hyper, cs=forces,
        tension_mod=expand(setup.tension_mod, b), damp_mod=expand(setup.damp_mod, b),
        params_list=params, rooms=expand(setup.rooms, b), wet_dry_mix=expand(setup.wet_dry, b),
        verb=verb, device=device)


# ---------------------------------------------------------------- probes

def inverse_damping(d: torch.Tensor, base_resonance: float) -> torch.Tensor:
    """compute_damping's input, from its output (LOG_SPACE_DAMPING only)"""
    assert P.LOG_SPACE_DAMPING
    diff = 1 - base_resonance
    u = torch.log((1 - d) / diff) / math.log(P.MIN_DAMPING_LOSS)
    u = torch.clamp(u, 1e-6, 1 - 1e-6)
    return torch.log(u) - torch.log1p(-u)


@dataclasses.dataclass
class Probe:
    name: str
    unit: str
    deltas: List[float]
    # setup -> setup (e.g. pin the excitation), applied before the target
    prepare: Callable[[Setup], Setup]
    # setup -> theta_true, (dim,), in probe units
    truth: Callable[[Setup], torch.Tensor]
    # (setup, theta (b, dim)) -> audio (b, 1, n)
    render: Callable[[Setup, torch.Tensor], torch.Tensor]


def make_probes(args, verb: NeuralReverb) -> Dict[str, Probe]:
    def same(s): return s

    def log10_tensions(s: Setup) -> torch.Tensor:
        return torch.cat([torch.log10(p.tension[0, :, 0]) for p in s.params])

    def with_tensions(s: Setup, log10_t: torch.Tensor) -> List[P.InstrumentDefinitionTensors]:
        b, n_nodes = log10_t.shape[0], s.params[0].tension.shape[1]
        out = []
        for i, p in enumerate(s.params):
            t = 10 ** log10_t[:, i * n_nodes:(i + 1) * n_nodes, None]
            out.append(dataclasses.replace(p, tension=t))
        return out

    # pitch: theta is a single shift in semitones
    def pitch_truth(s): return torch.zeros(1, device=device)

    def pitch_render(s, theta):
        base = log10_tensions(s)[None]
        return synthesize(s, verb, theta.shape[0],
                          params=with_tensions(s, base + theta * SEMITONE_DECADES_OF_TENSION))

    # tension: theta is each node's log10 tension, in semitones
    def tension_truth(s): return log10_tensions(s) / SEMITONE_DECADES_OF_TENSION

    def tension_render(s, theta):
        return synthesize(s, verb, theta.shape[0],
                          params=with_tensions(s, theta * SEMITONE_DECADES_OF_TENSION))

    # timing: event onsets in ms
    sr = 22050

    def timing_truth(s): return s.event_times[0] / sr * 1000

    def timing_render(s, theta):
        return synthesize(s, verb, theta.shape[0], event_times=theta * sr / 1000)

    # bow: pure bow excitation, bow frequency in semitones of log10 tension
    def bow_prepare(s: Setup) -> Setup:
        mix = torch.zeros_like(s.params[0].excitation_mix)
        mix[..., P.EXCITATIONS.index('bow')] = 1
        params = [dataclasses.replace(p, excitation_mix=mix) for p in s.params]
        return dataclasses.replace(s, params=params)

    def bow_truth(s): return torch.log10(s.params[0].bow_tension[0, 0]) / SEMITONE_DECADES_OF_TENSION

    def bow_render(s, theta):
        bt = (10 ** (theta * SEMITONE_DECADES_OF_TENSION))[:, :, None]   # (b, 1, 1)
        params = [dataclasses.replace(p, bow_tension=bt) for p in s.params]
        return synthesize(s, verb, theta.shape[0], params=params)

    # fm: log10 of layer 0's output gain
    def fm_truth(s): return torch.log10(s.params[0].output_gain[0])

    def fm_render(s, theta):
        params = list(s.params)
        params[0] = dataclasses.replace(params[0], output_gain=10 ** theta)
        return synthesize(s, verb, theta.shape[0], params=params)

    # damping: compute_damping's raw input, every node of every layer
    def damping_truth(s):
        return torch.cat([inverse_damping(p.damping[0, :, 0], P.BASE_RESONANCE) for p in s.params])

    def damping_render(s, theta):
        b, n_nodes = theta.shape[0], s.params[0].damping.shape[1]
        params = [dataclasses.replace(
            p, damping=P.compute_damping(theta[:, i * n_nodes:(i + 1) * n_nodes, None], P.BASE_RESONANCE))
            for i, p in enumerate(s.params)]
        return synthesize(s, verb, b, params=params)

    return {
        'pitch': Probe('pitch', 'semitones', args.deltas_pitch, same, pitch_truth, pitch_render),
        'tension': Probe('tension', 'semitones', args.deltas_pitch, same, tension_truth, tension_render),
        'timing': Probe('timing', 'ms', args.deltas_timing, same, timing_truth, timing_render),
        'bow': Probe('bow', 'semitones', args.deltas_pitch, bow_prepare, bow_truth, bow_render),
        'fm': Probe('fm', 'decades', args.deltas_fm, same, fm_truth, fm_render),
        'damping': Probe('damping', 'raw', args.deltas_damping, same, damping_truth, damping_render),
    }


# ---------------------------------------------------------------- losses

def set_loss(name: str):
    P.LOSS = name
    # as parallel.py's __main__: the texture loss alone drops the information loss
    P.INFORMATION_COEFF = 0 if name == 'texture' else DEFAULT_INFORMATION_COEFF


DEFAULT_INFORMATION_COEFF = P.INFORMATION_COEFF


def objective(target: torch.Tensor, recon: torch.Tensor, with_info: bool) -> torch.Tensor:
    """
    (1, 1, n), (b, 1, n) -> (b,): the reconstruction part of real_example_loss
    (loss_func + INFORMATION_COEFF * information_loss), per item
    """
    out = []
    for i in range(recon.shape[0]):
        r = recon[i:i + 1]
        loss = P.loss_func(target, r)
        if with_info and P.INFORMATION_COEFF:
            loss = loss + P.INFORMATION_COEFF * P.information_loss(target, r)
        out.append(loss)
    return torch.stack(out)


def batched_loss(probe: Probe, setup: Setup, target: torch.Tensor, thetas: torch.Tensor,
                 chunk: int, with_info: bool) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for i in range(0, thetas.shape[0], chunk):
            out.append(objective(target, probe.render(setup, thetas[i:i + chunk]), with_info))
    return torch.cat(out)


# ---------------------------------------------------------------- estimators

def backprop_grad(probe, setup, target, theta, with_info) -> Tuple[torch.Tensor, float]:
    theta = theta.clone()[None].requires_grad_(True)
    loss = objective(target, probe.render(setup, theta), with_info)[0]
    (g,) = torch.autograd.grad(loss, theta)
    return g[0].detach(), loss.item()


def smoothed_grad(probe, setup, target, theta, sigma, n_pairs, chunk, with_info) -> torch.Tensor:
    eps = torch.randn(n_pairs, theta.shape[0], device=device)
    if theta.shape[0] == 1:
        # one dimension: +-1, so every pair probes exactly +-sigma
        eps = torch.sign(eps)
    thetas = torch.cat([theta + sigma * eps, theta - sigma * eps])
    losses = batched_loss(probe, setup, target, thetas, chunk, with_info)
    diff = losses[:n_pairs] - losses[n_pairs:]
    return (diff[:, None] * eps).sum(0) / (2 * sigma * n_pairs)


def perturbation(dim: int, delta: float) -> torch.Tensor:
    """a random offset of size delta: +-delta in 1-d, else N(0, delta ** 2) per coordinate"""
    if dim == 1:
        return delta * torch.sign(torch.randn(1, device=device))
    return delta * torch.randn(dim, device=device)


def cosine(g: torch.Tensor, d: torch.Tensor) -> float:
    if not torch.isfinite(g).all():
        return float('nan')
    gn, dn = g.norm(), d.norm()
    if gn == 0 or dn == 0:
        return 0.
    return (torch.dot(-g, d) / (gn * dn)).item()


# ---------------------------------------------------------------- slices

def plot_slices(probe: Probe, setup: Setup, target, losses, args, out_dir):
    truth = probe.truth(setup)
    direction = perturbation(truth.shape[0], 1.)
    direction = direction / (direction.abs().max() if truth.shape[0] == 1 else direction.std())
    span = max(probe.deltas) * 1.5
    s = torch.linspace(-span, span, args.slice_points, device=device)
    thetas = truth[None] + s[:, None] * direction[None]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in losses:
        set_loss(name)
        values = batched_loss(probe, setup, target, thetas, args.chunk, not args.no_info).cpu().numpy()
        lo, hi = np.nanmin(values), np.nanmax(values)
        ax.plot(s.cpu().numpy(), (values - lo) / (hi - lo + 1e-12), label=name)
    for d in probe.deltas:
        ax.axvline(d, color='0.85', lw=0.8)
        ax.axvline(-d, color='0.85', lw=0.8)
    ax.set_xlabel(f'offset from the truth along one random direction ({probe.unit} per coordinate)')
    ax.set_ylabel('loss, min-max normalized per loss')
    ax.set_title(f'{probe.name}: loss slice (grey lines: the --deltas tested)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'slices_{probe.name}.png'), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    parser = ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--probes', nargs='+', default=['pitch', 'tension', 'timing', 'bow', 'fm', 'damping'],
                        choices=['pitch', 'tension', 'timing', 'bow', 'fm', 'damping'])
    parser.add_argument('--losses', nargs='+', default=['multiband', 'texture'],
                        choices=['multiband', 'pointcloud', 'hybrid', 'texture', 'texture_stft'])
    parser.add_argument('--mp-dict-path', default=None, help='for --losses pointcloud/hybrid')
    parser.add_argument('--no-info', action='store_true',
                        help='leave out the information loss (INFORMATION_COEFF * information_loss), '
                             'which training adds to every loss but texture')
    parser.add_argument('--trials', type=int, default=8, help='random instruments (targets) per probe')
    parser.add_argument('--n-pairs', type=int, default=16,
                        help='antithetic sample pairs per smoothed gradient (2x this many syntheses)')
    parser.add_argument('--sigma-ratios', type=float, nargs='+', default=[0.25, 1.0],
                        help="smoothing widths, as fractions of each delta")
    parser.add_argument('--deltas-pitch', type=float, nargs='+', default=[0.25, 1., 3., 12.])
    parser.add_argument('--deltas-timing', type=float, nargs='+', default=[1., 5., 20., 80.])
    parser.add_argument('--deltas-fm', type=float, nargs='+', default=[0.05, 0.2, 0.5, 1.])
    parser.add_argument('--deltas-damping', type=float, nargs='+', default=[0.1, 0.5, 1., 3.])
    parser.add_argument('--n-samples', type=int, default=2 ** 17)
    parser.add_argument('--n-nodes', type=int, default=P.N_NODES)
    parser.add_argument('--n-layers', type=int, default=2)
    parser.add_argument('--n-events', type=int, default=16)
    parser.add_argument('--excitation', choices=P.EXCITATIONS, default=None,
                        help='pin the excitation (the bow probe always uses pure bow)')
    parser.add_argument('--no-reverb', action='store_true')
    parser.add_argument('--chunk', type=int, default=4, help='syntheses per batch (GPU memory)')
    parser.add_argument('--slice-points', type=int, default=61)
    parser.add_argument('--no-slices', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default=None, help='default: rl_diagnostic/<timestamp>')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    P.MP_DICT_PATH = args.mp_dict_path
    P.FIXED_EXCITATION = args.excitation
    P.USE_REVERB = not args.no_reverb
    P.INTEGRATOR = 'sample_rate'

    out_dir = args.out or os.path.join('rl_diagnostic', time.strftime('%Y%m%d-%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)

    verb = NeuralReverb.from_directory(
        Config.impulse_response_path(), samplerate=22050, n_samples=args.n_samples).to(device)
    probes = make_probes(args, verb)
    with_info = not args.no_info

    rows = []
    started = time.time()
    for probe_name in args.probes:
        probe = probes[probe_name]
        for trial in range(args.trials):
            _NOISE_SEED[0] = args.seed * 1000 + trial
            setup = random_setup(args.n_samples, args.n_nodes, args.n_layers, args.n_events, verb)
            setup = probe.prepare(setup)
            truth = probe.truth(setup)
            with torch.no_grad():
                raw = probe.render(setup, truth[None])
            peak = raw.abs().max()
            if not torch.isfinite(peak) or peak < 1e-6:
                print(f'{probe_name} trial {trial}: silent or non-finite target, skipped')
                continue
            setup = dataclasses.replace(setup, wet_dry=setup.wet_dry / peak)
            with torch.no_grad():
                target = probe.render(setup, truth[None])

            if trial == 0 and not args.no_slices:
                plot_slices(probe, setup, target, args.losses, args, out_dir)

            for loss_name in args.losses:
                set_loss(loss_name)
                with torch.no_grad():
                    silence = objective(target, torch.zeros_like(target), with_info)[0].item()
                    at_truth = objective(target, target, with_info)[0].item()
                for delta in probe.deltas:
                    offset = perturbation(truth.shape[0], delta)
                    theta = truth + offset
                    to_truth = -offset
                    g, loss = backprop_grad(probe, setup, target, theta, with_info)
                    common = dict(probe=probe_name, unit=probe.unit, loss=loss_name, delta=delta,
                                  trial=trial, dim=truth.shape[0],
                                  loss_gap=(loss - at_truth) / (silence - at_truth + 1e-12))
                    rows.append(dict(common, estimator='backprop', cos=cosine(g, to_truth),
                                     grad_norm=g.norm().item(), syntheses=1))
                    for ratio in args.sigma_ratios:
                        gs = smoothed_grad(probe, setup, target, theta, ratio * delta,
                                           args.n_pairs, args.chunk, with_info)
                        rows.append(dict(common, estimator=f'smoothed_{ratio:g}', cos=cosine(gs, to_truth),
                                         grad_norm=gs.norm().item(), syntheses=2 * args.n_pairs))
            print(f'{probe_name} trial {trial + 1}/{args.trials} done ({time.time() - started:.0f}s)')

    with open(os.path.join(out_dir, 'summary_raw.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = evaluate(rows)
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print_summary(summary)
    print(f'\nwrote {out_dir}/summary.csv, summary_raw.csv and slices_*.png')


def evaluate(rows: List[dict]) -> List[dict]:
    """
    per (probe, loss, delta, estimator), over trials:
      toward   fraction of trials whose -gradient points towards the truth
               (cos > 0); 0.5 is chance
      cos      mean cosine between -gradient and the direction to the truth
      nonfinite  fraction of trials with a NaN/inf gradient
      gap      median loss at the perturbed point, as a fraction of the
               loss of silence: ~0 means the perturbation is barely heard
    """
    keys = sorted({(r['probe'], r['loss'], r['delta'], r['estimator']) for r in rows},
                  key=lambda k: (k[0], k[1], k[2], k[3] != 'backprop', k[3]))
    out = []
    for probe, loss, delta, est in keys:
        rs = [r for r in rows if (r['probe'], r['loss'], r['delta'], r['estimator']) == (probe, loss, delta, est)]
        cos = np.array([r['cos'] for r in rs], dtype=float)
        finite = np.isfinite(cos)
        out.append(dict(
            probe=probe, unit=rs[0]['unit'], dim=rs[0]['dim'], loss=loss, delta=delta, estimator=est,
            trials=len(rs),
            toward=float((cos[finite] > 0).mean()) if finite.any() else float('nan'),
            cos=float(cos[finite].mean()) if finite.any() else float('nan'),
            nonfinite=float((~finite).mean()),
            gap=float(np.median([r['loss_gap'] for r in rs])),
            syntheses=rs[0]['syntheses']))
    return out


def print_summary(summary: List[dict]):
    print(f'\n{"probe":8} {"loss":12} {"delta":>8} {"estimator":15} {"toward":>7} {"cos":>7} '
          f'{"nonfin":>7} {"gap":>8}')
    last = None
    for s in summary:
        group = (s['probe'], s['loss'])
        if last is not None and group != last:
            print()
        last = group
        print(f'{s["probe"]:8} {s["loss"]:12} {s["delta"]:>8g} {s["estimator"]:15} '
              f'{s["toward"]:>7.2f} {s["cos"]:>7.3f} {s["nonfinite"]:>7.2f} {s["gap"]:>8.3g}')


if __name__ == '__main__':
    main()
