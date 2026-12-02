"""
Forensics for parallel.py's NaN/Inf gradients.

  stress:  feeds a model (fresh, or from a checkpoint) synthetic inputs chosen
           to test the "near-silent/odd clips get normalized into a roar"
           hypothesis, through the *same* normalization data/datastore.py
           applies, and reports which produce non-finite losses/gradients.

  drift:   the other hypothesis -- the *weights* drift somewhere every input
           NaNs (which would explain skipping every step, since skipped steps
           can't move the weights back): pushes one parameter group of a fresh
           model at a time toward an extreme and reports where NaNs start.

  replay:  reruns a dump written by parallel.TrainingGuard: finds the first
           op that produces a NaN in the backward pass, tests each batch item
           on its own, and tests the same weights on a benign input, to tell
           "bad batch" from "bad model".

    .venv/bin/python diagnose_parallel_nan.py stress [--checkpoint PATH] [--seeds 3]
    .venv/bin/python diagnose_parallel_nan.py drift
    .venv/bin/python diagnose_parallel_nan.py replay nan_dumps/parallel/<mode>/<stamp>/stepXXXXXXXX.pt
"""
import math
from argparse import ArgumentParser

import numpy as np
import torch

import parallel
from parallel import (
    InstrumentAutoencoder, audio_stats, make_model_kwargs, nonfinite_grads, param_health,
    real_example_loss, synthetic_example_loss)
from util import device

N_SAMPLES = 2 ** 17
SR = 22050


def datastore_normalize(x: np.ndarray) -> np.ndarray:
    """data/datastore.py's batch_stream(normalize=True) *before* it was fixed to use the abs peak (divided by max(), not max(abs()))"""
    return x / (np.abs(x.max(axis=-1, keepdims=True)) + 1e-12)


def abs_peak_normalize(x: np.ndarray) -> np.ndarray:
    """what that normalization presumably means to do"""
    return x / (np.abs(x).max(axis=-1, keepdims=True) + 1e-12)


def raw_cases(rng: np.random.Generator) -> dict:
    t = np.arange(N_SAMPLES) / SR
    tone = np.sin(2 * np.pi * 220 * t) * np.exp(-t * 2) + 0.3 * np.sin(2 * np.pi * 557 * t) * np.exp(-t)
    noise = rng.standard_normal(N_SAMPLES)
    impulse = np.zeros(N_SAMPLES)
    impulse[1000] = 1
    late = np.zeros(N_SAMPLES)
    late[-2000:] = 0.5 * tone[:2000]  # a short file padded with zeros (see batch_stream)
    return {
        'benign tone': tone,
        'benign noise burst': noise * np.exp(-t * 4),
        'digital silence': np.zeros(N_SAMPLES),
        'dither 1e-7': noise * 1e-7,
        'dither 1e-4': noise * 1e-4,
        'silence + quiet click': impulse * 1e-5,
        'single impulse': impulse,
        'zeros then late onset': late,
        'DC offset only': np.full(N_SAMPLES, 0.3),
        'negative DC + tone': 0.1 * tone - 0.5,
        # all-negative except a tiny positive excursion: max() ~ 1e-6, so
        # datastore's max-based normalize scales by ~1e6
        'negative-going, tiny positive peak': -np.abs(0.5 * tone) + 1e-6 * (impulse > 0),
        'full-scale square': np.sign(np.sin(2 * np.pi * 110 * t)),
        'full-scale white noise': np.clip(noise / 3, -1, 1),
        'loud (x1e3) tone': 1e3 * tone,
    }


def check(model, x: torch.Tensor) -> dict:
    model.zero_grad()
    loss, out = real_example_loss(model, x)
    loss.backward()
    bad = nonfinite_grads(model)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    gnorm = torch.sqrt(sum((g[torch.isfinite(g)] ** 2).sum() for g in grads)).item()
    gmax = max(g[torch.isfinite(g)].abs().max().item() if torch.isfinite(g).any() else 0 for g in grads)
    return dict(
        loss=loss.item(),
        recon_finite=bool(torch.isfinite(out['recon']).all()),
        recon_peak=out['recon'].detach().abs().max().item(),
        bad_params=len(bad),
        grad_norm=gnorm,
        grad_max=gmax,
        bad=bad)


def build(checkpoint: str = None, seed: int = 0):
    torch.manual_seed(seed)
    if checkpoint:
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        apply_config(state['config'])
        model = InstrumentAutoencoder(**state['model_kwargs']).to(device)
        model.load_state_dict(state['model'])
        return model, state
    model = InstrumentAutoencoder(**make_model_kwargs(N_SAMPLES, parallel.N_NODES, 2, parallel.N_TO_KEEP)).to(device)
    return model, None


def apply_config(config: dict):
    for k, v in config.items():
        setattr(parallel, k, v)


def stress(args):
    rng = np.random.default_rng(0)
    cases = raw_cases(rng)
    print(f'{"case":38s} {"norm":9s} {"in peak":>9s} {"in rms":>9s} {"loss":>10s} '
          f'{"recon pk":>9s} {"|g|":>9s} {"max g":>9s} bad')
    for seed in range(args.seeds):
        model, _ = build(args.checkpoint, seed)
        print(f'--- model seed {seed}' + (f' ({args.checkpoint})' if args.checkpoint else ' (fresh init)'))
        for name, raw in cases.items():
            for norm_name, norm in (('datastore', datastore_normalize), ('abs-peak', abs_peak_normalize)):
                x = norm(raw[None, :]).astype(np.float32)
                if norm_name == 'abs-peak' and np.allclose(x, datastore_normalize(raw[None, :])):
                    continue  # identical to the row above
                xt = torch.from_numpy(x).to(device).view(1, 1, N_SAMPLES)
                s = audio_stats(xt)[0]
                r = check(model, xt)
                flag = f'{r["bad_params"]} params NaN/Inf' if r['bad_params'] else ''
                if not r['recon_finite']:
                    flag += ' (recon non-finite)'
                print(f'{name:38s} {norm_name:9s} {s["absmax"]:9.3g} {s["rms"]:9.3g} {r["loss"]:10.4g} '
                      f'{r["recon_peak"]:9.3g} {r["grad_norm"]:9.3g} {r["grad_max"]:9.3g} {flag}')


@torch.no_grad()
def physical_ranges(model, x: torch.Tensor):
    """
    the instrument parameters the model estimates for x, layer by layer --
    the quantities with live exponentials/divisions: mass (drive / mass,
    x / omega), tension (10 ** t), and the FM exponent each layer feeds the
    next (tension *= 10 ** (routed previous-layer output), bounded by the
    previous layer's |output_gain| times the router's largest row sum)
    """
    _, t_mod, d_mod, params_list, rooms, mx = model.estimate_params(x)
    prev_og = None
    for j, p in enumerate(params_list):
        fm = ''
        if prev_og is not None:
            bound = prev_og * p.tension_router.abs().sum(dim=1).amax().item()
            fm = f' FM exponent bound={bound:.3g}'
        print(f'    layer {j}: mass min={p.mass.min().item():.3g} '
              f'log10 tension [{torch.log10(p.tension).min().item():.3g}, {torch.log10(p.tension).max().item():.3g}] '
              f'damping max={p.damping.max().item():.6f} '
              f'|gain| max={p.gains.abs().max().item():.3g} '
              f'|output_gain| max={p.output_gain.abs().max().item():.3g}{fm}')
        prev_og = p.output_gain.abs().max().item()
    print(f'    log10 bow tension={torch.log10(params_list[0].bow_tension).max().item():.3g} '
          f'|wet/dry| max={mx.abs().max().item():.3g} final_gain={model.final_gain.item():.3g}')


def drift(args):
    rng = np.random.default_rng(0)
    x = abs_peak_normalize(raw_cases(rng)['benign tone'][None, :]).astype(np.float32)
    x = torch.from_numpy(x).to(device).view(1, 1, N_SAMPLES)

    def bias(get):
        return lambda m, v: get(m).ln1.bias.fill_(v)

    def scale_down(get):
        # head output ~ 0, so e.g. mass -> its 1e-5 floor
        def f(m, v):
            get(m).ln1.bias.mul_(v)
            get(m).scale.mul_(v)
        return f

    knobs = [
        ('layer 0 output_gain (FM depth into layer 1)', bias(lambda m: m.hyper_networks[0].output_gain),
         [1, 3, 10, 20, 40, 80]),
        ('layer 1 tension_router (FM routing)', lambda m, v: m.hyper_networks[1].tension_router.scale.fill_(v),
         [1, 3, 10, 30]),
        ('tension exponent, all layers', lambda m, v: [h.to_tension.ln1.bias.fill_(v) for h in m.hyper_networks],
         [6, 9, 12, 20, 30, 40]),
        ('mass -> floor (head scaled by v)', lambda m, v: [scale_down(lambda mm: h.to_masses)(m, v) for h in m.hyper_networks],
         [1, 1e-1, 1e-2, 1e-3, 1e-4, 0]),
        ('bow tension exponent', bias(lambda m: m.to_bow_tension), [6, 9, 12, 20, 40]),
        ('damping logit, all layers', lambda m, v: [h.damping.ln1.bias.fill_(v) for h in m.hyper_networks],
         [0, 5, 10, 20, 50]),
        ('final_gain', lambda m, v: m.final_gain.fill_(v), [1, 10, 100, 1e3]),
    ]
    for name, knob, values in knobs:
        print(f'--- {name}')
        for v in values:
            model, _ = build(None, seed=0)
            with torch.no_grad():
                knob(model, v)
            r = check(model, x)
            flag = f'{r["bad_params"]} params NaN/Inf' if r['bad_params'] else ''
            if not r['recon_finite']:
                flag += ' (recon non-finite)'
            print(f'  {v:>8g}: loss={r["loss"]:10.4g} recon pk={r["recon_peak"]:9.3g} '
                  f'|g|={r["grad_norm"]:9.3g} {flag}')


def first_nan_op(model, loss_fn):
    """rerun with autograd anomaly detection: the traceback names the forward op whose backward made the NaN"""
    model.zero_grad()
    try:
        with torch.autograd.detect_anomaly(check_nan=True):
            loss = loss_fn()
            loss.backward()
        print('  anomaly mode: no NaN in backward this time (non-deterministic? noise excitation draws fresh noise)')
    except RuntimeError as e:
        print('  anomaly mode:', str(e).splitlines()[0])
        print('  (the forward-pass traceback printed above, as a warning, locates the op)')


def replay(args):
    state = torch.load(args.dump, map_location=device, weights_only=False)
    apply_config(state['config'])
    model = InstrumentAutoencoder(**state['model_kwargs']).to(device)
    model.load_state_dict(state['model'])
    inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in state['inputs'].items()}
    if 'known_params' in inputs:
        inputs['known_params'] = [
            type(p)(**{k: getattr(p, k).to(device) if isinstance(getattr(p, k), torch.Tensor) else getattr(p, k)
                       for k in p.__dataclass_fields__})
            for p in inputs['known_params']]

    print(f'dump: mode={state["mode"]} step={state["step"]}')
    print(f'  losses at the bad step: {state["losses"]}')
    print(f'  last good losses:       {state["last_good_loss"]}')
    print(f'  {len(state["bad_grads"])} params had NaN/Inf grads')
    if state.get('diagnostics'):
        print(f'  diagnostics at the bad step: {parallel.format_diagnostics(state["diagnostics"], state["model_kwargs"]["n_samples"])}')
    if state.get('last_good_diagnostics'):
        print(f'  last good diagnostics:       {parallel.format_diagnostics(state["last_good_diagnostics"], state["model_kwargs"]["n_samples"])}')
    for name, stats in state['audio_stats'].items():
        for j, s in enumerate(stats):
            print(f'  {name}[{j}]: absmax={s["absmax"]:.3g} max={s["max"]:.3g} rms={s["rms"]:.3g} '
                  f'crest={s["crest_db"]:.1f}dB dc={s["dc"]:.3g} zero={s["frac_zero"]:.2f}')
    print('  largest params:')
    for name, mx, finite in param_health(model, top=6):
        print(f'    {name}: {mx:.3g}{"" if finite else " NON-FINITE"}')

    probe = inputs['batch'] if 'batch' in inputs else inputs['synthetic_audio']
    print('  estimated instrument for the dumped input:')
    physical_ranges(model, probe)

    if 'batch' in inputs:
        batch = inputs['batch']
        print('\nreal batch, as a whole:')
        r = check(model, batch)
        print(f'  loss={r["loss"]:.4g} recon_finite={r["recon_finite"]} bad params={r["bad_params"]}')
        print('real batch, one item at a time:')
        for j in range(batch.shape[0]):
            r = check(model, batch[j:j + 1])
            print(f'  item {j}: loss={r["loss"]:.4g} recon_finite={r["recon_finite"]} bad params={r["bad_params"]}')
        first_nan_op(model, lambda: real_example_loss(model, batch)[0])

    if 'synthetic_audio' in inputs:
        print('\nsynthetic example:')
        model.zero_grad()
        recon_loss, param_loss, _ = synthetic_example_loss(model, inputs)
        (recon_loss + param_loss).backward()
        print(f'  recon={recon_loss.item():.4g} param={param_loss.item():.4g} '
              f'bad params={len(nonfinite_grads(model))}')
        first_nan_op(model, lambda: sum(synthetic_example_loss(model, inputs)[:2]))

    print('\nsame weights, benign inputs (NaN here => the model, not the batch, is bad):')
    rng = np.random.default_rng(0)
    for name in ('benign tone', 'benign noise burst'):
        x = abs_peak_normalize(raw_cases(rng)[name][None, :]).astype(np.float32)
        r = check(model, torch.from_numpy(x).to(device).view(1, 1, N_SAMPLES))
        print(f'  {name}: loss={r["loss"]:.4g} recon_finite={r["recon_finite"]} bad params={r["bad_params"]}')


if __name__ == '__main__':
    parser = ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('stress')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--seeds', type=int, default=2)
    sub.add_parser('drift')
    p = sub.add_parser('replay')
    p.add_argument('dump')
    args = parser.parse_args()
    {'stress': stress, 'drift': drift, 'replay': replay}[args.cmd](args)
