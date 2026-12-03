"""
Replays a step that jax_ae.py skipped for non-finite loss/gradients, from
the dump it wrote (--nan-dump-dir): the same model, optimizer state, batch
and random key.  Not bit-exact (GPU reductions/scatters aren't
deterministic, and the decomposition's discrete choices can flip on
those differences), but a failure that comes from the weights reproduces.

  1. which gradient leaves are non-finite, and the loss
  2. the generator's overflow diagnostics (ParallelGenerator.diagnostics)
     for the events the real decomposition chose, vs the last good step's
  3. the same weights on each batch item alone, and on a benign input
     (white noise, peak-normalized): non-finite there too => the model,
     not the batch, has gone bad
  4. with jax_debug_nans, the first primitive that produces a NaN -- often
     coarse: a NaN inside `decompose`'s loop is reported at the loop
     (a `scan`) as a whole, so 2. and 3. are usually the better guide

    .venv/bin/python diagnose_jax_ae_nan.py nan_dumps/jax_ae/<stamp>/stepXXXXXXXX
"""
import json
import os
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import jax_ae


def main(path: str):
    with open(os.path.join(path, 'state.json')) as f:
        meta = json.load(f)
    args = jax_ae.build_parser().parse_args(meta['argv'])
    jax_ae.validate_args(args)

    model_key, generator_key, _ = jax.random.split(jax.random.key(args.seed), 3)
    model = jax_ae.build_model(args, model_key, generator_key)
    opt_state = jax_ae.make_optimizer(args).init(eqx.filter(model, eqx.is_array))
    model, opt_state, _ = jax_ae.load_checkpoint(os.path.join(path, 'state.eqx'), model, opt_state)
    batch = jnp.asarray(np.load(os.path.join(path, 'batch.npy')))
    key = jax.random.wrap_key_data(jnp.asarray(np.load(os.path.join(path, 'key.npy'))))
    compute_loss = jax_ae.make_compute_loss(args)

    print(f'dump: step {meta["step"]}, loss {meta["loss"]}, {len(meta["bad_leaves"])} bad gradient leaves')
    for name in meta['bad_leaves'][:10]:
        print(f'  {name}')
    if len(meta['bad_leaves']) > 10:
        print(f'  ... and {len(meta["bad_leaves"]) - 10} more')
    print(f'  diagnostics:            {jax_ae.format_diagnostics(meta["diagnostics"], model.generator)}')
    if meta.get('last_good_diagnostics'):
        print(f'  last good diagnostics:  {jax_ae.format_diagnostics(meta["last_good_diagnostics"], model.generator)}')

    @eqx.filter_jit
    def loss_and_grads(model, batch, key):
        return eqx.filter_value_and_grad(compute_loss, has_aux=True)(model, batch, key)

    def check(label, batch, key):
        (loss, aux), grads = loss_and_grads(model, batch, key)
        names = []
        stats = jax_ae.gradient_statistics(grads, names)
        bad = [n for n, ok in zip(names, np.asarray(stats['leaf_finite'])) if not ok]
        print(f'{label}: loss {float(loss):.4g}, {len(bad)} of {len(names)} gradient leaves non-finite, '
              f'|g| (finite part) {float(stats["norm"]):.4g}')
        return aux

    print('\nreplay:')
    aux = check('  whole batch', batch, key)
    diagnostics = jax_ae.generator_diagnostics(model.generator, aux['events'])
    if diagnostics:
        print(f'  replayed diagnostics: {jax_ae.format_diagnostics(diagnostics, model.generator)}')
    for j in range(batch.shape[0]):
        check(f'  item {j} alone', batch[j:j + 1], key)

    noise = jax.random.uniform(jax.random.key(1), (1, batch.shape[-1]), minval=-1., maxval=1.)
    check('  benign input (white noise; non-finite here => the model, not the batch, is bad)', noise, key)

    print('\nwith jax_debug_nans (the first primitive to produce a NaN):')
    jax.config.update('jax_debug_nans', True)
    # a freshly jitted function: one already compiled runs without the checks
    fresh = eqx.filter_jit(eqx.filter_value_and_grad(lambda m, b, k: compute_loss(m, b, k), has_aux=True))
    try:
        jax.block_until_ready(fresh(model, batch, key))
        print('  no NaN raised (an Inf, rather than a NaN, may be the problem)')
    except FloatingPointError as e:
        print(' ', str(e).splitlines()[0])
        import traceback
        frames = [f for f in traceback.extract_tb(e.__traceback__) if 'jax_ae.py' in f.filename or 'hyper_rnn.py' in f.filename]
        if frames:
            print('  innermost frames in jax_ae.py / hyper_rnn.py:')
            for f in frames[-6:]:
                print(f'    {os.path.basename(f.filename)}:{f.lineno} {f.line}')
        else:
            print('  (reported at a whole loop/scan, not a single op: see the diagnostics above)')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
