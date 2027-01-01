"""
`parallel.py --mode self_supervised_only`, reduced to one question: can the
transformer encoder tell what instrument it's hearing?

As there, every example is synthetic: a random instrument (a stack of layers
of damped harmonic oscillators, plus excitation, rooms and wet/dry mix) is
played by a random performance (forces, tension and damping mods), and the
encoder hears the audio.  Here it estimates only the instrument, and is only
ever told how far off its parameters are.  The performance is neither
estimated nor scored, and nothing is rendered in the training graph: there's no
reconstruction loss, so no gradient passes through an oscillator.

The loss is parallel.py's, minus everything about control signals:
  - instrument_param_loss: excitation, bow, rooms, wet/dry and output gains
  - node_param_loss: each node's tension, damping, mass, gain, filter and
    router weights, once estimated nodes are paired with known ones.
    matched_param_loss also pairs them by what they play; here there are only
    their parameters to go by (see match_nodes).

    python parallel_instr_only.py
"""
from argparse import ArgumentParser
from dataclasses import fields, replace
from typing import Callable, Dict, List, Tuple

import torch
from conjure import loggers, serve_conjure
from conjure.logger import encode_audio
from torch.optim import Adam

import parallel as P
from modules import max_norm
from modules.normalization import unit_norm
from util import device

N_NODES = 16
N_LAYERS = 2
N_SAMPLES = 2 ** 17
BATCH_SIZE = 8
PORT = 9993
COLLECTION = 'parallel_instr_only'

P.ENCODER_ARCH = 'transformer'
# parallel.py boosts all but the last layer's gains at init to get gradients
# back through the FM.  There's no such path here, and ~1 is a typical known gain
P.FM_LAYER_GAIN = 1.
# where P.TrainingGuard writes
P.CHECKPOINT_ROOT = 'checkpoints/parallel_instr_only'
P.NAN_DUMP_ROOT = 'nan_dumps/parallel_instr_only'

# per-layer params, rooms, (dry, wet)
Instrument = Tuple[List[P.InstrumentDefinitionTensors], torch.Tensor, torch.Tensor]


class InstrumentEncoder(P.InstrumentAutoencoder):
    """parallel.py's autoencoder, without its performance heads or decoder"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for unused in ('control', 'tension', 'damp', 'influence_decay', 'layer_mix', 'final_gain'):
            delattr(self, unused)

    def forward(self, audio: torch.Tensor) -> Instrument:
        """as estimate_params, for (batch, 1, n_samples) audio"""
        features, _log_level = self.analysis(audio)
        attn = self.latents_attn(features)
        if P.USE_ATTENTION_NORM:
            attn = unit_norm(attn, dim=-1)
        latent = torch.mean(self.latents(features) * attn, dim=-1)

        excitation_mix, bow_tension = self.compute_excitation(latent)
        params = []
        for hyper in self.hyper_networks:
            p = hyper(latent)
            params.append(replace(
                p,
                damping=P.compute_damping(p.damping, self.hyper_params.base_resonance),
                excitation_mix=excitation_mix,
                bow_tension=bow_tension))
        return params, torch.relu(self.room_mix(latent)), self.wet_dry(latent)


def known_instrument(example: dict) -> Instrument:
    return example['known_params'], example['known_rooms'], example['known_wet_dry']


def map_instrument(f: Callable[[torch.Tensor], torch.Tensor], instrument: Instrument) -> Instrument:
    """f, applied to every tensor"""
    params, rooms, wet_dry = instrument
    return (
        [P.InstrumentDefinitionTensors(**{x.name: f(getattr(p, x.name)) for x in fields(p)}) for p in params],
        f(rooms), f(wet_dry))


@torch.no_grad()
def match_nodes(
        known: List[P.InstrumentDefinitionTensors],
        est: List[P.InstrumentDefinitionTensors]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    (batch, n) indices of the estimated node, and control channel, that goes
    with each known one.  As matched_param_loss, there's one order of nodes for
    every layer, since a performance's mods address the same node in all of
    them.  Nodes are paired by their scalars and filters, then control channels
    by which nodes they're routed to.
    """
    node_cost = sum(
        torch.cdist(P.node_features(k), P.node_features(e), p=1)
        + torch.cdist(P.wet_filters(k), P.wet_filters(e))
        for k, e in zip(known, est))
    nodes = P.assign(node_cost)
    channels = P.assign(sum(
        torch.cdist(k.force_router, P.reorder(e.force_router, nodes, dim=2), p=1)
        for k, e in zip(known, est)))
    return nodes, channels


def instrument_loss(known: Instrument, est: Instrument) -> Dict[str, torch.Tensor]:
    """{'shared': ..., 'nodes': ...}, to be added; both are means over the batch"""
    known_params, known_rooms, known_wet_dry = known
    est_params, est_rooms, est_wet_dry = est
    batch = known_rooms.shape[0]

    no_mod = torch.zeros(batch, 1, 1, device=known_rooms.device)
    use_nodes = P.MATCH_NODE_WEIGHT > 0
    shared = P.instrument_param_loss(
        None, None, no_mod, no_mod, no_mod, no_mod,
        known_params, est_params, known_rooms, est_rooms, known_wet_dry, est_wet_dry,
        # without matching, fall back on sorted fields and singular values
        node_terms=not use_nodes)
    nodes = torch.zeros_like(shared)
    if use_nodes:
        nodes = P.MATCH_NODE_WEIGHT * P.node_param_loss(
            known_params, est_params, *match_nodes(known_params, est_params))
    return dict(shared=shared / batch, nodes=nodes / batch)


def align(known: Instrument, est: Instrument) -> List[P.InstrumentDefinitionTensors]:
    """the estimated layers, with nodes and control channels in the known ones' order"""
    nodes, channels = match_nodes(known[0], est[0])
    per_node = ('mass', 'tension', 'damping', 'gains', 'filters', 'filters_mix')
    return [
        replace(
            p,
            **{name: P.reorder(getattr(p, name), nodes) for name in per_node},
            force_router=P.reorder(P.reorder(p.force_router, channels, dim=1), nodes, dim=2),
            tension_router=P.reorder(P.reorder(p.tension_router, nodes, dim=1), nodes, dim=2))
        for p in est[0]]


@torch.no_grad()
def parameter_errors(known: Instrument, est: Instrument) -> Dict[str, float]:
    """
    mean absolute error of each kind of parameter, after matching.  Tension and
    bow are in octaves of frequency; damping is log10 of the loss per frame.
    """
    octaves = 0.5 / torch.log10(torch.tensor(2.)).item()
    aligned = align(known, est)

    def error(f: Callable, first_layer: int = 0) -> float:
        return torch.stack([
            torch.abs(f(k) - f(e)).mean()
            for k, e in list(zip(known[0], aligned))[first_layer:]]).mean().item()

    return dict(
        tension=error(lambda p: torch.log10(p.tension)) * octaves,
        damping=error(lambda p: torch.log10(1 - p.damping + 1e-8)),
        mass=error(lambda p: p.mass),
        gain=error(lambda p: p.gains),
        filters=error(P.wet_filters),
        frouter=error(lambda p: p.force_router),
        # nothing is routed into the first layer's tension
        trouter=error(lambda p: p.tension_router, first_layer=1),
        excite=error(lambda p: p.excitation_mix),
        bow=error(lambda p: torch.log10(p.bow_tension)) * octaves,
        rooms=torch.abs(known[1] - est[1]).mean().item(),
        wetdry=torch.abs(known[2] - est[2]).mean().item())


# image name -> (one layer's parameters as (batch, nodes, 1), the range shown),
# drawn as nodes x layers
NODE_IMAGES = {
    'masses': (lambda p: torch.log10(p.mass), P.SYNTHETIC_LOG10_MASS_RANGE),
    'tensions': (lambda p: torch.log10(p.tension), P.TENSION_EXPONENT_RANGE),
    # log10 of the loss per frame, negated: brighter rings for longer
    'dampings': (lambda p: -torch.log10(1 - p.damping + 1e-8), (0., 4.)),
    'gains': (lambda p: torch.log10(p.gains.abs() + 1e-8)[..., None], P.SYNTHETIC_LOG10_GAIN_RANGE),
}
# image name -> routers, drawn as |weight|, the layers side by side in time
ROUTER_IMAGES = {
    'forcerouters': lambda params: [p.force_router for p in params],
    'fmrouters': lambda params: [p.tension_router for p in params[1:]],
}
# no name may be a prefix of another (see parallel.SYNTHETIC_CONTROL_LOGGERS)
IMAGE_LOGGERS = [
    f'{which}-{name}' for name in (*NODE_IMAGES, *ROUTER_IMAGES) for which in ('known', 'est')]


@torch.no_grad()
def parameter_images(known: Instrument, est: Instrument) -> List[torch.Tensor]:
    """
    the first example's images, in [0, 1], in IMAGE_LOGGERS' order.  The known
    and estimated image of a pair have nodes in the same order (by the last
    layer's pitch) and the same scale, so they can be compared directly.
    """
    known, est = (map_instrument(lambda x: x[:1], i) for i in (known, est))
    known = (P.sort_nodes_by_pitch(known[0]), *known[1:])
    both = known[0], align(known, est)

    images = []
    for f, (lo, hi) in NODE_IMAGES.values():
        images.extend(
            ((torch.cat([f(p) for p in params], dim=-1) - lo) / (hi - lo)).clamp(0, 1) for params in both)
    for f in ROUTER_IMAGES.values():
        pair = [torch.cat(f(params), dim=-1).abs() for params in both]
        images.extend((x / pair[0].max()).clamp(0, 1) for x in pair)
    return images


@torch.no_grad()
def play_estimate(model: InstrumentEncoder, example: dict, est: Instrument) -> torch.Tensor:
    """(1, 1, n_samples): the first estimated instrument, given the known one's performance"""
    params, rooms, wet_dry = map_instrument(lambda x: x[:1], est)
    return P.synthesize_known_signal(
        hyper=model.hyper_params,
        cs=example['known_cs'][:1],
        tension_mod=example['known_tension_mod'][:1],
        damp_mod=example['known_damp_mod'][:1],
        params_list=params, rooms=rooms, wet_dry_mix=wet_dry,
        verb=model.verb, device=rooms.device)


def train(args):
    # n_to_keep is only for the performance heads
    model_kwargs = P.make_model_kwargs(args.n_samples, args.n_nodes, args.n_layers, n_to_keep=P.N_TO_KEEP)
    model = InstrumentEncoder(**model_kwargs).to(device)
    optim = Adam(model.parameters(), lr=args.lr)
    guard = P.TrainingGuard('train', model, optim, model_kwargs)
    if args.resume:
        guard.resume(args.resume)

    collection = P.make_collection(COLLECTION)
    # est-audio: see play_estimate
    known_audio, est_audio = loggers(['known-audio', 'est-audio'], 'audio/wav', encode_audio, collection)
    image_loggers = P.image_loggers(IMAGE_LOGGERS, collection)
    serve_conjure(
        [known_audio, est_audio, *image_loggers],
        port=args.port, n_workers=1, web_components_version=P.WEB_COMPONENTS_VERSION)

    while True:
        optim.zero_grad()
        with torch.no_grad():
            example = P.make_synthetic_example(model, args.batch_size, device)
        known = known_instrument(example)
        est = model(example['synthetic_audio'])
        losses = instrument_loss(known, est)
        loss = sum(losses.values())
        loss.backward()

        if not guard(example, losses):
            continue

        print(
            guard.step, f'loss {loss.item():.2f}',
            ' '.join(f'{k} {v.item():.2f}' for k, v in losses.items()),
            guard.format_diagnostics())

        if guard.step % args.log_every == 0:
            est = map_instrument(torch.detach, est)
            if args.batch_size > 1:
                # the same estimates scored against the wrong examples.  While this
                # is no worse than the loss, the encoder is just guessing an average
                # instrument, whatever it hears
                wrong = instrument_loss(map_instrument(lambda x: x.roll(1, dims=0), known), est)
                print(f'  loss vs. other examples: {sum(wrong.values()).item():.2f}')
            print('  errors:', ' '.join(f'{k} {v:.3f}' for k, v in parameter_errors(known, est).items()))
            known_audio(max_norm(example['synthetic_audio'][0]))
            est_audio(max_norm(play_estimate(model, example, est)[0]))
            for logger, image in zip(image_loggers, parameter_images(known, est)):
                logger(image)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--n-nodes', type=int, default=N_NODES, help='nodes per layer')
    parser.add_argument('--n-layers', type=int, default=N_LAYERS)
    parser.add_argument('--n-samples', type=int, default=N_SAMPLES)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=P.LEARNING_RATE)
    parser.add_argument(
        '--match-node-weight', type=float, default=P.MATCH_NODE_WEIGHT,
        help='weight of the matched per-node parameters and routers; 0 compares sorted values and '
             'singular values instead (see parallel.instrument_param_loss)')
    parser.add_argument('--no-reverb', action='store_true', help='see parallel.USE_REVERB')
    parser.add_argument(
        '--excitation', choices=P.EXCITATIONS, default=None,
        help='pin the excitation mix to one excitation (see parallel.FIXED_EXCITATION)')
    parser.add_argument('--log-every', type=int, default=10, help='steps between parameter errors, images and audio')
    parser.add_argument('--port', type=int, default=PORT)
    parser.add_argument('--resume', default=None, help='a checkpoint .pt to continue from')
    args = parser.parse_args()

    P.MATCH_NODE_WEIGHT = args.match_node_weight
    P.USE_REVERB = not args.no_reverb
    P.FIXED_EXCITATION = args.excitation

    train(args)
