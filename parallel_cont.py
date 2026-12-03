"""
"parallel continuous": `parallel.py`'s overfit_direct path (a bank of
directly-optimized damped-harmonic-oscillator layers fit to one real clip),
but the force control signal is no longer a directly-optimized raster
(LayerController.forces, abs/relu/top-k sparsified). Instead it is *rendered*
from a tree of positioned events, after `jax_hierarchical.py`'s decoder (with
no encoder: every parameter is optimized directly, as in overfit_direct):

  * the tree has N_LEVELS levels of BRANCHING children each, so
    BRANCHING ** N_LEVELS leaves (2 ** 7 = 128 by default).
  * every node has one scalar time position, refining its parent's, as in
    jax_hierarchical.py (positions are fractions of the segment, onsets):

        level 1    absolute: sigmoid(.), in [0, 1]
        level l    parent + SHIFT_DECAY ** (l - 1) * tanh(.), i.e. +- 0.5,
                   then +- 0.25 ... with SHIFT_DECAY = 0.5

    so the coarse levels move whole groups of events and each deeper level
    can only nudge its subtree by less.  At init the positions tile the
    segment evenly (a balanced BRANCHING-ary split of time).
  * each leaf is one event: a single vector the size of the control plane
    (n_nodes forces, one per oscillator), relu'd, struck at the leaf's
    position.  A leaf placed outside the segment is silent.
  * events are struck at audio rate, at their exact (fractional) sample
    positions, not on the 512-sample control grid: the force "plane" is
    (n_nodes, n_samples), which parallel.sample_rate_oscillator takes
    directly as strikes (and, for the noise/bow excitations, smoothed into
    the envelope a one-frame force would have, audio_rate_envelope).  So
    this needs --integrator sample_rate (parallel.py's default).  Each
    strike is a unit-area gaussian pulse STRIKE_WIDTH samples wide (std),
    placed by fft_shift (a phase ramp per leaf, on a 2x buffer, phase
    reduced mod 1 in float64): moving it is an exact translation, so its
    gradient is exact.

Why audio rate, and why a pulse (all measured with one event and a copy of
it 2-60 frames away as the target; "right-way" = the position's gradient
points toward the copy, out of 24 cases):

  * on the control grid, a position between frames is two part-strength
    strikes 512 samples apart, which partly cancel in each resonator: a
    split event loses 7-30% of its spectrogram mass, the L1 rewards that
    while it doesn't overlap the target, and every half frame becomes a
    false minimum ~50x deeper than the slope toward the target.  No
    gradient estimator through the grid did better than 13-19/24.
  * at audio rate with a full-band impulse: 20/24.  The derivative is
    exact (finite differences converge to it), but layer 1's output
    frequency-modulates layer 2 through 10 ** x and sqrt at audio rate,
    which aliases the impulse's near-Nyquist content, so the loss ripples
    within every sample, ~0.025 steep against a ~0.005 trend.  Smoothing
    the strike to a 1-sample gaussian removes most of that: 23/24.
  * --excitation learned (the noise/bow mix): 13/24 at any strike width.
    The noise and the bow's sawtooth are fixed in time while the event's
    envelope slides over them, so moving an event re-samples a different
    stretch of noise: the loss changes by ~1e-2 within a single sample.
    Hence --excitation impulse is this script's default; making noise and
    bow translate with their events would need per-event drives.

An event rings for a long time, so across whole-frame moves even the
unblurred loss (--blur none) slopes toward a distant target; the blur makes
that slope ~5-10x steeper.

The loss:

Loss (blur_loss): the L1 between the reconstruction's and the target's mel
spectrograms at several scales, as in jax_hierarchical.py: the spectrogram
itself, then gaussian blurs with std 1, 2, 4 ... frames (up to a quarter of
the frames) and, with --blur both, 1, 2, 4 ... mel bands (up to a quarter of
the bands), zero-padded at the ends and rescaled back to the unblurred total
(mass-preserving, so moving energy off the edges isn't rewarded).  Each
level's L1 is divided by the target's at that level, and the levels are
averaged.  A misplaced event still overlaps its target once both are blurred
enough, so its position gets a gradient toward it.

Everything downstream of the force plane -- the layers, damp_mod/
tension_mod (still rasters, as in parallel.py), reverb, the share export --
is parallel.py's own code, imported rather than copied, so it can't drift.
The `random` monitor is also parallel.py's: a random raster of a few events.

The previous version of this file (sparsemax-placed gesture atoms, with the
nested-dropout prefix loss) is commit 00db078.
"""
import math
from argparse import ArgumentParser, BooleanOptionalAction
from random import randint
from typing import List, Union
from urllib.parse import quote

import numpy as np
import torch
from torch.nn import functional as F
from torch import nn
from torch.optim import Optimizer

import conjure
from conjure import SupportedContentType, NumpySerializer, NumpyDeserializer, IdentitySerializer, IdentityDeserializer
from conjure.logger import encode_audio

import parallel as P
from modules import max_norm, sparsify
from util import device
from util.overfit import overfit_model


BRANCHING = 2
# BRANCHING ** N_LEVELS leaves (events)
N_LEVELS = 7
# level l's shift range, l >= 2: +- SHIFT_DECAY ** (l - 1) of the segment
SHIFT_DECAY = 0.5
# each event's strike: a unit-area gaussian pulse of this std, in samples,
# rather than a full-band impulse (see the module docstring)
STRIKE_WIDTH = 1.0
# this script's default excitation (see the module docstring); 'learned'
# means parallel.py's learned mix
EXCITATION = 'learned'

# random_forward: the range of the random factor each random event's
# amplitude is scaled by (1 = the learned events' peak force).  The floor
# keeps every event audible
RANDOM_EVENT_AMPLITUDE = (0.1, 1.0)

# mel spectrogram
N_MELS = 128
MEL_WINDOW = 2048
MEL_STEP = 256
SAMPLERATE = 22050

# blur_loss: which axes the levels blur ('both', 'time', 'freq', 'none'),
# and whether each blurred level is rescaled to the unblurred total
BLUR = 'both'
MASS_PRESERVING = True

CONTROL_RATE = 512
N_SAMPLES = 2 ** 17
N_LAYERS = 2
PORT = 9997


def mel_filterbank(
        n_fft: int, n_mels: int, samplerate: int,
        fmin: float = 20., fmax: float = None) -> torch.Tensor:
    """(n_fft // 2 + 1, n_mels) HTK-mel triangular filters"""
    fmax = fmax or samplerate / 2

    def hz_to_mel(f):
        return 2595 * math.log10(1 + f / 700)

    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = 700 * (10 ** (mels / 2595) - 1)
    bins = torch.linspace(0, samplerate / 2, n_fft // 2 + 1)[:, None]
    lo, center, hi = hz[None, :-2], hz[None, 1:-1], hz[None, 2:]
    up = (bins - lo) / (center - lo)
    down = (hi - bins) / (hi - center)
    return torch.clamp(torch.minimum(up, down), min=0)


_MEL_FB = mel_filterbank(MEL_WINDOW, N_MELS, SAMPLERATE).to(device)


def mel_spectrogram(x: torch.Tensor) -> torch.Tensor:
    """(1, 1, n_samples) -> (frames, mels)"""
    spec = P.stft(x, MEL_WINDOW, MEL_STEP, pad=True)
    return (spec @ _MEL_FB)[0, 0]


def gaussian_blur(x: torch.Tensor, std: float, dim: int) -> torch.Tensor:
    """
    a gaussian blur of `x` along `dim`, zero-padded at the ends (a direct
    convolution, truncated at 3 std)
    """
    radius = int(math.ceil(3 * std))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (t / std) ** 2)
    kernel = kernel / kernel.sum()
    moved = x.movedim(dim, -1)
    shape = moved.shape
    y = F.conv1d(moved.reshape(-1, 1, shape[-1]), kernel.view(1, 1, -1), padding=radius)
    return y.reshape(shape).movedim(-1, dim)


def blur_levels(grid: torch.Tensor, blur: str = None, mass_preserving: bool = None) -> List[torch.Tensor]:
    """
    grid: (frames, features).  The grid, then gaussian blurs with std 1, 2,
    4 ... along time (up to a quarter of the frames) and/or features (up to a
    quarter of them), each axis's std capped separately (jax_hierarchical.
    blur_levels)
    """
    blur = BLUR if blur is None else blur
    mass_preserving = MASS_PRESERVING if mass_preserving is None else mass_preserving
    n_frames, n_features = grid.shape
    n_time = int(np.log2(n_frames)) - 1 if blur in ('both', 'time') else 0
    n_freq = int(np.log2(n_features)) - 1 if blur in ('both', 'freq') else 0
    total = grid.sum()
    levels = [grid]
    for i in range(max(n_time, n_freq)):
        y = grid
        if n_time:
            y = gaussian_blur(y, 2.0 ** min(i, n_time - 1), 0)
        if n_freq:
            y = gaussian_blur(y, 2.0 ** min(i, n_freq - 1), 1)
        if mass_preserving:
            y = y * (total / (y.sum() + 1e-12))
        levels.append(y)
    return levels


def blur_level_losses(target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """(n_levels,): each level's mel L1, relative to the target's"""
    t = blur_levels(mel_spectrogram(target))
    r = blur_levels(mel_spectrogram(recon))
    return torch.stack([torch.abs(a - b).sum() / (torch.abs(b).sum() + 1e-8) for a, b in zip(r, t)])


def blur_loss(target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    return blur_level_losses(target, recon).mean()


def initial_shift_biases(n_levels: int, branching: int, decay: float) -> List[np.ndarray]:
    """
    jax_hierarchical.initial_shift_biases: raw shifts for each level so that,
    at init, the leaves tile the segment -- child k of a node at level l
    (0-based) sits at its parent's position + ((k + 0.5) / K - 0.5) * K ** -l
    (level 0: the cells' centres themselves)
    """
    k = np.arange(branching)
    biases = []
    for level in range(n_levels):
        if level == 0:
            p = (k + 0.5) / branching
            biases.append(np.log(p / (1 - p)))
        else:
            offset = ((k + 0.5) / branching - 0.5) * branching ** -level
            biases.append(np.arctanh(np.clip(offset / decay ** level, -0.99, 0.99)))
    return biases


class TreeController(P.LayerController):
    """
    P.LayerController, with its directly-optimized force raster replaced by
    a tree of positioned event vectors (see the module docstring)
    """

    def __init__(
            self,
            n_layers: int,
            n_nodes: int,
            n_samples: int,
            control_rate: int,
            branching: int = BRANCHING,
            n_levels: int = N_LEVELS,
            shift_decay: float = SHIFT_DECAY,
            strike_width: float = STRIKE_WIDTH):

        super().__init__(
            n_layers=n_layers,
            n_nodes=n_nodes,
            n_samples=n_samples,
            control_rate=control_rate)

        # the raster this class replaces
        del self.forces

        self.branching = branching
        self.n_levels = n_levels
        self.shift_decay = shift_decay
        self.strike_width = strike_width
        self.n_leaves = branching ** n_levels

        # level l (0-based) has branching ** (l + 1) nodes; node j's parent
        # (at level l - 1) is j // branching
        self.shifts = nn.ParameterList([
            nn.Parameter(torch.from_numpy(np.tile(bias, branching ** level)).float())
            for level, bias in enumerate(initial_shift_biases(n_levels, branching, shift_decay))])

        # mostly positive at init (~75% of cells alive), so the relu has
        # something to carve away rather than starting half dead
        self.leaves = nn.Parameter(torch.zeros(
            self.n_leaves, n_nodes).uniform_(-0.005, 0.015))

    def tree_positions(self) -> List[torch.Tensor]:
        """every level's node positions (onsets, as fractions of the segment), root-most first"""
        per_level = []
        positions = None
        for level, raw in enumerate(self.shifts):
            if level == 0:
                positions = torch.sigmoid(raw)
            else:
                positions = positions.repeat_interleave(self.branching) \
                    + self.shift_decay ** level * torch.tanh(raw)
            per_level.append(positions)
        return per_level

    def render(self, positions: torch.Tensor) -> torch.Tensor:
        """
        positions: (n_leaves,) onsets as fractions of the segment ->
        (1, n_nodes, n_samples) audio-rate forces: each leaf's (relu'd)
        vector as a band-limited impulse at its exact (fractional) sample
        position -- fft_shift, as one phase ramp per leaf, on a 2x buffer so
        nothing wraps into the segment.  Leaves more than half a segment
        outside it are dropped (silent either way).
        """
        n = self.n_samples
        length = 2 * n
        s = positions * n
        keep = ((s >= -n / 2) & (s < 1.5 * n)).to(positions.dtype).detach()
        amps = torch.relu(self.leaves) * keep[:, None]               # (leaves, nodes)

        # the phase ramp, k * s / length cycles, reduced mod 1 in float64:
        # k * s reaches ~1e10, far past float32's 24 bits
        k = torch.arange(n + 1, device=s.device, dtype=torch.float64)
        cycles = torch.remainder(k[None, :] * s.double()[:, None] / length, 1.).to(positions.dtype)
        ramps = torch.polar(torch.ones_like(cycles), -2 * math.pi * cycles)   # (leaves, bins)
        if self.strike_width > 0:
            # a unit-area gaussian pulse rather than a full-band impulse
            pulse = torch.exp(-0.5 * (2 * math.pi * k.to(positions.dtype) / length * self.strike_width) ** 2)
            ramps = ramps * pulse[None, :]

        spec = amps.T.to(ramps.dtype) @ ramps                          # (nodes, bins)
        forces = torch.fft.irfft(spec, n=length, dim=-1)[..., :n]
        return forces[None]

    def materialize_forces(
            self,
            forces: torch.Tensor = None,
            do_upsample: bool = True,
            n_to_keep: int = None) -> torch.Tensor:
        """
        the rendered tree, or `forces` as-is when given (it is already a
        force plane, see random_forward). Same signature as the parent's, so
        P.encode_share_state_bytes keeps working.
        """
        if forces is not None:
            return forces
        return self.render(self.tree_positions()[-1])

    def forward(
            self,
            sum_output: bool = True,
            forces: torch.Tensor = None,
            n_to_keep: int = None):
        if forces is None:
            # the events are audio rate, which only the sample-rate
            # oscillator takes (`sequential` integrates control frames)
            if P.INTEGRATOR != 'sample_rate':
                raise ValueError('the audio-rate event drive needs --integrator sample_rate')
            forces = self.materialize_forces()
        return super().forward(sum_output=sum_output, forces=forces)

    def random_forward(self, sum_output: bool = True, n_to_keep: int = None):
        """
        parallel.py's own random control signal (LayerController.
        random_forward): a random raster, top-n_to_keep sparsified, then
        materialized exactly as parallel.py materializes its learned forces
        (abs, minus the mean, relu, sparsify). Two differences, both about
        level: it draws up to the max of the rendered events (parallel.py
        uses its raw force parameter, which doesn't exist here), and it
        doesn't square the draw (parallel.py does, which put its random
        events ~100x below the learned forces) -- so the random events hit
        about as hard as the learned events' peaks, and the `random` audio
        drives the instrument in the same regime (saturation, FM) training
        does. Each kept event's amplitude is then scaled by a random
        factor in RANDOM_EVENT_AMPLITUDE (the top few of ~4k uniform draws
        are otherwise all ~the max), so the hits vary in strength from
        softer to as hard as the learned peaks. n_to_keep: random 4-16
        events when None
        """
        n_to_keep = n_to_keep or randint(4, 16)
        scale = self.materialize_forces().max().item()
        f = torch.zeros(1, self.n_nodes, self.n_frames, device=self.leaves.device).uniform_(0, scale)
        f = sparsify(f, n_to_keep=n_to_keep)
        f = P.LayerController.materialize_forces(self, f, n_to_keep=n_to_keep)
        f = f * torch.zeros_like(f).uniform_(*RANDOM_EVENT_AMPLITUDE)
        return self.forward(sum_output=sum_output, forces=f)

    @property
    def total_params(self):
        return super().total_params \
            + self.leaves.numel() + sum(s.numel() for s in self.shifts)


def positions_image(per_level: List[torch.Tensor], n_frames: int) -> torch.Tensor:
    """
    (n_levels, n_frames): for each level, how many of its nodes start in
    each frame, relative to that level's busiest frame
    """
    rows = []
    for p in per_level:
        frames = torch.floor(p * n_frames).long()
        frames = frames[(frames >= 0) & (frames < n_frames)]
        row = torch.bincount(frames, minlength=n_frames).float()
        rows.append(row / (row.max() + 1e-12))
    return torch.stack(rows)


def overfit_tree(
        n_nodes: int,
        n_samples: int,
        n_layers: int,
        branching: int,
        n_levels: int,
        shift_decay: float,
        strike_width: float = STRIKE_WIDTH,
        share_html: bool = False,
        share_bucket: Union[str, None] = P.SHARE_S3_BUCKET):

    controller = TreeController(
        n_layers=n_layers,
        n_nodes=n_nodes,
        n_samples=n_samples,
        control_rate=CONTROL_RATE,
        branching=branching,
        n_levels=n_levels,
        shift_decay=shift_decay,
        strike_width=strike_width,
    ).to(device)

    print(
        f'{controller.n_leaves} events ({n_levels} levels x branching {branching}), '
        f'each a vector of {n_nodes} forces, struck at audio rate (gaussian std {strike_width} samples); '
        f'excitation {P.FIXED_EXCITATION or "learned"}; blur {BLUR}')

    share_uploader = P.ShareUploader(share_bucket) if share_bucket else None

    def logger_factory(collection):
        # (no name may be a prefix of another, including overfit_model's
        # 'target' and 'recon')
        frce, dmod, tmod, pos, lvs = conjure.loggers(
            ['forces', 'dampmod', 'tensionmod', 'positions', 'leaves'],
            SupportedContentType.Spectrogram.value,
            lambda x: x.data.cpu().numpy()[0],
            collection,
            NumpySerializer(),
            NumpyDeserializer())

        rnd, = conjure.loggers(
            ['random'],
            SupportedContentType.Audio.value,
            encode_audio,
            collection,
            IdentitySerializer(),
            IdentityDeserializer())

        return [frce, dmod, tmod, pos, lvs, rnd]

    def training_loop_hook(
            iteration: int,
            loggers: List[conjure.Conjure],
            model: TreeController,
            optim: Optimizer,
            target: torch.Tensor):

        frce_logger, dmod_logger, tmod_logger, pos_logger, leaves_logger, rnd_logger = loggers

        with torch.no_grad():
            rnd, _ = model.random_forward()
            rnd_logger(max_norm(rnd))

            # audio-rate forces, shown as each frame's peak: (1, n_nodes, n_frames)
            f = model.materialize_forces()
            f = f.abs().reshape(1, model.n_nodes, model.n_frames, -1).amax(-1)
            frce_logger(f / (f.max() + 1e-12))

            dmod_logger(P.signed_control_image(model.materialize_damping_mod()))
            tmod_logger(P.signed_control_image(model.materialize_tension_mod()))

            per_level = model.tree_positions()
            pos_logger(positions_image(per_level, model.n_frames)[None])

            # the leaf vectors, in tree order: (1, n_nodes, n_leaves)
            lv = torch.relu(model.leaves).T[None]
            leaves_logger(lv / (lv.max() + 1e-12))

            leaves = per_level[-1]
            audible = ((leaves >= 0) & (leaves < 1)).float().mean()
            alive = (model.leaves > 0).float().mean()
            print(
                f'leaf onsets: spread {leaves.std().item():.3f}, audible {audible.item():.2f}; '
                f'leaf cells alive {alive.item():.2f}, force max {f.max().item():.3g}')

        if iteration > 0 and iteration % P.SHARE_EXPORT_EVERY == 0:
            try:
                state = P.encode_share_state_bytes(model)
                query = P.share_fragment(state)
                print(f'[share] iteration {iteration}: {query}')
                uri = share_uploader(state) if share_uploader else None
                if uri:
                    uri_query = f'?uri={quote(uri, safe="")}'
                    print(f'[share] iteration {iteration}: uploaded to {uri}, link: {P.SHARE_HTML_DEFAULT_BASE_URL}{uri_query}')
                P._copy_to_clipboard(uri_query if uri else query)
                if share_html:
                    P._write_share_html(query, iteration, uri)
            except Exception as e:
                print(f'[share] failed to export share link at iteration {iteration}: {e}')

    def model_eval(model: TreeController, _, target: torch.Tensor):
        recon, _ = model.forward()
        levels = blur_level_losses(target, recon)
        print(f'blur levels: fine {levels[0].item():.3f} coarse {levels[-1].item():.3f}')
        return recon, levels.mean()

    overfit_model(
        n_samples=n_samples,
        model=controller,
        loss_func=blur_loss,
        model_eval=model_eval,
        collection_name='parallel_cont',
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        web_components_version=P.WEB_COMPONENTS_VERSION,
        learning_rate=P.LEARNING_RATE,
        port=PORT)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--branching', type=int, default=BRANCHING)
    parser.add_argument(
        '--n-levels', type=int, default=N_LEVELS,
        help='tree depth; there are branching ** n_levels events')
    parser.add_argument(
        '--shift-decay', type=float, default=SHIFT_DECAY,
        help="level l's shift range (relative to its parent), l >= 2: +- decay ** (l - 1) of the segment")
    parser.add_argument(
        '--blur', choices=['both', 'time', 'freq', 'none'], default=BLUR,
        help='which axes the loss levels blur')
    parser.add_argument(
        '--mass-preserving', action=BooleanOptionalAction, default=MASS_PRESERVING,
        help='rescale each blurred level to the unblurred total (undo edge leakage)')
    # passed through to parallel.py's globals, as in its own CLI
    parser.add_argument('--no-reverb', action='store_true')
    parser.add_argument('--integrator', choices=['control_rate', 'sample_rate'], default=P.INTEGRATOR)
    parser.add_argument(
        '--excitation', choices=[*P.EXCITATIONS, 'learned'], default=EXCITATION,
        help="pin parallel.py's excitation, or 'learned' for its learned mix "
             '(whose positions get unreliable gradients, see the module docstring)')
    parser.add_argument(
        '--strike-width', type=float, default=STRIKE_WIDTH,
        help="each event's strike: a unit-area gaussian pulse of this std, in samples (0: an impulse)")
    parser.add_argument('--share-html', action='store_true')
    parser.add_argument('--share-bucket', default=P.SHARE_S3_BUCKET)
    args = parser.parse_args()

    if args.branching < 1 or args.n_levels < 1:
        parser.error('--branching and --n-levels must be >= 1')

    P.USE_REVERB = not args.no_reverb
    P.INTEGRATOR = args.integrator
    P.FIXED_EXCITATION = None if args.excitation == 'learned' else args.excitation
    if P.INTEGRATOR != 'sample_rate':
        parser.error('the audio-rate event drive needs --integrator sample_rate')

    BLUR = args.blur
    MASS_PRESERVING = args.mass_preserving

    overfit_tree(
        n_nodes=P.N_NODES,
        n_samples=N_SAMPLES,
        n_layers=N_LAYERS,
        branching=args.branching,
        n_levels=args.n_levels,
        shift_decay=args.shift_decay,
        strike_width=args.strike_width,
        share_html=args.share_html,
        share_bucket=args.share_bucket or None)
