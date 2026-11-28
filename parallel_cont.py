"""
"parallel continuous": `parallel.py`'s overfit_direct path (a bank of
directly-optimized damped-harmonic-oscillator layers fit to one real clip),
but the force control signal is no longer a directly-optimized raster
(LayerController.forces, abs/relu/top-k sparsified). Instead it is *rendered*
from a small set of learned, positioned gesture "atoms":

  * each atom is a (n_nodes, gesture_frames) patch -- it spans every node of
    the control plane, but only GESTURE_FRACTION (1/8 by default) of its
    duration -- passed through a relu, so cells training pushes negative
    are exactly zero.
  * each atom is placed by a coarse distribution over n_coarse evenly
    spaced start positions, COARSE_STEP_SAMPLES apart (by default one
    512-sample control frame, matching parallel.py's raster -- independent
    of the gesture's length), followed by a fine shift of up to +/- one
    coarse step, so the fine move can always reach (and overlap) the
    neighbouring coarse positions rather than saturating at a bin edge.
    The positions start front_pad (~gesture_frames) frames *before* the
    segment: atoms are rendered whole on a front-padded plane, then
    truncated, so the start of the segment can be reached by any part of an
    atom, not just its head -- as the end of the segment already could.
    The fine shift is a linear-interpolation fractional delay: a shift of
    i + a frames (integer i, 0 <= a < 1) is (1 - a) * (atom delayed i) +
    a * (atom delayed i + 1) -- a cross-fade between neighbouring frames,
    local, exactly mass-preserving and never negative. (A band-limited
    fft_shift was tried first: on a hard-edged atom a half-frame shift rang
    across the whole plane, and the relu'd ripple added ~6% force and moved
    the atom's centre ~1 frame the wrong way.)
  * placed atoms are summed and relu'd once more (only trims float error:
    every term above is already non-negative).

Coarse and fine placement happen in one frequency-domain product:
rfft(atom) * rfft(coarse weights as an impulse train) * ((1 - a) * ramp(i)
+ a * ramp(i + 1)), ramp(d) being the phase ramp of an exact d-frame delay,
on a buffer 2x the plane's length so nothing wraps around.

The coarse distribution (--coarse, see COARSE_MODE):
  'sparsemax' (default) -- sparsemax(logits / tau), tau annealed
      geometrically from TAU_START to TAU_END over ANNEAL_ITERS. Dense
      (~uniform) at the start, so every position gets gradient, and
      contracting to an exact one-hot by the end -- no auxiliary loss to
      balance, no sampling noise, and the force plane it renders really is
      sparse (no 1e-4 "ghost" copies at every other position, which the DHO
      would still integrate and ring with).
  'gumbel' -- straight-through Gumbel-softmax under the same tau schedule:
      always one hard position in the forward pass, soft gradient.
  'softmax' -- softmax(logits / tau) plus ENTROPY_COEFF * the mean entropy
      of the distributions as a confidence loss.

Everything downstream of the force plane -- the layers, damp_mod/
tension_mod (still rasters, as in parallel.py), reverb, the share export --
is parallel.py's own code, imported rather than copied, so it can't drift.
The loss starts as a plain MAE between mel spectrograms (mel_loss).

--prefix-loss adds nested dropout (Rippel et al. 2014) over the atoms: each
step also renders only atoms 0..k-1, k random (PREFIX_DIST), and adds that
prefix's mel_loss to the full render's. Atom 0 is in every prefix, atom 1 in
all but k=1, ..., so the index becomes an importance order -- atom 0 explains
the most it can alone, atom 1 the most of what's left, and so on -- a soft
analogue of matching pursuit's greedy order. Each prefix is a full re-run of
the (stateful) instrument driven by just those atoms, so nothing ever has to
be subtracted. The damp_mod/tension_mod rasters stay on in every prefix.
"""
import math
from argparse import ArgumentParser
from random import randint
from typing import List, Union
from urllib.parse import quote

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


# the fraction of the control plane's duration each gesture atom spans (it
# always spans every node)
GESTURE_FRACTION = 1 / 8
N_ATOMS = 64
# coarse placement resolution, in samples: a whole number of control frames
# (512 at CONTROL_RATE = 512 -> a position every frame, 256 positions over
# 2 ** 17 samples)
COARSE_STEP_SAMPLES = 512

COARSE_MODES = ('sparsemax', 'gumbel', 'softmax')
COARSE_MODE = 'sparsemax'

# temperature schedule for the coarse distribution: geometric, from
# TAU_START at iteration 0 to TAU_END at ANNEAL_ITERS, then held there.
# The logits start within 0.25 / n_coarse of each other (see
# GestureController's coarse_logits init), so at TAU_START = 1 sparsemax is
# ~uniform over every position; by TAU_END = 0.01 logit gaps of ~0.01 decide
# the support, and Adam at 1e-3 opens gaps of ~0.1 within a few hundred steps
TAU_START = 1.
TAU_END = 0.01
ANNEAL_ITERS = 3000

# 'softmax' mode only: weight on the mean (nats) entropy of the coarse
# distributions, against mel_loss's mean absolute error
ENTROPY_COEFF = 1e-3

# optional L1 on the (relu'd) atoms, to push them toward sparser patches; 0
# leaves the relu as the only sparsifier
ATOM_SPARSITY_COEFF = 0.

# see the module docstring.  PREFIX_DIST: 'uniform' over k in 1..n_atoms,
# or 'geometric' (P(k) ~ (1 - PREFIX_GEOMETRIC_P) ** (k - 1), truncated at
# n_atoms), which leans on the first few atoms, closer to strict greedy
PREFIX_LOSS = False
PREFIX_DISTS = ('uniform', 'geometric')
PREFIX_DIST = 'uniform'
PREFIX_GEOMETRIC_P = 0.25

# random_forward: the range of the random factor each random event's
# amplitude is scaled by (1 = the learned gestures' peak force).  The floor
# keeps every event audible
RANDOM_EVENT_AMPLITUDE = (0.1, 1.0)

# mel_loss
N_MELS = 128
MEL_WINDOW = 2048
MEL_STEP = 256
SAMPLERATE = 22050

CONTROL_RATE = 512
N_SAMPLES = 2 ** 17
N_LAYERS = 2
PORT = 9997


def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Martins & Astudillo (2016): the Euclidean projection of `z` onto the
    probability simplex -- like softmax, but exactly zero outside a support
    set, and piecewise linear (so its Jacobian is zero on a vertex: a
    one-hot distribution no longer moves)
    """
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    cumsum = torch.cumsum(z_sorted, dim=dim)
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.dim()
    shape[dim] = -1
    k = k.view(shape)
    support = (1 + k * z_sorted) > cumsum
    k_z = support.sum(dim=dim, keepdim=True)
    threshold = (torch.gather(cumsum, dim, k_z - 1) - 1) / k_z.to(z.dtype)
    return torch.clamp(z - threshold, min=0)


def coarse_distribution(logits: torch.Tensor, tau: float, mode: str) -> torch.Tensor:
    if mode == 'sparsemax':
        return sparsemax(logits / tau, dim=-1)
    if mode == 'gumbel':
        return F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
    if mode == 'softmax':
        return torch.softmax(logits / tau, dim=-1)
    raise ValueError(f'unknown coarse mode {mode}')


def entropy(p: torch.Tensor) -> torch.Tensor:
    """mean entropy (nats) of the distributions along the last axis"""
    return -(p * torch.log(p + 1e-12)).sum(dim=-1).mean()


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
    spec = P.stft(x, MEL_WINDOW, MEL_STEP, pad=True)
    return spec @ _MEL_FB


def mel_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.abs(mel_spectrogram(a) - mel_spectrogram(b)).mean()


class GestureController(P.LayerController):
    """
    P.LayerController, with its directly-optimized force raster replaced by
    N_ATOMS positioned gesture atoms (see the module docstring)
    """

    def __init__(
            self,
            n_layers: int,
            n_nodes: int,
            n_samples: int,
            control_rate: int,
            n_atoms: int = N_ATOMS,
            gesture_fraction: float = GESTURE_FRACTION,
            coarse_step_samples: int = COARSE_STEP_SAMPLES,
            coarse_mode: str = COARSE_MODE):

        super().__init__(
            n_layers=n_layers,
            n_nodes=n_nodes,
            n_samples=n_samples,
            control_rate=control_rate)

        # the raster this class replaces
        del self.forces

        n = self.n_frames
        self.n_atoms = n_atoms
        self.gesture_frames = max(1, int(round(n * gesture_fraction)))
        assert coarse_step_samples % control_rate == 0 and coarse_step_samples >= control_rate, \
            f'the coarse step ({coarse_step_samples}) must be a whole number of {control_rate}-sample control frames'
        # in control frames
        self.coarse_step = coarse_step_samples // control_rate
        # front padding, in frames: coarse positions start this far before
        # the segment, so an atom can begin before it and be heard only from
        # its tail on (rendered whole, then truncated). Rounded up to a whole
        # number of coarse steps so frame 0 stays on the grid
        self.front_pad = math.ceil((self.gesture_frames - 1) / self.coarse_step) * self.coarse_step
        # starts at -front_pad, -front_pad + step, ..., up to < n
        self.n_coarse = (self.front_pad + n) // self.coarse_step
        # the render buffer: 2x the padded plane, so a fine shift past
        # either end (or an atom running off the end) never wraps into it
        self.buffer_frames = 2 * (self.front_pad + n)
        self.coarse_mode = coarse_mode
        self.tau = TAU_START

        # mostly positive at init (~75% of cells alive), so the relu has
        # something to carve away rather than starting half dead; ~the level
        # of parallel.py's materialized forces once blended over positions
        self.atoms = nn.Parameter(torch.zeros(
            n_atoms, n_nodes, self.gesture_frames).uniform_(-0.005, 0.015))
        # spread well inside sparsemax's 1 / n_coarse support margin, so at
        # TAU_START = 1 every position starts in the support (~uniform)
        spread = 0.25 / self.n_coarse
        self.coarse_logits = nn.Parameter(torch.zeros(
            n_atoms, self.n_coarse).uniform_(-spread, spread))
        # in units of coarse_step (fine shift = coarse_step * tanh(.))
        self.fine = nn.Parameter(torch.zeros(n_atoms).uniform_(-0.01, 0.01))

        # (n_coarse, buffer_frames): row k is an impulse at coarse position k,
        # i.e. segment frame k * coarse_step - front_pad
        placement = torch.zeros(self.n_coarse, self.buffer_frames)
        placement[torch.arange(self.n_coarse), torch.arange(self.n_coarse) * self.coarse_step] = 1
        self.register_buffer('placement', placement)
        self.register_buffer('freqs', torch.fft.rfftfreq(self.buffer_frames))

    def coarse(self) -> torch.Tensor:
        """(n_atoms, n_coarse) placement weights"""
        return coarse_distribution(self.coarse_logits, self.tau, self.coarse_mode)

    def fine_shift(self) -> torch.Tensor:
        """(n_atoms,) fine shift, in control frames"""
        return self.coarse_step * torch.tanh(self.fine)

    def render(
            self,
            coarse: torch.Tensor,
            fine_shift: torch.Tensor,
            n_active: int = None) -> torch.Tensor:
        """
        coarse: (n_atoms, n_coarse) weights, fine_shift: (n_atoms,) frames
        -> (1, n_nodes, n_frames) forces.  n_active: only atoms
        0..n_active-1 are rendered (the prefix loss)
        """
        n = self.n_frames
        atoms = torch.relu(self.atoms)
        if n_active is not None:
            coarse = coarse[:n_active]
            fine_shift = fine_shift[:n_active]
            atoms = atoms[:n_active]
        atoms = F.pad(atoms, (0, self.buffer_frames - self.gesture_frames))
        train = coarse @ self.placement

        # linear-interpolation fractional delay: a cross-fade of the exact
        # integer delays either side of fine_shift (gradient through `a`)
        whole = torch.floor(fine_shift).detach()
        a = (fine_shift - whole)[:, None]
        w = -2j * math.pi * self.freqs[None, :]
        phase = (1 - a) * torch.exp(w * whole[:, None]) + a * torch.exp(w * (whole[:, None] + 1))
        spec = torch.fft.rfft(atoms, dim=-1) \
            * (torch.fft.rfft(train, dim=-1) * phase)[:, None, :]
        placed = torch.fft.irfft(spec, n=self.buffer_frames, dim=-1)
        # truncate to the segment
        placed = placed[..., self.front_pad:self.front_pad + n]

        return torch.relu(placed.sum(dim=0, keepdim=True))

    def materialize_forces(
            self,
            forces: torch.Tensor = None,
            do_upsample: bool = True,
            n_to_keep: int = None) -> torch.Tensor:
        """
        the rendered gestures, or `forces` as-is when given (it is already
        a force plane, see random_forward). Same signature as the parent's,
        so P.encode_share_state_bytes keeps working.
        """
        if forces is not None:
            return forces
        return self.render(self.coarse(), self.fine_shift())

    def forward(
            self,
            sum_output: bool = True,
            forces: torch.Tensor = None,
            n_to_keep: int = None):
        if forces is None:
            forces = self.materialize_forces()
        return super().forward(sum_output=sum_output, forces=forces)

    def random_forward(self, sum_output: bool = True, n_to_keep: int = None):
        """
        parallel.py's own random control signal (LayerController.
        random_forward): a random raster, top-n_to_keep sparsified, then
        materialized exactly as parallel.py materializes its learned forces
        (abs, minus the mean, relu, sparsify). Two differences, both about
        level: it draws up to the max of the rendered gestures (parallel.py
        uses its raw force parameter, which doesn't exist here), and it
        doesn't square the draw (parallel.py does, which put its random
        events ~100x below the learned forces) -- so the random events hit
        about as hard as the learned gestures' peaks, and the `random` audio
        drives the instrument in the same regime (saturation, FM) training
        does. Each kept event's amplitude is then scaled by a random
        factor in RANDOM_EVENT_AMPLITUDE (the top few of ~4k uniform draws
        are otherwise all ~the max), so the hits vary in strength from
        softer to as hard as the learned peaks. n_to_keep: random 4-16
        events when None
        """
        n_to_keep = n_to_keep or randint(4, 16)
        scale = self.materialize_forces().max().item()
        f = torch.zeros(1, self.n_nodes, self.n_frames, device=self.atoms.device).uniform_(0, scale)
        f = sparsify(f, n_to_keep=n_to_keep)
        f = P.LayerController.materialize_forces(self, f, n_to_keep=n_to_keep)
        f = f * torch.zeros_like(f).uniform_(*RANDOM_EVENT_AMPLITUDE)
        return self.forward(sum_output=sum_output, forces=f)

    @property
    def total_params(self):
        return super().total_params \
            + self.atoms.numel() + self.coarse_logits.numel() + self.fine.numel()


def sample_prefix_length(n_atoms: int) -> int:
    if PREFIX_DIST == 'uniform':
        return randint(1, n_atoms)
    if PREFIX_DIST == 'geometric':
        k = torch.arange(n_atoms, dtype=torch.float32)
        probs = (1 - PREFIX_GEOMETRIC_P) ** k
        return int(torch.multinomial(probs / probs.sum(), 1).item()) + 1
    raise ValueError(f'unknown prefix distribution {PREFIX_DIST}')


def tau_at(iteration: int) -> float:
    t = min(1., iteration / max(1, ANNEAL_ITERS))
    return TAU_START * (TAU_END / TAU_START) ** t


def overfit_cont(
        n_nodes: int,
        n_samples: int,
        n_layers: int,
        n_atoms: int,
        gesture_fraction: float,
        coarse_step_samples: int,
        coarse_mode: str,
        share_html: bool = False,
        share_bucket: Union[str, None] = P.SHARE_S3_BUCKET):

    controller = GestureController(
        n_layers=n_layers,
        n_nodes=n_nodes,
        n_samples=n_samples,
        control_rate=CONTROL_RATE,
        n_atoms=n_atoms,
        gesture_fraction=gesture_fraction,
        coarse_step_samples=coarse_step_samples,
        coarse_mode=coarse_mode,
    ).to(device)

    print(
        f'{n_atoms} atoms of {n_nodes} x {controller.gesture_frames} frames, '
        f'{controller.n_coarse} coarse positions every {controller.coarse_step} frames '
        f'(from frame {-controller.front_pad}), '
        f'coarse={coarse_mode}')

    share_uploader = P.ShareUploader(share_bucket) if share_bucket else None

    def logger_factory(collection):
        frce, dmod, tmod, crse, atms = conjure.loggers(
            ['forces', 'dampmod', 'tensionmod', 'coarse', 'atoms'],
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

        # the last prefix (atoms 0..k-1) the prefix loss rendered
        pre, = conjure.loggers(
            ['prefix'],
            SupportedContentType.Audio.value,
            encode_audio,
            collection,
            IdentitySerializer(),
            IdentityDeserializer())

        return [frce, dmod, tmod, crse, atms, rnd, pre]

    # (k, prefix recon) from the latest model_eval, for the hook to log
    last_prefix = None

    def training_loop_hook(
            iteration: int,
            loggers: List[conjure.Conjure],
            model: GestureController,
            optim: Optimizer,
            target: torch.Tensor):

        frce_logger, dmod_logger, tmod_logger, coarse_logger, atoms_logger, rnd_logger, prefix_logger = loggers

        if last_prefix is not None:
            prefix_logger(max_norm(last_prefix[1].detach()))

        # the schedule for the *next* iteration
        model.tau = tau_at(iteration + 1)

        with torch.no_grad():
            rnd, _ = model.random_forward()
            rnd_logger(max_norm(rnd))

            f = model.materialize_forces()
            frce_logger(f / (f.max() + 1e-12))

            dmod_logger(P.signed_control_image(model.materialize_damping_mod()))
            tmod_logger(P.signed_control_image(model.materialize_tension_mod()))

            # (1, n_atoms, n_coarse), one row per atom
            c = model.coarse()
            coarse_logger(c[None])

            # every atom side by side along time: (1, n_nodes, n_atoms * gesture_frames)
            a = torch.relu(model.atoms)
            a = a.permute(1, 0, 2).reshape(1, model.n_nodes, -1)
            atoms_logger(a / (a.max() + 1e-12))

            support = (c > 0).sum(dim=-1).float()
            alive = (model.atoms > 0).float().mean()
            print(
                f'tau {model.tau:.4g}, coarse support mean {support.mean().item():.2f} '
                f'max {int(support.max().item())}, entropy {entropy(c).item():.3f}, '
                f'atoms alive {alive.item():.2f}, force max {f.max().item():.3g}')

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

    def model_eval(model: GestureController, _, target: torch.Tensor):
        nonlocal last_prefix

        coarse, fine = model.coarse(), model.fine_shift()
        recon, _ = model.forward(forces=model.render(coarse, fine))
        loss = mel_loss(target, recon)

        if PREFIX_LOSS:
            k = sample_prefix_length(model.n_atoms)
            prefix, _ = model.forward(forces=model.render(coarse, fine, n_active=k))
            prefix_loss = mel_loss(target, prefix)
            print(f'prefix k={k}: {prefix_loss.item():.4g} (full {loss.item():.4g})')
            loss = loss + prefix_loss
            last_prefix = (k, prefix)

        if model.coarse_mode == 'softmax' and ENTROPY_COEFF > 0:
            loss = loss + entropy(model.coarse()) * ENTROPY_COEFF
        if ATOM_SPARSITY_COEFF > 0:
            loss = loss + torch.relu(model.atoms).mean() * ATOM_SPARSITY_COEFF
        return recon, loss

    overfit_model(
        n_samples=n_samples,
        model=controller,
        loss_func=mel_loss,
        model_eval=model_eval,
        collection_name='parallel_cont',
        logger_factory=logger_factory,
        training_loop_hook=training_loop_hook,
        web_components_version=P.WEB_COMPONENTS_VERSION,
        learning_rate=P.LEARNING_RATE,
        port=PORT)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--n-atoms', type=int, default=N_ATOMS)
    parser.add_argument(
        '--gesture-fraction', type=float, default=GESTURE_FRACTION,
        help="each atom's duration, as a fraction of the control plane's (it always spans every node)")
    parser.add_argument(
        '--coarse-step-samples', type=int, default=COARSE_STEP_SAMPLES,
        help='spacing of the coarse start positions, in samples (a multiple of the control rate)')
    parser.add_argument('--coarse', choices=COARSE_MODES, default=COARSE_MODE)
    parser.add_argument('--tau-start', type=float, default=TAU_START)
    parser.add_argument('--tau-end', type=float, default=TAU_END)
    parser.add_argument('--anneal-iters', type=int, default=ANNEAL_ITERS)
    parser.add_argument('--entropy-coeff', type=float, default=ENTROPY_COEFF)
    parser.add_argument('--atom-sparsity', type=float, default=ATOM_SPARSITY_COEFF)
    parser.add_argument(
        '--prefix-loss', action='store_true',
        help='also score a random prefix of the atoms (nested dropout), see the module docstring')
    parser.add_argument('--prefix-dist', choices=PREFIX_DISTS, default=PREFIX_DIST)
    parser.add_argument('--prefix-geometric-p', type=float, default=PREFIX_GEOMETRIC_P)
    # passed through to parallel.py's globals, as in its own CLI
    parser.add_argument('--no-reverb', action='store_true')
    parser.add_argument('--integrator', choices=['control_rate', 'sample_rate'], default=P.INTEGRATOR)
    parser.add_argument('--excitation', choices=P.EXCITATIONS, default=None)
    parser.add_argument('--share-html', action='store_true')
    parser.add_argument('--share-bucket', default=P.SHARE_S3_BUCKET)
    args = parser.parse_args()

    P.USE_REVERB = not args.no_reverb
    P.INTEGRATOR = args.integrator
    P.FIXED_EXCITATION = args.excitation

    TAU_START = args.tau_start
    TAU_END = args.tau_end
    ANNEAL_ITERS = args.anneal_iters
    ENTROPY_COEFF = args.entropy_coeff
    ATOM_SPARSITY_COEFF = args.atom_sparsity
    PREFIX_LOSS = args.prefix_loss
    PREFIX_DIST = args.prefix_dist
    PREFIX_GEOMETRIC_P = args.prefix_geometric_p

    overfit_cont(
        n_nodes=P.N_NODES,
        n_samples=N_SAMPLES,
        n_layers=N_LAYERS,
        n_atoms=args.n_atoms,
        gesture_fraction=args.gesture_fraction,
        coarse_step_samples=args.coarse_step_samples,
        coarse_mode=args.coarse,
        share_html=args.share_html,
        share_bucket=args.share_bucket or None)
