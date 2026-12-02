#!/usr/bin/env bash
# VAE on MusicNet: spiking loss with settings closest to the torch SpikingModel
# (spiking.py), vs. STFT L1.  Extra args are passed through, e.g. --port 9995
set -euo pipefail
cd "$(dirname "$0")"

.venv/bin/python jax_spiking_loss.py \
  --mode vae \
  --losses spiking stft \
  --population sampled \
  --n-fibers 1 \
  --min-db -60 \
  --max-db -60 \
  --max-rate-hz 22050 \
  --ihc-cutoff-hz 0 \
  --adapt-ms 0 \
  --refractory-ms 0 \
  --relative-ms 0 \
  --population-weight 0 \
  --periodicity spectrum \
  --periodicity-weight 1 \
  --periodicity-window 64 \
  --periodicity-k 8 \
  --bands octave \
  --min-band-size 512 \
  --filterbank fir \
  --n-channels 128 \
  --fir-taps 128 \
  --spacing linear \
  --low-hz 20 \
  --high-hz 11000 \
  "$@"
