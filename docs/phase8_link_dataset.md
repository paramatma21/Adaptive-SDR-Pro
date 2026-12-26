# Phase 8.2 — synthetic packet-level dataset

This module reuses the Phase 7 OFDM transmitter, channel simulator and
channel-aware receiver. It is a CPU-first reference pipeline, with optional
CUDA FFT backend. It never activates a USRP. Each CSV row is one transmitted
packet under one candidate modulation/FEC pair, with an exact-payload/CRC
success label, packet error indicator, native code rate, transmitted sample
count, idealized frame airtime goodput and host processing time.

## Scope and reproducibility

- Default sweep: 10 integrated payload modulations × 9 integrated FEC families
  × 8 scenarios × 11 SNR points (-5 to 45 dB in 5 dB steps) × 10 independent
  realizations × one payload length (32 bytes) = 79,200 packet trials.
  The standalone Phase 4 constellation dataset remains available for additional
  modulation orders, including 4096-QAM. The integrated frame format currently
  supports up to 1024-QAM.
- Scenarios: AWGN, multipath, Rayleigh, Rician, CFO, Doppler, narrowband
  interference and combined impairments. These are configurable selection
  presets, not exhaustive models or hardware measurements.
- All candidates within a group share the payload and channel seeds/settings;
  frame lengths and consequently realized noise arrays can differ across modes.
  Each group is deterministically assigned to train/validation/test using a
  hash (~70/15/15). Group membership is stable across profile subset/order
  changes. For small sweeps, a split may be empty; use sufficiently many
  independent groups before training. Never randomly split individual rows.
- Simulation labels, seed, payload hash, profile identifiers, complete channel
  parameters and realized native rate are saved. The manifest contains
  configuration, source commit, Python/NumPy versions, row/split counts and
  CSV SHA-256. It is generated only after the full sweep succeeds.
- Use group_from_row and waveforms to regenerate synthetic IQ and reference
  payload from any row; keep software versions fixed for numerical replay.
  No large IQ arrays are kept in memory across trials. Output is streamed.
- Processing time depends on the host. Goodput excludes MAC overhead,
  retransmissions and actual hardware delays. A one-packet error is not an
  aggregate PER estimate; aggregate independent groups for estimates.
- Nominal SNR, channel parameters and simulator-oracle noise variance are
  ground truth, not available receiver-side features. Do not train a
  deployment model on oracle settings, IDs, split, seeds, payload hash or
  outcome fields. Phase 8.3 onward will derive observable features.
  Modulation-dependent payload IQ describes that candidate only: for ACM
  compare candidates using a common pre-decision observation, not a future
  candidate's outcome or candidate-specific received IQ.

## Run (from repository root with the SDR environment)

Set PYTHONPATH=src, then run a smoke sweep:

    python -m adaptive_sdr.intelligence.link_dataset --output datasets/raw/phase8_smoke.csv --scenarios awgn --snr-db 0 45 --repeats 1 --payload-bytes 8

This produces 180 rows (two groups). For the 79,200-row default sweep:

    python -m adaptive_sdr.intelligence.link_dataset --output datasets/raw/phase8_reference.csv

The sweep may take substantial time. The CLI prints progress every 100
trials, checks source files are clean, and refuses to overwrite existing
outputs. Use unique output names or change sweep settings as needed. Generated
datasets in datasets/raw/ are ignored by Git. No data, model weights or new
dependencies are committed in this milestone.
