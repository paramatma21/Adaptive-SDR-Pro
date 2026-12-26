# Phase 8.7 — automatic modulation recognition (AMR)

The baseline uses a nonlinear Extra Trees classifier with 52 fixed-order
receiver-observable statistics: normalized amplitude distribution, higher
moments/cumulants, phase harmonics, phase-difference statistics, spectral
shape and normalized correlation. It trains separate models for two
observation domains. No decoded frame header, transmitter setting, true
SNR, channel label, seed or group ID is a feature.

## Two observation domains

* OFDM: all 10 Phase 7 integrated modes (BPSK, QPSK, 8PSK, and
  16/32/64/128/256/512/1024-QAM). Transmit a real Phase 7 training sequence
  and eight OFDM data blocks using random symbols through the simulated
  channel. The receiver acquires and corrects CFO, estimates the channel
  using public training, equalizes data with received pilots, and provides
  a fixed 480-symbol window. It does not decode or inspect any header.
  Acquisition failures are recorded, not silently removed from end-to-end
  evaluation. Raw OFDM time-domain samples cannot be passed to this
  equalized-symbol model.
* Single carrier: 27 signal presets, including the integrated constellation
  orders, 16/32/64PSK, 2048/4096QAM, OOK, 4/8ASK, FSK, GFSK, MSK, GMSK,
  OQPSK, AM, FM, PM, and SSB. The generator reuses Phase 4 modems, known
  RRC pulse-shaping for linear modulation, the existing continuous-phase
  FSK and rectangular OQPSK reference modulators, and randomized common
  multitone analog messages. Fixed 1024-IQ-sample windows at 4 MS/s and
  4 samples/symbol for digital waveforms, with randomized phase/gain,
  starting sample and carrier offset. This is a preset waveform task:
  pulse shape, symbol rate, analog message distribution and modulation
  index are part of the reference conditions. General unknown
  waveforms and arbitrary rates are not verified.

2ASK/BPSK and 4QAM/QPSK are equivalent up to constellation conventions,
and statistically uniform differential PSK cannot be uniquely distinguished
from ordinary PSK without side information. They are not duplicate
classifier labels. SSB uses a single label for both sidebands. This does
not remove any existing modulation implementation.

## Training and measurement

All candidate waveforms for a group share the preassigned train, validation
or test partition, channel realization and nuisance settings, while random
payloads are independent by modulation. Train on acquired training samples
only, evaluate validation/test separately, and report rejected counts,
conditional accuracy and end-to-end correct fraction (including rejects).
Scores are uncalibrated. The baseline uses 64 Extra Trees with max depth
14 and minimum leaf size 2, fixed configuration, no test-driven tuning.
Reports include confusion matrix, per-class metrics and test SNR breakdown.

Smoke benchmark on 96 independent groups: AWGN/multipath/CFO/interference,
10, 25, 40 dB; 8 repetitions/condition, seed 42 (NumPy 2.3.5, sklearn 1.8.0):

| Domain | Trials | Test trials | Test coverage | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| OFDM | 960 | 180 | 100% | 71.1% | 0.713 |
| Single carrier | 2592 | 486 | 100% | 65.6% | 0.653 |

Both training accuracies were 100%, showing a substantial generalization
gap. Confusable high-order constellations and channel impairments need
more diverse training and more powerful models. Acquisition coverage
drops at low SNR. These are simulation results, not RF claims.

## Run

From the clean repository root with PYTHONPATH=src in asdr-ai:

    python -m adaptive_sdr.intelligence.modulation_recognition --output results/runs/amr_ofdm --domain ofdm --scenarios awgn multipath cfo interference --snr-db 10 25 40 --repeats 8
    python -m adaptive_sdr.intelligence.modulation_recognition --output results/runs/amr_single --domain single_carrier --scenarios awgn multipath cfo interference --snr-db 10 25 40 --repeats 8

Default full sweeps use all eight channel presets, eleven SNR points
(-5 to 45 dB) and 20 group repetitions. Select supported labels with
--modulations. The output contains observations.csv, model.joblib and
report.json, with source commit, versions, feature/class order and hashes.
Joblib artifacts must only be loaded when locally generated and trusted;
do not load downloaded or untrusted serialized models. The model's
domain and feature schema must match inference. Generated runs under
results/runs/ are ignored by Git. No new dependency, SDR activation,
or changes to the working Phase 7 transceiver are required.
