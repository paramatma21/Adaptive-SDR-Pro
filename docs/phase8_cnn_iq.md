# Phase 8.13 — CNN-based IQ signal intelligence

Train supervised automatic modulation recognition (AMR) networks on the
same reference waveforms and independent group partitions as Phase 8.7.
The CNN does not choose ACM profiles or replace the existing receiver.
It estimates the modulation class from the observation alone.

## Observation domains

* OFDM: 480 receiver-acquired, equalized data symbols, ten supported
  Phase 7 constellation classes. These are not raw OFDM time-domain IQ.
  Acquisition failures remain explicit rejections in the report.
* Single carrier: 1,024 raw IQ samples from all 27 Phase 8.7 signal
  presets (linear/digital, continuous-phase, and analog). The simulator
  uses the existing fixed waveform settings and random payload/message,
  channel realization, offset, gain and phase. Equivalent waveform
  labels are not duplicated. Arbitrary unknown rates and waveform
  families are not validated.

Each window is normalized to unit complex RMS and split into I and Q
channels. No SNR, modulation label, decoded header, scenario, group ID or
split is supplied to the predictor. Models are separate by domain.

## CNN architecture and training

Three valid Conv1d layers, respectively 16, 32 and 48 filters of widths
9, 7 and 5, stride 2 and ReLU. Concatenate global average and maximum
pooling across time and map to class logits with a dense layer. Softmax
scores are uncalibrated. Train in asdr-ai (PyTorch CPU or CUDA) using
group-weighted cross-entropy and AdamW: 40 epochs, learning rate 0.001,
eight groups per mini-batch and seed 42. Each acquired training group
has total weight one. Shuffle independent groups within the training
partition only; no validation/test tuning. Explicit CUDA selection
fails if CUDA is unavailable. CPU and GPU results may differ.

The portable JSON contains numeric weights, biases, class order,
domain, normalization and architecture; it is read with NumPy alone,
without importing PyTorch or executing serialized code. Reloaded logits
are checked for finite output and valid architecture; training checks
native/portable logit parity. Inference accepts only the declared fixed
window and domain; invalid/zero energy input is rejected.

## Evaluation and data

Re-fit the Phase 8.7 Extra Trees statistical classifier from exactly
the same acquired observations and training split. Report conditional
accuracy, coverage, end-to-end correct rate including acquisition
failures, macro F1, balanced accuracy, confusion matrices,
per-class metrics, and test SNR breakdowns for both methods.
Report model and dataset hashes and source commit. The generated NPZ
contains aligned complex64 IQ windows, acquisition mask, group IDs,
splits, modulation labels, nominal SNR, scenario and domain. Acquisition
failures have zero placeholders and a false mask, not usable IQ.
Open using numpy.load(..., allow_pickle=False). The NPZ permits later
sequence-model experiments without regenerating the observations.

Run separately per domain in asdr-ai, e.g.:

    python -m adaptive_sdr.intelligence.cnn_iq --output results/runs/cnn_ofdm --domain ofdm --scenarios awgn multipath cfo interference --snr-db 10 25 40 --repeats 20 --device cuda
    python -m adaptive_sdr.intelligence.cnn_iq --output results/runs/cnn_single --domain single_carrier --scenarios awgn multipath cfo interference --snr-db 10 25 40 --repeats 20 --device cuda

Outputs are model.json, iq_observations.npz, decisions.csv, report.json
in a new ignored results/runs directory. No new dependency installs
on the user's laptop and no changes to Phase 7 modem/USRP operation.
No accuracy target is assumed satisfied by successful execution:
compare measured held-out metrics before any deployment. Simulated
recognition is not proof of over-the-air recognition.

## Local CPU smoke benchmark

Eight epochs (shortened from the 40-epoch user run), 96 independent
groups: four scenarios, 10/25/40 dB, eight repetitions, seed 42.
All classes included; both domains had 100% test acquisition coverage.

| Domain | Observations | Test rows | CNN accuracy | Extra Trees accuracy |
|---|---:|---:|---:|---:|
| OFDM | 960 | 180 | 27.8% | 71.1% |
| Single carrier | 2592 | 486 | 29.8% | 65.6% |

The shortened CNN training run underperformed the feature baseline.
It verifies the training, export, inference, and evaluation paths,
not model superiority. The full 40-epoch CUDA runs on the user's
machine and later calibration/generalization work are necessary.
