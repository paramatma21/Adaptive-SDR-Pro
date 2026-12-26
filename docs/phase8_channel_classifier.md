# Phase 8.6 — supervised wireless channel classification

This module trains a multiclass standardized logistic-regression baseline
for the eight Phase 8.2 scenario presets: AWGN, multipath, Rayleigh,
Rician, CFO, Doppler, narrowband interference and combined impairments.
It is a channel-scenario classifier, not the adaptive modulation controller
or the automatic modulation recognizer.

## Observations and leakage prevention

Use the same Phase 8.3 fixed 416-sample sounding observation and exactly
39 receiver-observable numeric features (25 channel features, eight
SNR/SINR features and six EVM features). No payload or candidate packet
decoding is required. The group generator is identical to Phase 8.2, with
the profile selection irrelevant to sounding. Simulator scenario and nominal
SNR are labels/metadata only; identifiers, seeds, split, nominal SNR,
channel parameters and packet outcomes are never features.

Each independent group has a predetermined train/validation/test split.
The trainer rejects duplicate group IDs, invalid features and missing class
coverage in any split. The StandardScaler and balanced logistic regression
fit only training rows. Validation/test are evaluated separately; the
model does not tune on either. The experiment reports accuracy, balanced
accuracy, macro F1, per-class precision/recall/support, confusion matrices
in classes order, and test accuracy by nominal SNR. The multiclass
baseline uses fixed C=1, no hyperparameter search. Class scores are
uncalibrated probabilities, not validated confidence thresholds.

The portable JSON model includes feature ordering, class ordering, scaler
and coefficients; inference requires only NumPy and the existing feature
extractors. The numeric inference is verified against scikit-learn
probabilities in the training environment. Loading executable pickle is
not needed. It always predicts one known preset; it does not detect
out-of-distribution channels or uniquely identify simultaneous physics.

## Simulation limitations

Scenario presets overlap: Rayleigh/Rician/Doppler and combined conditions
may look similar in a 104 microsecond observation at 4 MS/s. Some low-SNR
probes fail acquisition, and missing-feature masks remain in the dataset.
Longer, multiple observations, independently varied channel parameters
and hardware measurements will be needed for stronger generalization.
The baseline does not establish true RF channel-identification accuracy.

Local smoke experiment (600 groups; seed 42, 15 realizations, SNRs
0/10/20/30/40 dB, all eight presets; NumPy 2.3.5, scikit-learn 1.8.0):

| Split | Groups | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Train | 418 | 0.780 | 0.772 |
| Validation | 91 | 0.670 | 0.587 |
| Test | 91 | 0.692 | 0.658 |

This is a reference run, not a target threshold or guarantee for other
software versions, random seeds or channels. Rician recall in this small
test was zero; the model is not ready to control an RF link on its own.

## Run

From a clean repository root with PYTHONPATH=src in asdr-ai:

    python -m adaptive_sdr.intelligence.channel_classifier --output results/runs/channel_classifier_smoke --snr-db 0 10 20 30 40 --repeats 15

The full default sweep has 8 x 11 x 30 = 2,640 observations. Increase
realizations for research runs; the grouping remains deterministic.
A completed output directory holds observations.csv, model.json and
report.json, including source commit, software versions, dataset/model
hashes and all metrics. Existing directories are not overwritten.
Generated runs under results/runs/ are ignored by Git. Training is CPU
scikit-learn; no new dependencies or hardware activation are necessary.
