# Phase 8.12 — Artificial neural network adaptive coding and modulation

The ANN estimates binary packet success for each candidate modulation/FEC
profile using the same 64 candidate features and independent group partitions
as the previous threshold, Decision Tree, Random Forest and XGBoost
experiments. The feature vector contains 39 common receiver-observable
channel features and 25 known candidate parameters. Neither oracle SNR,
outcome, group identity, split nor scenario label enters the predictor.

## Training and inference

Use a fully connected network (64 → 128 → 64 → 1), ReLU activations,
and a binary logistic output. Standardize with group-weighted training
means and standard deviations only, replacing constant/nearly constant
scales with one. Fit acquired training groups only; each group's candidate
rows have total weight one. Shuffle groups, not individual candidate
rows, and train in batches of eight groups with weighted binary
cross-entropy and AdamW (learning rate 0.003, 100 epochs, seed 42).
Training runs in asdr-ai using PyTorch; explicit CUDA selection fails
if no GPU is available. Numerical results may differ across hardware
or library versions. No validation/test-driven parameter tuning.

Export all numeric parameters, scaler, and training support observations
to a versioned JSON model. Reload and infer with NumPy in asdr-sdr,
without torch, pickle or xgboost. At training time check NumPy logits
against native PyTorch logits.

The support heuristic counts distinct acquired training groups from the
same payload/sample-rate context with standardized RMS distance at most
2.0 over the 39 channel features. The model stores one numeric channel
observation per independent group and does not count candidate rows
as independent measurements. Scores remain uncalibrated; the 0.90
score cutoff and minimum three supporting groups are selection rules,
not reliability guarantees. The common selector also requires an
acquired probe, a known context, and SINR within the training quality
range, then chooses the maximum predicted expected frame goodput.
If no candidate satisfies the constraints it abstains.

## Common experiment

Refit threshold, Decision Tree, Random Forest and XGBoost baselines
from the identical training partition, evaluate all five controllers
on the same train/validation/test groups, and record attempted PER,
outage, delivery, group and airtime goodput, and candidate Brier
score/log loss/accuracy where applicable. Candidate rows within
a group are not independent statistical link trials.

Run in the repository with asdr-ai:

```powershell
python -m adaptive_sdr.intelligence.ann_acm --input datasets/raw/acm_reference_<stamp>.csv --output results/runs/ann_acm_<stamp> --device cuda
```

Output directory must not exist. It contains model.json, report.json
and decisions.csv, with dataset and model SHA-256 provenance, source
commit, actual device and PyTorch version. Generated experiments are
not committed. Independent calibration, larger data, and real
USRP over-the-air validation remain necessary; this milestone does
not certify link throughput, BER, reliability, or hardware operation.

## Local reference smoke test

CPU PyTorch 2.6.0 on the 1,024-trial, 16-profile, 64-group reference
subset used in earlier milestones: 32 acquired independent training
groups; all five controllers attempted three of ten test groups,
delivered all three attempts and abstained on seven. Mean group
goodput was 73,846 bps; attempted-airtime goodput was 246,154 bps.
The ANN selected QPSK/no FEC in those three groups. This small
simulation demonstrates the comparison path, not superiority.
CUDA training on the user's RTX 3050 and the full 90-profile
reference dataset remain to be validated on the user's laptop.
