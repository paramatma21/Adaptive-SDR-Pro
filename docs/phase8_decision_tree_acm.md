# Phase 8.9 — decision tree adaptive coding and modulation

The first supervised ACM predictor estimates whether a candidate packet
will succeed. It uses the Phase 8.8 shared candidate dataset and
receiver observations, not the modulation recognizer's predicted labels.

## Candidate features and model

Use the 39 Phase 8.3–8.5 observable sounding features plus 19 one-hot
modulation/FEC fields and six known numerical candidate parameters:
bits/symbol, native code rate, payload size, sample rate, frame sample
count and offered bitrate (64 total). All 90 native modulation/FEC
combinations are supported. The outcome, true SNR, channel label,
seed, group identity and split are not input features.

DecisionTreeClassifier optimizes packet-success classification on
acquired training observations only. Weight each group's candidate
rows so their total training weight equals one. Default fixed
configuration: depth 8, minimum 20 candidate rows per leaf, seed 42.
Count distinct training groups reaching each leaf, separately from
the number of correlated candidate rows. At selection time require
at least three distinct training groups in the leaf and an empirical
tree score of at least 0.90; choose eligible candidate maximizing
score times offered frame bitrate. This is uncalibrated leaf frequency,
not a guaranteed probability. Independent group support is across the
leaf, not a separate guarantee for every candidate.

The controller shares the Phase 8.8 acquisition gate and calibrated
payload/sample-rate contexts and estimated SINR bin range. Failed
acquisition, unsupported context/range, insufficient independent
support or lack of feasible candidates is an explicit outage, not
a silent fallback. Other feature distribution shifts are not detected.
The Phase 7 native-rate transmitter can encode selected packets without
hardware activation. No existing PHY implementation changes.

The numeric JSON tree stores child pointers, features, thresholds,
leaf probabilities and independent group support. Validate its
structure and schema and verify numerical predictions against
scikit-learn. NumPy inference does not require pickle or scikit-learn
after the model is exported.

## Fair comparison and diagnostics

The output report recalibrates the conventional Phase 8.8 threshold
controller on exactly the same train groups and evaluates both on
the same validation/test groups. The default threshold target and
minimum support match Phase 8.8. Report attempted PER, delivered
fraction including outages, attempted-airtime goodput, mean per-group
goodput, and oracle reference upper bound. Also report Brier score,
log loss and binary prediction accuracy on acquired candidate rows
(not independent packet decisions). No validation or test outcomes
participate in model fitting.

Local smoke result using the same 1,024-trial, 64-group, 16-profile
dataset described in Phase 8.8: 13 tree nodes; on 10 independent
test groups both controllers attempted three, delivered three,
and abstained seven. Both had mean group goodput 73,846 bps and
attempted-airtime goodput 246,154 bps. The tree had perfect binary
prediction of 128 acquired test candidate rows in this small
simulation, but did not improve end-to-end delivery. That row metric
is not a hardware or independent-group reliability guarantee.
More diverse groups and larger payloads are needed.

## Run

From a clean repository root, with PYTHONPATH=src and asdr-ai, reuse
the actual Phase 8.8 source dataset:

    python -m adaptive_sdr.intelligence.decision_tree_acm --input datasets/raw/acm_reference.csv --output results/runs/decision_tree_acm

Use the real timestamped CSV file. Output includes model.json,
decisions.csv and report.json with input/model SHA-256, source commit,
configuration, feature count and both controllers' performance.
No new packages; no SDR activation. The shared acm_learning.py
candidate feature and selection interface will also support later
supervised predictors. Generated runs in results/runs/ remain ignored.
