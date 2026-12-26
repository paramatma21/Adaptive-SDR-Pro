# Phase 8.11 — XGBoost adaptive coding and modulation

The third supervised ACM predictor uses gradient-boosted decision trees
to estimate packet success for the same 64 receiver-observable and known
candidate features, 90 native modulation/FEC combinations, and independent
group partitions as Phase 8.9/8.10. No oracle SNR, channel label, outcome,
group identity or split is an input feature.

## Fit and infer

Train only acquired training groups, with each group's candidate rows
weighted to total one. Use XGBoost binary logistic objective, CPU histogram
training, 120 boosting rounds, depth 4, learning rate 0.12,
min_child_weight 0.05, lambda 0.5, colsample_bytree 0.8, all rows
(subsample 1) and seed 42. No validation/test-driven parameter tuning.
Base score is explicitly 0.5 (base margin zero); raw probabilities are
uncalibrated. Group-weighted training is not a statistical independence
guarantee for the individual candidate rows.

Store all numerical tree splits, leaf margin contributions and distinct
training-group counts per leaf in a portable JSON format. Sum tree
contributions and apply the sigmoid in NumPy. Validate tree structure,
strict less-than split semantics and feature schema, and compare
the portable leaf IDs, margins and probabilities against the native
booster at training time. Native XGBoost JSON is saved separately.
The inference path does not require XGBoost or pickle, preserving the
SDR environment.

Use lower-quartile distinct training-group counts across reached leaves
as the support heuristic. Do not sum repeated groups across trees.
Default selection constraints: score at least 0.90, support at least
three, acquired common probe, supported payload/sample-rate context
and measured SINR in the training range. Maximize score times offered
frame bitrate among feasible candidates. No feasible decision means
explicit outage. Neither the score nor this support heuristic guarantees
reliability. Later calibration and generalization studies are necessary.

## Common evaluation

Re-fit threshold, Decision Tree and Random Forest baselines using the
same source data and independent training groups, then evaluate each
on identical validation/test groups. All use the same group-level
delivery, attempted PER, outage and frame goodput metrics. Also report
candidate-row Brier score, log loss and classification accuracy for
all acquired observations, not as independent link trials.

Local reference benchmark uses the same 1,024 packet trials / 64 groups
/ 16 profiles as Phase 8.8–8.10 (XGBoost CPU 3.5.0). The 120 boosted
trees had 1,948 nodes. On ten test groups all four controllers attempted
three, delivered three and abstained seven. Mean group goodput was
73,846 bps, attempted-airtime goodput 246,154 bps. XGBoost selected
16QAM/LDPC instead of the previous QPSK/no-FEC profile in those three
cases; short packet frame durations were equivalent. Candidate-row
accuracy was 100% on 128 acquired rows, Brier 0.0000686, log loss
0.00643. No improvement in delivery or goodput was demonstrated in
this small simulation. These are not calibrated RF reliability figures.

## Run

Use the same Phase 8.8 source dataset from a clean repository root
with PYTHONPATH=src in asdr-ai:

    python -m adaptive_sdr.intelligence.xgboost_acm --input datasets/raw/acm_reference.csv --output results/runs/xgboost_acm

Output: model.json (portable numeric predictor), native_xgboost.json
(native booster), decisions.csv and report.json with the four controllers'
metrics, hashes, versions and settings. The four dependency-independent
tests also run in asdr-sdr; the five native-training tests deliberately
skip there if XGBoost is absent. All nine run in asdr-ai. The verified
asdr-ai inventory already includes XGBoost 3.5.0. No modification to either
Radioconda environment or hardware activation required.
