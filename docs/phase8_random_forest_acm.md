# Phase 8.10 — Random Forest adaptive coding and modulation

The second supervised ACM predictor reuses the same 64 receiver/candidate
features, 90 native modulation/FEC combinations, group partitions and
selection interface from Phase 8.9. No true channel SNR, candidate outcome,
identifier, seed or split is an input feature.

## Group-bootstrap forest

Instead of bootstrapping individual candidate packet rows, sample whole
independent training channel groups with replacement. All acquired
candidate outcomes in a sampled group enter that tree; each sampled group
has total training weight one per draw. Each constituent decision tree
chooses a random square-root-sized feature subset at each split. Defaults:
64 trees, max depth 8, min leaf 20 candidate rows, seed 42. This custom
group-bootstrap Random Forest uses scikit-learn decision trees rather
than the ordinary row-bootstrap RandomForestClassifier. No OOB estimate
is claimed, since candidate rows within a group are correlated.

Prediction averages the trees' weighted leaf success fractions. For a
candidate, the lower-quartile order statistic of distinct in-bag group
counts in reached leaves is the support heuristic; do not add counts
across trees. The default selection target is 0.90 empirical score
and at least three support groups. This statistic does not ensure every
tree has three groups or guarantee reliability for a specific candidate.
Scores are not calibrated; probability calibration is a later milestone.

The same acquisition gate, payload/rate context, training SINR range,
and expected frame-goodput selection as Phase 8.9 are retained. Exceeding
quality or context support, failed acquisition and absence of eligible
profiles lead to explicit abstention. Other distribution shifts are
not detected. Native-rate selected frames can be encoded with Phase 7
without activating hardware.

Each tree is stored as a validated numeric JSON tree, and NumPy inference
is checked against the constituent scikit-learn estimators and ensemble
mean. The model does not require pickle loading.

## Common evaluation

Recalibrate threshold ACM, decision tree and Random Forest using only the
same train groups, then compare validation/test groups with identical
attempted PER, outage, end-to-end delivery, mean group goodput and
attempted-airtime goodput definitions. Use the same chosen model settings
for the decision-tree comparator, except the forest's randomized feature
selection and group-bootstrap ensemble. Report candidate prediction
accuracy, Brier score and log loss on acquired candidate rows.

Local smoke benchmark reused the Phase 8.8/8.9 1,024-trial, 64-group,
16-profile simulation. The forest had 816 nodes across 64 trees.
On ten independent test groups all three controllers attempted three,
delivered three and abstained seven. Mean group goodput was 73,846 bps;
attempted-airtime goodput was 246,154 bps. Forest prediction accuracy
on 128 acquired test candidate rows was 100%, with Brier score
0.0000235 and log loss 0.00253. Despite the accurate row predictions,
there was no improvement in end-to-end delivery in this small run.
These are not hardware measurements or generalization guarantees.
The limited probe acquisition and dataset diversity remain bottlenecks.

## Run

From a clean repository with PYTHONPATH=src in asdr-ai, reuse the
Phase 8.8 timestamped dataset (replace the example path):

    python -m adaptive_sdr.intelligence.random_forest_acm --input datasets/raw/acm_reference.csv --output results/runs/random_forest_acm

The output contains model.json, decisions.csv and report.json with
all three controllers' metrics, source commit, hashes and settings.
No additional software package, dataset regeneration or radio
activation is required. Generated results/runs files are ignored by Git.
