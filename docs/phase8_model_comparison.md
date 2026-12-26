# Phase 8.16 — Model comparison, calibration and selection

Compare completed research models without retraining them on test
data or changing the running transceiver. The command discovers
prior runs under results/runs and checks data/model SHA-256 provenance.
It requires five learned ACM runs trained on the same packet dataset
and matching CNN/recurrent artifact pairs for both AMR domains.
A missing or mismatched artifact fails clearly rather than silently
substituting a newly trained model.

## Adaptive coding/modulation (ACM)

Use the exact Phase 8.2 dataset and existing train/validation/test
group assignments. Refit the conventional threshold baseline on
train only (5 dB bin, same reliability/support constraints).
Load the saved Decision Tree, Random Forest, XGBoost, ANN and
contextual-bandit numeric JSON controllers. Check profile coverage,
training partition, dataset row count and common reliability settings.
For each learned controller evaluate the original and calibrated
versions, giving 11 policy variants including the unchanged threshold.

Fit each binary score calibration using only acquired validation
observations inside its supported quality range and with enough
training-group support. Use group-weighted binary log loss plus a
small regularization toward identity, and a predetermined grid of
positive temperatures and logit biases. Each independent group has
total weight one. Require at least three independent validation
groups and both binary outcomes; otherwise retain identity and
explicitly record the reason. Raw and calibrated Brier score, log loss,
and ten-bin expected calibration error are reported on the model's
supported candidate subset. Support counts and quality-range guards
are unchanged; unsupported candidates never become eligible by
calibration. The contextual bandit continues to maximize its reward,
using the calibrated success score in the expected reward formula.

The validation selection requires at least three attempted groups
and empirical attempted success at least 90% by default. Among
eligible variants choose highest mean group goodput, then delivery
rate, then fixed model order (threshold before learned; raw before
its calibrated alternative when tied). If no model qualifies, store
a null selection; do not promise a working deployment. Report all
held-out test metrics only after selection is frozen. No test group
changes any calibration or selection. Calibration and selection both
use the same validation partition because the reference dataset is
small, so validation ranking is not independent evidence of
generalization. Test results are still independent from both.

## Automatic modulation recognition (AMR)

For each domain (480 equalized OFDM symbols or 1,024 raw single-carrier
IQ samples), recover the exact saved Phase 8.13 dataset and its matching
Phase 8.14 LSTM/GRU run, checking report/dataset/model hashes.
Re-evaluate the existing CNN, LSTM and GRU. Refit Extra Trees only
on the same acquired training observations, with the original
generator seed. Export a numerical tree representation and verify
its probabilities against the native model. This avoids pickle
loading and is usable without the training framework.

Fit a multiclass temperature on acquired validation observations
using the same fixed temperature grid, group-weighted log loss
and identity regularization. Require sufficient validation groups
and at least two observed labels. Temperature changes confidence,
not class ordering. Report accuracy, coverage, end-to-end correctness
including acquisition rejects, macro F1, confusion matrix, group-weighted
multiclass Brier, NLL and top-label ECE. Choose by validation
end-to-end accuracy, macro F1, then calibrated NLL (fixed order on
ties); if insufficient acquired validation groups report null.
Keep the domains separate. The selected AMR artifact is numeric
JSON with the class schema and temperature.

## Run

    python -m adaptive_sdr.intelligence.model_comparison --input datasets/raw/acm_reference_<stamp>.csv --runs-root results/runs --output results/runs/model_comparison_<stamp>

Output: report.json, comparison.csv, acm_bundle.json (all five
learned raw/calibrated variants and threshold plus validation
selection), amr_ofdm_selection.json, amr_single_carrier_selection.json.
Results contain SHA-256 provenance. Use load_acm_selection or
classify_selected_amr for portable selected-model inference; a null
selection explicitly raises an error. No new dependencies or GPU
training required. Scores and small-sample decisions are not a
reliability guarantee. This is research selection, not automatic
deployment or RF validation.

## Local reference experiment

ACM: identical 1,024-trial, 16-profile, 64-group reference subset.
Validation selected threshold; all 11 policy variants had three
successful attempts and seven outages on ten held-out test groups,
with mean group goodput 73,846 bps (attempted-airtime goodput
246,154 bps). This does not demonstrate an AI goodput advantage.

AMR: same 96 independent groups, 10/25/40 dB and four scenarios as
earlier smoke benchmarks, eight-epoch neural training. Validation
selected Extra Trees in both observation domains.

| Domain | Selected model | Test accuracy | Raw test group-weighted NLL | Calibrated test group-weighted NLL |
|---|---|---:|---:|---:|
| OFDM | Extra Trees | 71.1% | 0.7012 | 0.6296 |
| Single carrier | Extra Trees | 65.6% | 0.7864 | 0.7034 |

Calibration improved held-out NLL in these two small smoke
experiments, not recognition accuracy. User's saved 90-profile
and full 40-epoch AMR runs will determine their own selection.
USRP hardware validation remains pending.
