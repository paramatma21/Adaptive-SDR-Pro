# Phase 8.20 — Final software and artifact validation

The audit is read-only with respect to existing data and models. It
creates a new final report only after every required check passes.
It is not a repeat of training, hardware certification, or an
assertion that one AI model is best in every channel.

## Evidence and checks

1. Run `python -m pip check` and the **entire cumulative pytest suite**
   in both asdr-sdr and asdr-ai on the personal Windows laptop.
   Save each pip-check text and pytest JUnit XML in a fresh evidence
   directory. The audit requires representative executed tests
   across the project, including the three native neural inference
   tests in asdr-ai. Skips are recorded separately with reasons;
   a failed or error test cannot pass. A real GPU matrix computation
   in asdr-ai records the CUDA/PyTorch/device evidence.
2. Starting from the specified successful Phase 8.19 result, follow
   exact report SHA-256 links to its adaptive-rate, inference and
   comparison reports and raw dataset. Validate the dataset manifest,
   packet outcomes, row counts, group partitions and complete native
   candidate sets.
3. Independently locate the latest retained channel-feature, SNR/SINR
   and EVM sidecars by their schemas. Check their corresponding raw
   dataset hashes, group membership, splits, row counts and finite
   features. They may refer to an earlier valid reference dataset.
   Verify the separate channel classifier, classical AMR in both
   domains and conventional threshold ACM model evidence.
4. Verify the five model source runs used in the frozen comparison
   (decision tree, random forest, XGBoost, ANN and contextual-bandit
   RL), portable model equality, native XGBoost hash, both domain
   CNN/LSTM/GRU model/observation hashes, validation-only ranking and
   the selected AMR calibration. The original classical joblib
   artifacts are hashed, never loaded.
5. Require saved Phase 8.17 CPU and CUDA parity cases, including ANN,
   CNN, LSTM and GRU, and the benchmark CSV hash. Check Phase 8.18
   held-out decisions and their recorded outcomes against original
   dataset outcomes and the frozen comparison.
6. Reconcile the Phase 8.19 schedule and packet sequences, ACKs,
   withheld transmissions, retries, profile choices, airtime
   goodput and source/received SHA-256. All three file sessions must
   be complete. Merely matching file lengths is insufficient.

The audit inventories 20 milestone evidence entries, including the
final check, both environments' test counts, skip details, GPU details
and paths/digests of verified artifacts. Earlier independent experiment
outputs must remain available under the datasets and results/runs
roots; the audit does not silently substitute a missing run or retrain.
A failed check raises an error rather than generating a PASS report.

## CLI

Collect these files in a newly named results/runs/phase8_final_* folder:

- asdr-sdr.pip-check.txt, asdr-ai.pip-check.txt
- asdr-sdr.junit.xml, asdr-ai.junit.xml
- cuda-check.json (cuda_available, computation_pass, torch, cuda, gpu)

Then run in asdr-ai using the current repository source:

```powershell
python -m adaptive_sdr.intelligence.phase8_validation --datasets-root datasets --runs-root results/runs --multimedia-run results/runs/adaptive_multimedia_<stamp> --evidence-dir results/runs/phase8_final_<stamp> --output results/runs/phase8_final_<stamp>/report.json
```

The final report is a reproducibility/integrity audit of local saved
artifacts, not a cryptographic signature or an independent recreation
of every historical experiment. An actual test suite, GPU operation
and preceding simulation on the user's laptop are necessary. No live
audio/video, hardware radio transmission, measured RF goodput or
over-the-air validation is claimed. No changes to main or the existing
radio engine are needed.

## Local testing

Five new tests use a real 144-row small PHY dataset, all three feature
sidecars, actual OFDM adaptive-rate replay and image/audio/video
transfers. Earlier learner/AMR/GPU reports used by that test are
explicitly synthetic schema fixtures, not evidence of locally training
all neural models or of GPU availability. The tests validate a complete
20-stage audit and reject modified receiver bytes, rehashed invalid
packet sequence, modified feature data and failed/skipped required
neural tests. Full user Windows/CUDA evidence remains necessary.

### pytest JUnit subtest compatibility

pytest 9's aggregate count can include successful subtests that share
the parent testcase element (upstream pytest issue #13876 and proposed
PR #15236). The audit therefore records both the declared aggregate
count and itemized testcase count. It does not inflate the named-test
pass count using non-itemized reports. It still rejects every explicit
failure/error, nonzero aggregate failure/error count, declared test
count below the number of testcase nodes, inconsistent skip-event
counts, malformed suite structure, and missing required executed tests.
When a testcase contains multiple skipped subtests, it counts as one
skipped testcase with every skip event listed separately.

The existing cumulative XML remains usable following this audit-only
parser correction. Rerun the targeted validation tests to verify the
new parser; previously saved full-suite XML predates that correction.
No changes to the underlying DSP/AI implementations are required.
