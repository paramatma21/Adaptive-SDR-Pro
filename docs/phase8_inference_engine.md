# Phase 8.17 — Resident CPU/GPU AI inference

Load the frozen Phase 8.16 comparison bundle once. Verify dataset,
bundle and IQ model SHA-256 provenance against the existing report.
Preserve the validation-selected model (or an explicit null selection);
timings never reselect the model. No training or hardware activation.

## CPU engine

ACMInference loads threshold, Decision Tree, Random Forest, XGBoost,
ANN and contextual bandit controllers (raw or calibrated). Cache
candidate-profile feature tails and group requests by payload
length/sample-rate context; batch at most 32 observations for each
context. Apply the existing quality range, acquisition, support,
reliability and reward gates. Preserve the original deterministic
ranking and report abstention for unsupported contexts. Threshold
selection uses its original rule path.

AMRInference caches a numeric Extra Trees, CNN, LSTM or GRU model
and its validation temperature. It accepts the established 480
equalized OFDM symbols or 1024 raw single-carrier IQ samples. A missing
observation is returned as an explicit rejection; invalid IQ or wrong
domain raises an error. It batches acquired windows without combining
domains or changing their normalization or feature extraction.
All CPU paths work without importing PyTorch, including ANNs and
recurrent networks.

## CUDA engine

ANN inference uploads the dense layer parameters once; matrix
operations run on the specified CUDA device. NumPy standardization,
distinct training-group support and calibrated reliability decisions
remain on the CPU. CNN inference uses native PyTorch convolution
kernels. LSTM and GRU use native recurrent kernels with exported
gate weights/biases and original pooling. Hold parameters resident,
use inference mode, bound IQ GPU batches to 64 windows. Disable
TF32 during native inference and restore previous precision flags.
No gradient computation, pickle loading or model retraining.

Classical models are CPU-only. Explicit CUDA requests fail if
unavailable; auto mode may run CPU-only. Near ANN gating thresholds
or ranking ties, and near AMR class ties, use the original single-
observation NumPy reference decision to avoid unstable choices.
CPU and GPU final decisions, supports and probabilities are checked
against the portable CPU path (2e-4 absolute/relative probability
tolerance) before recording timings. The report counts reference
fallbacks including warmups, so a GPU arithmetic path with substantial
CPU fallback is not misrepresented as an entirely GPU-resident policy.

## Benchmark

Use the exact held-out ACM group observations (including acquisition
failures) and up to 128 acquired held-out IQ windows per domain from
the matching earlier runs. AMR timing measures acquired windows;
missing IQ rejection is checked separately. Benchmark all 11 raw/
calibrated ACM policy variants on CPU, and both ANN variants on CUDA
when explicitly requested/available. Benchmark the saved selected
AMR model plus CNN, LSTM and GRU per domain on CPU, and neural AMR
models on CUDA. If Extra Trees was not selected, its numeric model
was not saved by Phase 8.16 and it is not reconstructed or retrained
just for timings.

Use single-item and configurable batch workloads, two warmups and
ten measured repetitions by default. Synchronize CUDA before and
after each timed call. Measure end-to-end inference latency from
already acquired observations (ACM receiver features or AMR IQ),
including candidate matrix/feature preprocessing, host/device
transfers, reference fallback, calibration and decisions. Report
median, p95 and mean batch latency and measured items/s. CPU BLAS
thread count is fixed to one in the benchmark to limit oversubscription.
No claim of real-time RF speed, BER, multimedia bitrate or range is
made; GPU acceleration may not outperform CPU for small batches.
Acquisition, synchronization and radio I/O are outside these timings.

Example:

    python -m adaptive_sdr.intelligence.inference_engine --input datasets/raw/acm_reference_<stamp>.csv --comparison results/runs/model_comparison_<stamp> --runs-root results/runs --output results/runs/inference_<stamp> --device cuda --batch-size 32 --repetitions 10

Output: report.json and inference_benchmarks.csv with source
commit, model-selection identity, actual device, GPU information,
provenance, parity checks and selected-case timings. An explicit CUDA
run validates GPU operation on the user's laptop; the CPU-only
development environment cannot verify CUDA. No new user packages,
no changes to prior models or production radio code.

## Local CPU smoke benchmark

Saved reference experiment: 1,024 ACM trials, 16 profiles, 64
independent packet groups, and both AMR domains with 96 groups and
short eight-epoch neural training. All 38 CPU cases (11 ACM
variants and eight domain/model combinations, at batch sizes
1 and 16) passed decision parity. Three measured repetitions per
case, two warmups; approximate timings are illustrative, not
statistically robust performance targets.

| Selected model | Single-item median | Batch-16 median | Batch-16 measured items/s |
|---|---:|---:|---:|
| Threshold ACM | 0.013 ms | 0.112 ms | 136,784 |
| OFDM Extra Trees | 5.831 ms | 20.304 ms | 837 |
| Single-carrier Extra Trees | 7.243 ms | 26.285 ms | 630 |

Neural CPU inference was also verified (ANN, CNN, LSTM, GRU).
Eight new tests passed with CPU PyTorch 2.6.0; portable tests also
run without Torch. GPU benchmarks, user's larger dataset and
over-the-air validation are outstanding.
