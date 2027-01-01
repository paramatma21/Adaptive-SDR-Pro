# Phase 17.11–17.21 — Software-side validation and research evidence

## Scope

The repository now contains software-side implementations and repeatable validation utilities for the remaining Phase 17 milestones. This is not a claim that physical hardware validation has occurred. No USRP, RF stream, microphone, speaker, camera, or display is opened by the research validation runner.

## Milestone coverage

| Milestone | Software-side implementation | Evidence boundary |
| --- | --- | --- |
| 17.11 Bidirectional RF communication validation | Bounded in-memory A↔B link harness, sequence/order checks and SHA-256 payload integrity in both directions | Software loopback only; two-radio RF validation pending |
| 17.12 Live audio hardware validation | Existing desktop audio capture/playback coordinator and Opus quality measurements remain the software integration path | Unit/native codec tests only; physical audio I/O and RF pending |
| 17.13 Live video hardware validation | Existing desktop video source, H.264 encoder, MAC callback and playout worker integration remains the software path | Unit/native codec tests only; physical camera/display and RF pending |
| 17.14 Adaptive modulation hardware validation | Existing feedback-gated AI MAC runtime; decisions remain dependent on accepted receiver feedback | Software controller tests/benchmarks only; live RF feedback pending |
| 17.15 MIMO hardware validation | Deterministic 2x2 channel estimation, spatial multiplexing and equalization scenario | Baseband simulation only; cross-radio timing, calibration and RF pending |
| 17.16 Cognitive radio hardware validation | Synthetic-IQ energy sensing, interference classification, available-channel selection and fail-closed primary-user policy scenario | Synthetic IQ only; live spectrum measurements and regulatory assessment pending |
| 17.17 Full-system stress testing | Bounded stress runner with per-operation latency, p50/p95/max, CPU time, throughput, failure count and Python-traced peak memory | Software workload only; sustained RF stress pending |
| 17.18 Experimental results collection | Timestamped JSONL experiment records with explicit scope, status, metrics and notes | Only actual measured values should be recorded; no inferred RF metrics |
| 17.19 Comparison with existing SDR systems | Matched fixed-robust BPSK/repetition vs trained adaptive-ACM MAC/PHY software benchmark, provenance-aware data comparator and source-backed GNU Radio/srsRAN/OAI literature review | Internal matched software benchmark and external published-literature review complete; direct quantitative cross-platform comparison requires a common RF test setup |
| 17.20 Research performance analysis | Mean, median, nearest-rank p50/p95, min/max and population standard deviation | Analysis is limited to supplied or measured samples |
| 17.21 Final system validation and documentation | Repeatable software audit runner and explicit software-vs-hardware status report | Software audit can pass while all hardware-dependent validation remains pending |

## New software components

- src/adaptive_sdr/research/validation.py
  - InMemoryDuplexLink provides bounded A↔B software message exchange and backpressure counters.
  - validate_bidirectional_payloads verifies sequence, direction and SHA-256 integrity.
  - validate_media_roundtrip measures supplied codec adapter reconstruction and byte counts.
  - run_mimo_software_check runs a deterministic 2x2 channel estimation and zero-forcing equalization scenario.
  - run_cognitive_software_check runs synthetic-IQ sensing, interference, channel selection and primary-user protection checks.
  - run_stress_test captures wall time, process CPU time, per-operation latency percentiles, throughput, failures and Python-traced peak memory.
  - analyze_samples summarizes distributions.
  - compare_metrics compares only common metrics with an explicitly declared direction; zero baselines do not receive fabricated percentage changes.
- src/adaptive_sdr/research/benchmark.py
  - BenchmarkDataset requires traceable source URLs, scenario labels, hardware/software metadata, timestamps, metric units and better-direction declarations.
  - compare_benchmark_datasets rejects scenario, unit and direction mismatches and preserves both sources in its report.
- scripts/compare_sdr_benchmarks.py
  - CLI reads baseline/candidate JSON datasets and emits a provenance-preserving comparison report.
  - ExperimentRecord and write_experiment_record provide timestamped JSONL experiment logging with explicit scope.
- scripts/phase17_research_validation.py
  - Runs the software-only duplex, MIMO, cognitive-radio and stress scenarios.
  - Prints a structured report; optional --output writes JSON and --records appends JSONL experiment records.
  - It does not run or impersonate physical hardware tests.
- tests/test_phase17_research_validation.py
  - Tests duplex integrity/backpressure, media adapter integrity, MIMO, cognitive-radio policy, stress metrics, statistical analysis, comparison rules, experiment recording and the report runner.

## Validation commands

From the repository root on Laptop 1:

```powershell
git pull origin develop
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -q tests/test_phase17_research_validation.py tests/test_b210_link.py tests/test_mimo_radio_phy.py tests/test_spectrum_sensing.py tests/test_spectrum_policy.py
```

Run the software evidence report:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python scripts/phase17_research_validation.py --iterations 100
```

To save explicit records (these commands create the requested output files):

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python scripts/phase17_research_validation.py --iterations 100 --output reports/phase17_software_validation.json --records reports/phase17_experiments.jsonl
```

Audio, video and AI software integration regression suites:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -q tests/test_desktop_audio.py tests/test_phase17_multimedia_quality.py
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -q tests/test_desktop_video.py tests/test_video_playout.py tests/test_phase17_multimedia_quality.py
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -q tests/test_advanced_controller.py tests/test_controller_runtime.py tests/test_phase17_ai_inference.py
```

## Evidence rules

1. A software loopback result is not a bidirectional RF result.
2. Synthetic IQ is not a live spectrum observation.
3. Simulated MIMO does not validate clock synchronization, phase coherence, or RF calibration.
4. Codec metrics do not establish end-to-end wireless media quality.
5. Stress results must name the workload and scope; software throughput must not be described as RF throughput.
6. Competitor comparisons require comparable test conditions and traceable baseline sources. The comparison helper does not supply competitor data.
7. Experiment records preserve software_simulation, software_codec, or hardware_measurement scope. Never relabel a software result as hardware measurement.
8. Phase 17 hardware-dependent milestones remain pending until real compatible USRPs and the required physical media devices are available and the relevant tests are run.

## Status

The software-side implementation for milestones 17.11–17.21 is committed. The repository's Python 3.12 GitHub Actions full-suite run passed **2,372 tests, 197 subtests, with 43 skipped and 0 failures** on 2027-01-01. This is software CI evidence only. Phase 17.19 now runs a matched in-repository fixed-robust vs adaptive-ACM MAC/PHY comparison using identical workload/channel settings and reports goodput, p95 latency, data-frame count, retransmissions and profile selection. This is software-simulation evidence, not a comparison with unrelated external SDR products. A source-backed literature review is now documented in `docs/phase17_19_external_sdr_literature_comparison.md`; direct matched physical RF comparison and RF experiments remain pending.


## Phase 17.19 comparison tooling addendum — 2027-01-01

Added `BenchmarkDataset`, `compare_benchmark_datasets`, and
`scripts/compare_sdr_benchmarks.py`. The tool refuses missing source URLs,
unmatched scenarios, inconsistent units, and inconsistent metric directions.
The report retains source URLs, hardware/software versions and measurement
timestamps and warns that identical scenario labels do not prove identical
test conditions.

No competitor values have been inserted as if they were measured by this
project. The Phase 17 runner now executes a matched internal fixed-robust
BPSK/repetition baseline against the trained adaptive compact-ACM model using
the same message set, MAC/ARQ, TDD schedule, channel seed, SNR, CFO and packet
erasure pattern. The generated comparison reports goodput, p95 latency,
retransmissions and selected modulation/coding profiles. This completes the
reproducible internal software benchmark. It does not establish superiority
over GNU Radio, srsRAN, OpenAirInterface or other external SDR platforms.
Those comparisons remain pending until comparable sourced measurements are
collected under a common protocol.


## UHD burst transport software adapter — 2027-01-01

Added `src/adaptive_sdr/hardware/burst_transport.py` with
`UhdBurstTransport` and `src/adaptive_sdr/hardware/tdd_endpoint.py` with
`UhdTddRadioEndpoint`. The transport supports both bounded host-scheduled
blocks and actual UHD TXMetadata/StreamCMD hardware-time scheduling. The TDD
endpoint binds the scheduled MAC/PHY port to timed UHD TX/RX, derives slot
times from the USRP hardware clock, and rejects peer slots that have already
started. `prepare_external_timebase` selects external 10 MHz/PPS, waits for
the reference-lock sensor, and schedules both USRPs' time registers to reset
on the next PPS edge.

Fake-session tests cover timed TX/RX metadata, partial writes/reads, peer-slot
scheduling and fail-closed reference-lock handling. **Physical validation
remains pending:** both radios must be connected to a common external 10 MHz
and PPS reference, reset on the same PPS edge, and tested over RF. Host-side
timing methods are best-effort only; use the `*_at` hardware-time methods for
TDD operation.


## Matched internal ACM comparison — 2027-01-01

Added `run_adaptive_baseline_comparison` and
`scripts/phase17_19_comparison.py`. The harness runs the same two-node
software OFDM/TDD workload twice with identical seed, SNR, CFO, erasure
pattern, MAC/ARQ settings and messages:

- Baseline: fixed robust BPSK/repetition profile.
- Candidate: trained compact adaptive modulation/coding profile.

It reports exact delivery, software goodput, p95 application latency,
retransmissions and selected modulation counts. This closes the missing
**matched in-repository software baseline**. It does not constitute a
comparison against an external SDR platform; that still requires comparable,
source-backed measurements. No RF is used.

## External SDR literature review — 2027-01-01

A source-backed literature comparison is now documented in
`docs/phase17_19_external_sdr_literature_comparison.md`. It summarizes
published srsRAN/OpenAirInterface results, a B210-based Open5GS/srsRAN
measurement and SDR driver-latency context, with the testbed differences
explicitly recorded. These are literature references, not direct project
measurements. The direct apples-to-apples comparison remains pending until
Adaptive-SDR-Pro and an external platform are measured under a common RF
protocol and hardware configuration.
