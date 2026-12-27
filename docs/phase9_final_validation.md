# Phase 9.20 — Final cumulative MAC software validation

The final evidence audit combines fresh cumulative tests and runtime checks
with the default Phase 9.19 simulated OFDM/TDD link and Phase 9.18 CPU
benchmark. It does not train models again, modify the radio engine,
activate UHD, or certify independent hardware clocks or OTA performance.

## Evidence to collect

From a clean `develop` matching `origin/develop` after a fast-forward pull,
create a new `results/runs/phase9_final_<timestamp>` directory. Use the same
commit for both environments and retain these files:

| File | Purpose |
| --- | --- |
| asdr-sdr.pip-check.txt / asdr-ai.pip-check.txt | Fresh dependency checks |
| asdr-sdr.runtime.json / asdr-ai.runtime.json | Source provenance; GNU Radio and UHD imports; CUDA matrix computation |
| asdr-sdr.junit.xml / asdr-ai.junit.xml | Full cumulative pytest suites with skip reasons |
| packet-benchmark.json | Default CPU packet benchmark |
| mac-simulation.json | Fresh default integrated simulation and trace |
| report.json | Final audited output (created only after every check passes) |

The runtime capture and audit both check the branch, commit, remote-tracking
ref, and working-tree cleanliness. Do a fast-forward pull before capture;
do not discard local files to force the check to pass. Artifact paths and
SHA-256 digests are saved in the audited report. These are local integrity
and reproducibility checks, not signed attestations.

## Validation gates

- Dependency checks must pass in both environments. GNU Radio 3.10 and UHD
  must import in asdr-sdr, and asdr-ai must perform a real checked CUDA
  matrix multiplication. Neither action opens a connected USRP.
- Full cumulative pytest results must contain the earlier foundation,
  representative Phase 0–7 tests and Phase 8 named tests, including native
  ANN, CNN and RNN inference in asdr-ai. Reuse the already-tested Phase 8
  JUnit parser: pytest 9 successful subtests can contribute to aggregate
  counts without individual testcase records; surplus reports are never
  added to the itemized pass count. Failures/errors, inconsistent declared
  counts and missing required tests fail the audit.
- Read each of the nineteen MAC milestone test modules and the final audit
  module from the checked-out source; every named method must be executed
  and passed in both environments. No Phase 9 test may be skipped. Skips
  elsewhere are listed with reasons, not treated as passes.
- Validate the frozen compact ACM model schema and training provenance,
  including the trainer source digest (normalize checkout CRLF to LF), group
  counts and held-out outcomes. This does not repeat training or attest to
  RF model generalization.
- The default packet benchmark must verify payloads and have positive,
  finite rates for the exact workload. Timing is reported, not used as a
  machine-specific speed threshold or as wireless bitrate.
- Reconcile the default integrated simulation's session, all 14 known
  payload SHA-256 digests and per-source sequential message IDs. Reconstruct
  each expected outer sequenced packet identity from the original bytes;
  match each data burst to that identity, release time, stream, policy,
  modulation/FEC airtime and decoded fragment recovery time. Reject
  unexpected packets, overlapping or out-of-slot bursts, unrecovered
  deliberate erasures, non-robust control/retry bursts, and model decisions
  lacking fresh feedback. Cross-check burst counts, QoS and peer telemetry,
  healthy heartbeats, credit/quality feedback, eight reliable message ACKs,
  no pending/failed reliable messages, RTO samples and model decisions in
  each direction. ACK totals are reconciled with reported decoded bitmap
  activity; the trace does not store individual ACK wire bodies or raw IQ.
- Write a new JSON report with all twenty named milestone results only
  after every gate passes. Refuse to overwrite any report.

## Commands

From the repository root after a successful pull:

```powershell
$env:PYTHONPATH = "$PWD\src"
# In asdr-sdr:
python -m adaptive_sdr.mac.phase9_validation record-runtime --environment asdr-sdr --output results/runs/phase9_final_<stamp>/asdr-sdr.runtime.json
# In asdr-ai:
python -m adaptive_sdr.mac.phase9_validation record-runtime --environment asdr-ai --output results/runs/phase9_final_<stamp>/asdr-ai.runtime.json
# Run pip check and python -m pytest -q -rs --junitxml=<path> in each environment.
# In asdr-sdr, save default benchmark stdout as UTF-8 JSON:
python benchmarks/phase9_packet_processing.py
python -m adaptive_sdr.mac.integrated_simulation --output results/runs/phase9_final_<stamp>/mac-simulation.json
# In asdr-ai, once every required artifact is present:
python -m adaptive_sdr.mac.phase9_validation audit --evidence-dir results/runs/phase9_final_<stamp> --output results/runs/phase9_final_<stamp>/report.json
```

Use UTF-8 (with or without BOM) for captured pip and benchmark text. The
audit records separate itemized pytest pass/skip and aggregate counts for
both environments. The CLI exits nonzero on any failed gate.

## Test coverage and limitations

The audit regression tests run a real default integrated simulation and use
synthetic JUnit/runtime/benchmark fixtures to exercise the validation gates,
including altered trace identities, tampered payload hashes, latency/TDD
inconsistency, invalid CUDA/benchmark evidence, skipped native or MAC tests,
missing test methods and output overwrite refusal. These fixtures are not
real Windows/CUDA performance evidence. The user's fresh local commands
must produce the actual results. This is the end of Phase 9 software
validation, not hardware validation, a live-media implementation, or a
production wireless deployment.
