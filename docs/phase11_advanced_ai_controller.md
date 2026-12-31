# Phase 11 — Advanced AI Controller

## Runtime integration

`AdvancedAIMacRuntime` connects the Phase 11 controller to the existing
Phase 9 MAC receiver-feedback and TDD preparation interfaces.

1. The session-bound `ChannelFeedbackEndpoint` validates peer/session,
   freshness and monotonic sequence. The application obtains its accepted
   `ReceivedQuality` using `latest(now_ns)`.
2. The runtime can read the latest report directly from the same bound endpoint
   or receive the accepted report explicitly. It also checks report age at the
   AI runtime boundary. The runtime receives that accepted report plus explicit
   receiver/MAC BER, packet-loss, RTT, jitter, queue and throughput measurements.
3. The controller predicts link quality and selects modulation, coding and
   rate/resource recommendations.
4. New DATA bursts are prepared with the AI-selected modulation/coding only
   when feedback is fresh and confidence is sufficient.
5. CONTROL and retry bursts stay on BPSK/repetition. Missing, stale or
   low-confidence feedback also uses that robust profile.
6. Online BER/delivery learning accepts explicit peer delivery outcomes only.
   Local TX completion is not treated as successful peer delivery.

This is a software runtime integration point. It prepares a TDD burst but
does not submit IQ to a USRP, alter RF gain, or claim live hardware results.
The `AdvancedControllerMediaRuntime` adapter forwards the controller's
voice/video/data budget into the existing Phase 10 adaptive media runtime,
which retains clean-boundary capture/codec replacement and MAC-drain handling.
The adapter refuses unreliable or repeated decisions. Power recommendations
remain advisory.

## Milestones

1. Unified controller architecture — implemented.
2. Real-time channel-state input — implemented.
3. SNR and BER prediction — implemented; BER baseline is not calibrated RF probability.
4. Packet-loss prediction — implemented.
5. Channel-quality classification — implemented.
6. AI modulation selection — implemented.
7. AI transmission-rate selection — implemented as a bounded operating factor.
8. Transmit-power recommendations — advisory only; no radio command.
9. Adaptive coding/retransmission control — coding profile integrated for new DATA; retry stays robust and existing MAC ARQ owns retransmission.
10. Multimedia resource allocation — voice/video/data budgets produced and applied through the Phase 10 adaptive media runtime adapter.
11. Online feedback-driven updates — actual delivery/BER outcomes accepted.
12. Decision confidence/reliability — implemented.
13. Controller benchmarking — PASS. Developer-run software benchmark: 16,000 fresh-feedback decisions; median 0.023399945 ms; p95 0.049300027 ms; 35,024.91 decisions/second.
14. Integrated controller validation — PASS. Developer-run validation: 82 passed, 5 subtests passed in 51.91 seconds; Python compile check passed.

## Software validation commands

From the repository root, run the focused controller/runtime tests and the
reproducible benchmark in the configured project Python environment:

```powershell
$ErrorActionPreference = "Stop"
$python = "$env:USERPROFILE\radioconda\envs\asdr-sdr\python.exe"
if (!(Test-Path $python)) { throw "Project Python environment not found: $python" }
$env:PYTHONPATH = "$PWD\src"

& $python -m compileall -q src/adaptive_sdr/intelligence tests/test_advanced_controller.py tests/test_controller_runtime.py
if ($LASTEXITCODE -ne 0) { throw "Phase 11 compile check FAILED" }

& $python -m pytest -q tests/test_advanced_controller.py tests/test_controller_runtime.py tests/test_mac_channel_feedback.py tests/test_mac_adaptive_profile.py tests/test_multimedia_adaptation.py tests/test_multimedia_adaptation_runtime.py tests/test_media_mac.py tests/test_multimedia_simulation.py
if ($LASTEXITCODE -ne 0) { throw "Phase 11 integration tests FAILED" }

& $python scripts/benchmark_phase11_controller.py --repetitions 2000
if ($LASTEXITCODE -ne 0) { throw "Phase 11 benchmark FAILED" }
```

The benchmark is a software decision-path microbenchmark. It is not an RF,
throughput-over-the-air, or USRP performance result.


## Recorded validation result

Developer-run on the project Python 3.12.9 environment, branch `develop`,
after pulling commit `4632d8a`:

- Compile check: PASS.
- Focused controller, MAC and multimedia integration suite: **82 passed,
  5 subtests passed** in 51.91 seconds.
- Controller benchmark: **16,000 samples**, all 16,000 with fresh feedback;
  median **0.023399945 ms**, p95 **0.049300027 ms**, throughput
  **35,024.91 decisions/second**.

These are software-only results. No USRP, RF or over-the-air validation was
performed. Transmit-power output remains advisory, and RF calibration of the
BER prediction remains future hardware qualification work.
