# Phase 10 remaining implementation notes

The official Phase 10 roadmap ends at 10.20. Supporting files and classes are
implementation components for those milestones, not additional milestones.

## 10.15–10.16: adaptive multimedia operating point

`adaptive_sdr.multimedia.adaptation` consumes a fresh, selected
`TransmissionPlan` from `IntelligentRateController`. The ACM plan must be
based on measured channel feedback; missing, stale, unsupported, out-of-order,
or low-confidence plans are rejected. The controller reduces usable goodput
for packet loss, queue delay, and jitter, then selects Opus bitrate and an
H.264 resolution/frame-rate/bitrate profile. Downshifts are immediate and
upshifts require consecutive eligible observations.

`AdaptiveMediaTransmitRuntime` applies each decision through an injected
session factory. The factory constructs a complete MediaTransmitSession with
the selected audio/video configurations. If the selected operating point
changes, the runtime closes the prior capture/codec session before starting
the replacement, so device ownership never overlaps. This is a clean
session-boundary reconfiguration, not seamless mutation of a running native
codec. A replacement failure is surfaced as FAILED rather than silently
continuing with obsolete settings. The runtime delegates capture/encoding,
MAC preparation and lease checks/completion to the configured transmit
session; physical IQ submission and peer delivery remain outside this layer.

## 10.17: simultaneous voice, video and data prioritization

`adaptive_sdr.multimedia.qos.multimedia_qos_config()` provides the
application stream map used by the existing prioritized MAC queue:
stream 1 voice, stream 2 video, stream 3 interactive data, and stream 4
bulk/file data. MAC CONTROL packets are independently assigned to the CONTROL
class. The profile assigns weighted service in that order and reserves
capacity for control and real-time traffic. Pass this returned QoSConfig when
constructing PrioritizedTransmissionQueue; it does not alter the MAC wire
format or guarantee end-to-end latency over RF.

## 10.18: bidirectional multimedia transport simulation

`adaptive_sdr.multimedia.integrated_simulation.run_multimedia_simulation()`
runs two nodes through the existing connection, flow-control, QoS, ARQ,
adaptive-profile and simulated OFDM/TDD path. Each direction carries voice
units, video-frame units, interactive data and bulk data. The report checks
exact application payload SHA-256 delivery in both directions and exposes
per-message latency and PHY/MAC traces.

The current scenario uses deterministic synthetic media-unit bytes. It does
not open microphones, speakers, screen capture, native Opus/H.264 codecs, or
USRP hardware. Therefore it is a bidirectional multimedia transport
simulation, not a native-codec or live-radio demonstration.

## 10.19: multimedia latency, throughput, jitter and video integrity

`adaptive_sdr.multimedia.benchmark.benchmark_multimedia_report()` combines
aggregate delivered goodput, per-track mean/p50/p95/max latency, mean
absolute delay variation, audio delivery continuity, and video frame
delivery/integrity ratios. PSNR and SSIM are explicitly reported as null:
this transport fixture does not decode image pixels, so it cannot honestly
claim objective visual-quality scores. Those require a pixel-level reference
and decoded output from the H.264 path.

## 10.20: final cumulative software validation

The final check must run the complete pytest suite in both supported Conda
environments from the repository root. It includes all prior phases and the
Phase 10 focused tests. No hardware is opened by this software validation.
Do not report final PASS until the user's actual Windows output confirms both
environments completed successfully.

## Focused Phase 10 validation

Run from the repository root:

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\src"
$conda = "$env:USERPROFILE\radioconda\Scripts\conda.exe"

$phase10Tests = @(
    "tests/test_multimedia_adaptation.py",
    "tests/test_multimedia_adaptation_runtime.py",
    "tests/test_multimedia_qos.py",
    "tests/test_multimedia_simulation.py"
)

foreach ($name in @("asdr-sdr", "asdr-ai")) {
    Write-Host "`n=== PHASE 10 FOCUSED TESTS: $name ===" -ForegroundColor Cyan
    & $conda run --no-capture-output -n $name python -m pytest -q -rs $phase10Tests
    if ($LASTEXITCODE -ne 0) { throw "Phase 10 focused tests failed in $name" }
}
```
