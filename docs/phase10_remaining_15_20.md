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

## 10.17: voice/video/data prioritization

The existing MAC QoS queue supports explicit stream-to-class mappings,
weighted service, reserved control/realtime capacity, queue-age expiry and
per-class metrics. The integrated MAC simulation maps stream 1 to voice,
stream 2 to video, stream 3 to interactive/control-adjacent traffic, and
stream 4 to bulk data. This is MAC-level scheduling; it is not a claim of
end-to-end QoS guarantees over a physical radio.

## 10.18: bidirectional multimedia simulation

The repository has a two-node, bidirectional integrated MAC/PHY simulation
and a separate multimedia file-transfer simulation. The integrated simulation
exercises stream classes and two-way delivery over simulated OFDM. It currently
uses deterministic synthetic application payloads rather than opening real
capture devices or native Opus/H.264 pipelines. Do not describe it as a
hardware or live-media demonstration.

## 10.19–10.20: benchmarking and cumulative validation

The PHY benchmark reports packet error rate, goodput, offered rate, processing
time, PAPR and receiver/backend details. It is not yet a complete multimedia
benchmark: end-to-end media latency, jitter distributions, audio continuity,
video frame loss/recovery and objective video quality need to be reported
together. Final cumulative validation must include both supported Conda
environments and the Phase 0–10 software test suite; it must not be reported
as passed until the user's actual Windows test output confirms it.

## Validation

Run the focused adaptation tests and then the complete suite in both
environments from the repository root:

```powershell
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\src"
$conda = "$env:USERPROFILE\radioconda\Scripts\conda.exe"

& $conda run --no-capture-output -n asdr-sdr python -m pytest -q tests/test_multimedia_adaptation.py tests/test_multimedia_adaptation_runtime.py
if ($LASTEXITCODE -ne 0) { throw "asdr-sdr adaptation tests failed" }

& $conda run --no-capture-output -n asdr-ai python -m pytest -q tests/test_multimedia_adaptation.py tests/test_multimedia_adaptation_runtime.py
if ($LASTEXITCODE -ne 0) { throw "asdr-ai adaptation tests failed" }
```
