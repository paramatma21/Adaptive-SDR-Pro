# Phase 9.19 — Integrated bidirectional adaptive MAC simulation

A bounded, deterministic, software-only two-node experiment using the existing
Phase 7 OFDM PHY and the Phase 9 MAC stack. No radio, sockets, webcam,
microphone, threads or independent hardware clocks are involved.

## Procedure

1. Establish a real connection through the four REQUEST/RESPONSE/CONFIRM/
   READY control PDUs. Each is encoded, impaired and decoded through the
   OFDM PHY in its assigned TDD slot. Both connection objects must agree on
   the session ID before application admission begins.
2. Instantiate one health monitor, adaptive-timeout bitmap/sliding-window
   ARQ endpoint, compact receiver-quality feedback manager, model-backed
   adaptive transmitter, prioritized transmission queue and flow controller
   for each established endpoint. Use a single shared virtual nanosecond
   schedule and independent per-direction MAC sequence spaces.
3. Poll both ends for heartbeat, receive-credit, quality feedback, ACK/NACK
   and retransmissions. Submit SDUs only through the existing flow
   controller; unavailable/insufficient credit is observable backpressure,
   not packet loss. Synthetic voice/video/interactive/bulk stream IDs use the
   existing QoS policy. Late released messages allow measured receiver
   quality to affect subsequent application transmissions.
4. Observe one globally ordered schedule of TDD burst reservations.
   Select the next endpoint whose slot can conservatively accommodate a
   full robust 512-byte PDU. This deliberately leaves some unused airtime
   rather than jump over the other endpoint's upcoming slot. Check the
   queue's lease eligibility, report a local transport result, apply the
   deterministic baseband channel, decode and dispatch the actual received
   packet. Local completion is not a peer acknowledgement.
5. Deliver only reassembled SDUs. Verify exact payload bytes, stream ID,
   policy, single application delivery, and separate reliable message ACK
   counts. Terminate when complete or the bounded time/burst budget expires.
   The default PASS criteria also require both directions to exercise the
   real compact ACM model, bitmap ACKs and RTT sampling, and the configured
   erasures to occur.

## Default configuration

| Parameter | Value |
| --- | --- |
| Endpoints | 11 (initiator), 22 (responder) |
| Sample rate | 4 MS/s |
| TDD slots / guard | 10 ms each / 1 ms each |
| MAC PDU limit | 512 bytes |
| ARQ window | 8 packets |
| Bitmap flush | 4 entries or 5 ms |
| Health probe / reply timeout | 100 ms / 80 ms |
| Simulated channel | AWGN, SNR 28 dB, carrier offset 800 Hz |
| Seed | 919 |
| SDUs | 7 per direction (4 reliable, 3 best effort), 14 total |
| Deliberate erasures | First reliable DATA in each direction, first bitmap ACK from 22 |
| Limits | 3 simulated seconds, 512 bursts |

The data are deterministic synthetic bytes, not actual live voice or video.
The erasure model removes selected complete bursts after local transport
completion; remaining bursts go through the real IQ channel and decoder.

## Execute

From the repository root in the existing SDR environment:

```powershell
$env:PYTHONPATH = "$PWD\src"
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run --no-capture-output -n asdr-sdr python -m adaptive_sdr.mac.integrated_simulation
```

Optionally pass `--output results/runs/<new-run>/mac_simulation.json` to
retain the full trace and per-message SHA-256 evidence. Use a new directory
for each run. The CLI prints a compact JSON report and exits nonzero if
the simulation fails its end-to-end checks. Results are generated artifacts,
not repository source files.

The test suite validates all 14 exact deliveries, 8 independent reliable
message acknowledgements, erasures and robust retry recovery, healthy
heartbeats, actual quality-driven model choices with fresh reports, receive
credits, flow-control pressure, QoS classes, valid non-overlapping
schedule, and incomplete run rejection. A custom no-erasure scenario
tests both reliable and best-effort traffic. The public Python function
`run_simulation(model, messages=None, config=None)` accepts a bounded tuple
of distinct application messages, optional release offsets, deterministic
channel settings and time/burst limits. The custom workload can succeed
without model selection when too few SDUs are present to obtain feedback.

This is a research integration harness, not a production live-radio
service: it fails explicitly on unexpected recovery/control-batch
backpressure, and if the initial four-message PHY handshake does not
decode. Handshake retries, extreme channel outages, synchronized clocks,
hardware transport, live media codecs, realistic radio interference,
multi-node networking and performance under sustained offered load
require further tests. Virtual elapsed time and link-layer reports are
not measured hardware latency or OTA goodput.
