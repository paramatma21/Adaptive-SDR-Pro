# Phase 9.13 — Fast channel-quality feedback

Adds a separate, best-effort quality control PDU and a small per-session
manager. It uses the existing OFDM and Phase 9.12 TDD interfaces without
changing any existing PHY, MAC, ACK, RTO, AI model or hardware settings.
This is a software implementation and simulation validation, not a measured
USRP feedback latency or over-the-air adaptive modulation result.

## Receiver-observable measurements

`TrainingQualityEstimator` reuses the start sample and CFO estimated by the
existing CRC-valid OFDM receiver. It CFO-corrects only the two known training
symbols (160 samples for the current 64 FFT / 16 CP format), removes CP and
fits a single complex gain to 128 public training samples. It reuses Phase 8
`estimate_aligned` and `measure_evm` rather than doing a second frame search.
No decoded payload reference, simulated channel state, true SNR or supplied
PHY decoder noise variance enters this estimate.

| Field | Interpretation |
| --- | --- |
| Effective SINR | Fitted signal / residual power, including noise, interference and flat-channel mismatch |
| Training EVM | RMS reference error after the flat complex-gain fit, expressed in dB |
| SNR (optional) | Available only with an independent calibrated noise-only IQ capture at the same gain and bandwidth |
| CFO | Receiver's estimated offset in integer Hz, not absolute oscillator accuracy |

The flat-fit metrics can be pessimistic under frequency-selective fading,
residual timing/CFO errors, interference or rapid channel variation. Training
EVM is not payload constellation EVM. SNR is not inferred from SINR. A valid
calibrated noise-only capture is a caller responsibility; no noise calibration
is simulated automatically. If no usable training or no admitted peer DATA
exists, no report is produced. Severe outages can therefore produce no new
measurements; a stale or missing report is not evidence of a good link.

## Wire format and session scope

Network byte order, magic `ACQF`, version 1, reserved bits zero. The 62-byte
body plus the existing 36-byte MAC overhead is a 98-byte PDU before PHY
coding. Fields: 16-byte connection session ID, 64-bit feedback sequence,
64-bit shared-time measurement timestamp in ns, 64-bit observed DATA MAC
packet ID, 32-bit PHY sequence, three signed centi-dB fields (optional SNR,
effective SINR and training EVM), signed 32-bit CFO. Presence flag explicitly
masks unavailable SNR; absent SNR bytes must be zero. Measurement dB fields
quantize and saturate to ±150 dB. The envelope uses unicast CONTROL stream
zero and BEST_EFFORT, with a body/address-derived packet fingerprint and the
existing MAC CRC. This detects accidental corruption, not authentication.

Use one manager per established local session. Negotiated PDU size must be
at least 98 bytes; existing smaller sessions remain valid for other protocols
but cannot use this module. Session reset invalidates the manager, including
pending and cached quality. Report sequence zero is reserved. Duplicate,
out-of-order, future-dated, stale, malformed, wrong-address and wrong-session
reports cannot replace a fresh report. Loss does not result in a quality
retransmission. The observed DATA identity is diagnostic, not proof of
application admission, or an ACK. The caller must transport only actual local
PHY admissions, not fabricate TDD results or substitute an IQ buffer.

## Timing and dispatch

Configurable defaults: minimum **generation** interval 2 ms; maximum age
66 ms (three default 22 ms TDD cycles). Age starts at actual receive burst
completion on the shared TDD clock, not when Python finishes estimation.
Exactly one latest pending observation and one peer report are retained;
newer observations overwrite an unsent one. The receiving endpoint expires
cached quality by measurement age, not by time since receipt. Independent
host monotonic clocks cannot be compared directly. Hardware requires a
verified common schedule-time reference.

1. Decode a complete peer burst using `TddScheduledPort.receive`.
2. Call `ChannelFeedbackEndpoint.observe_rx(port, result, iq, now_ns)` with
   the same IQ buffer, and optional independent noise-only capture. Only
   CRC-valid/addressed peer DATA is eligible. Still process DATA through
   the existing ARQ/reassembly path when appropriate.
3. Call `prepare_feedback(port, phy_sequence, now_ns)` ahead of bulk-data
   reservations as part of the caller's control scheduling. It emits at most
   one due report using existing BPSK/repetition OFDM. The scheduler computes
   exact airtime, reserves an owned TX slot, and respects guard intervals.
   If completion would be too late, the report is dropped and the unused
   reservation remains idle (the existing scheduler cannot reclaim it).
   No existing reservation is preempted; no guaranteed maximum delivery
   latency, new scheduler priority, or autonomous transmission is introduced.
4. At the peer, route `is_quality_feedback(packet)` to `on_feedback`, not the
   ACK/NACK or connection handlers. `latest(now_ns)` returns a report only
   while fresh. Control packets are not observations, avoiding feedback loops.
5. A later ACM consumer can use these compact, explicitly typed metrics.
   This is not the full Phase 8 sounding feature vector and must not be fed
   into a frozen multi-feature model as if it were; no model selection or
   trained-model input contract is modified in this milestone.

For generic transport, `poll` returns a due immutable PDU; that caller is
responsible for scheduling, expiry checks and transmission. Use serialized
calls, monotonically increasing shared times, and one TDD port per node.
No new dependencies, RF settings, frequency selections or hardware access.

## Validation

Run `python -m pytest -q -rs tests/test_mac_channel_feedback.py` with the
repository `src` on PYTHONPATH. Tests cover compact wire encoding, optional
SNR and malformed fields, calibrated AWGN estimation, connection/MTU and
reset, pacing/coalescing, timestamp bounds, loss/replay, expired reports,
congested TDD reservations, control-loop prevention and wrong buffers/ports.
Real reference OFDM TDD simulations carry DATA and BPSK/repetition feedback
in both directions and check feedback arrival within one default 22 ms cycle
under the tested light-load conditions. A separate reliable DATA test
exercises quality and bitmap ACK dispatch together and verifies that only
the bitmap ACK resolves the pending reliable message. These results do not
imply the same latency, estimator accuracy or reliability on hardware.
