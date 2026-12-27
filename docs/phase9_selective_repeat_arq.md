# Phase 9.8 — Selective-repeat ARQ

After connection establishment, use one `SelectiveRepeatEndpoint` per local
session at both peers. It owns the Phase 9.7 feedback and Phase 9.6 sequenced
fragmentation service; no existing on-wire formats have changed. Heartbeat
monitoring remains independent. The caller serializes calls, transports
returned MAC packets through the addressed PHY, and supplies nondecreasing
local monotonic nanoseconds. No radio is initialized here.

## Selective retransmission

`submit(request, now_ns)` creates the immutable initial SequencedSdu.
Reliable packets are individually registered with the feedback layer and
retained by the ARQ controller with their original sequence, packet ID,
bytes, request ID, message ID, attempt count and deadline. Best-effort data
is generated without retry state.

Default configurable settings:

| Setting | Default |
| --- | --- |
| Fixed retry timeout | 250 ms |
| Maximum attempts per packet, including initial | 5 |
| Minimum spacing for missing-NACK acceleration | 20 ms |
| Pending wire-PDU bytes | 8 MiB |
| Recent terminal outcomes | 256 |
| Feedback pending registrations | 4096 |
| Sequence observation positions | 4096 |

Retry deadlines start when packets are generated, not when the hardware
confirms TX. A nonblocking application must transport the generated packets
and call `poll(now_ns)` regularly. Delayed polls generate at most one retry
per due packet instead of a catch-up burst per elapsed interval.

- An exact matching packet ACK removes only that packet from pending state.
- A correlated MISSING NACK accelerates the next retry, paced by the time
  since the last generated attempt. If the deadline becomes due, the
  `on_feedback` result contains that single original packet automatically.
- A correlated CAPACITY NACK leaves the packet pending until its normal
  timeout, giving the receiver time to free reassembly capacity.
- `poll` generates retries for only the still-pending packets that are due.
  Original bytes, sequence and packet ID are unchanged. Retries are not
  regenerated as new messages or packet sequences.
- A repeated/delayed NACK cannot accelerate failure of the last-attempt
  timeout. An ACK arriving before the application resolves expiry can
  still complete the packet. Within a call, exhausted messages are
  failed before emitting any more retries for their sibling packets.
- On retry timeout with exhausted budget, or a correlated terminal
  REASSEMBLY NACK, abandon the remaining records for that message and
  report a FAILED outcome. Other messages continue independently.
- `on_data` runs the receive and feedback path. Identical retransmissions
  can repeat ACKs without delivering the same data twice. Feedback itself
  is best effort and is not retried by ARQ; if lost, a data retry can
  recover a fresh copy of the feedback.

An ACK confirms packet admission, not final SDU delivery. After all
registered packets of a message are acknowledged, report
PACKETS_ACKNOWLEDGED, explicitly not an application delivery receipt.
The receiver independently returns the actual CRC-checked complete SDU.
The existing reassembly timeout and recent-ID cache mean packet admission
alone cannot prove later complete-SDU recovery in arbitrary delay/loss.
Do not translate PACKETS_ACKNOWLEDGED into ServiceStatus.DELIVERED without
a separate end-to-end completion protocol. A terminal REASSEMBLY NACK
reports failure but does not notify the remote peer of local cancellation.

## Bounded ownership and lifecycle

In addition to the existing pending registration/fragment limits, the
controller reserves the exact serialized wire-PDU bytes of unresolved
reliable packets; Python object overhead and temporary batch allocation
are additional. The controller rejects an entire new batch before assigning
sequences if admission exceeds the byte or pending packet limits.

If a reliable sequence is pending, new sequence generation (including
best effort) may not push it outside a same-sized peer observation window.
A reliable new batch cannot exceed that window. This whole-batch guard
requires both peers to use the same observation size (or a peer with
greater retention). It is not yet queued transmission, per-packet sliding
window release, negotiation of peer receive storage, or congestion control.
A larger message that does not fit is rejected rather than silently
partially queued. The next phase implements the actual sliding-window
mechanism. No limit changes are negotiated by the present handshake.

`snapshot` exposes per-packet attempts/deadlines, retained wire bytes,
active messages, generation/acknowledgement/failure counts and bounded
recent outcomes. A reset or replaced session cancels all active local
messages, clears packet reservations and closes the old controller.
`cancel(message_id, now_ns)` abandons that local message without implying
delivery. Normal terminal outcomes are returned from poll/on_feedback;
the snapshot history also retains outcomes observed on the first reset
operation. Counters are session-local; history may evict older entries.

No automatic reconnect, adaptive RTT-based timeout, batching of bitmap ACKs,
hardware scheduling, channel-quality control, cryptographic authentication
or full-duplex RF performance claim is made in this milestone.

## Verification

Tests exercise selective gap retransmissions, lost ACK recovery without
duplicate SDU delivery, bounded retry exhaustion, concurrent message
isolation, NACK pacing, temporary capacity rejection, expired reassembly
terminal NACK, span/byte/pending admission, best effort, cancellation/history,
session reset, and monotonic timer behavior. The bidirectional test
transports actual QPSK/repetition OFDM data and control frames at 35 dB
AWGN; deliberately dropping a data packet and an ACK in each direction
recovers exactly the original payload by retransmitting only two packets.

Run `python -m pytest tests/test_mac_arq.py -v` with src on PYTHONPATH and
then run the cumulative tests in both project environments.

Next approved milestone: Phase 9.9 — Sliding-window protocol.
