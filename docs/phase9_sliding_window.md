# Phase 9.9 — Sliding-window protocol

After the connection handshake, construct one `SlidingWindowEndpoint` per
local session. It owns the earlier selective-repeat ARQ, feedback and
sequenced fragmentation components. The existing Phase 9.8 whole-batch
ARQ API remains available, as do all previous on-wire packet formats.
No PHY, AI, hardware settings or control-message formats are changed.

## Send window and queue

The configured fixed selective-repeat send window defaults to 64 packet
sequence positions. A reliable SDU may span multiple send windows and
may exceed the receiver's retained observation history. The sender queues
the unreleased fragments. On initial admission, all message and fragment
identities are generated in sequence order, but only the packets that
fit the current window are released. The caller transports only the
returned released packets, not the entire prepared SDU.

| Setting | Configurable default |
| --- | --- |
| Send window | 64 sequence positions |
| Queue packet limit | 8192 |
| Queue wire-PDU byte limit | 8 MiB |
| In-flight reliable wire-PDU byte limit (Phase 9.8) | 8 MiB |
| Pending feedback registrations (Phase 9.7) | 4096 |
| Receive sequence observation positions (Phase 9.6) | 4096 |

The send window cannot exceed the configured feedback registration limit
or receiver observation size. Configure compatible sizes on both peers;
the existing handshake does not yet negotiate window sizes. The peer must
retain at least as many sequence positions as the local send window.

The window base is the lowest unresolved released reliable sequence, or
the next queued sequence if no reliable packet is pending. A queued
sequence can be released only if its distance from the base is less than
the configured width and (for reliable traffic) its complete wire PDU
fits the available in-flight byte capacity. All queue release is FIFO by
sequence. ACKs for later positions free their retained packet memory but
cannot advance the window past a missing base. An ACK of the base slides
the window and opens position(s) for new packets. This is selective-repeat:
only missing or unacknowledged data is retried, not the entire window.

Best-effort packets also use sequence positions and respect an outstanding
reliable base, but never occupy reliable feedback/retry records. Each
release operation generates at most one window-width of newly released
packets, including best effort. Best-effort traffic does not wait for its
own ACKs, and after release it has no confirmation or recovery guarantee.

Before generating a batch, check the entire batch against available queue
packet and byte limits, including any packets that would be immediately
released. This conservative atomic admission avoids partial admission and
sequence gaps on queue rejection. A reliable request whose largest PDU
cannot fit the in-flight byte budget is rejected rather than permanently
blocked. Rejecting a request does not consume its sequences.
The reserved wire bytes exclude Python objects and temporary encoding
copies. The earlier local SDU limit, fragment-count ceiling, and
receiver reassembly capacity/timeouts remain in effect.

## Application interface

- `submit(request, now_ns)` returns a WindowSubmission with local request
  ID, message ID, first/last sequence, packet count and WindowUpdate.
  The update contains only newly released packets; queued packets are not
  registered for feedback and have no active retry timer.
- `on_feedback(packet, now_ns)` returns the underlying validated feedback
  event and WindowUpdate. Reliable initial attempt counters/deadlines
  begin when a packet is released. An ACK for an unreleased sequence is
  unmatched and cannot open the window or confirm data.
- `poll(now_ns)` returns due selective retransmissions plus any newly
  released packets. WindowUpdate.outbound orders retransmissions before
  new packets. The caller must regularly poll and promptly transport
  the returned packets using the existing addressed PHY.
- `on_data(packet, now_ns)` retains the Phase 9.8 receive API; return
  its feedback packets to the peer. Completed SDUs are separately exposed
  by the receiver; ordinary packet ACKs are not delivery receipts.
- `cancel(message_id, now_ns)` cancels a reliable message, discarding
  its in-flight and queued siblings, and may release newly eligible
  packets of another message. No remote teardown/cancellation protocol
  is implied. Best-effort packets have no reliable message outcome;
  queued best-effort data is discarded upon local session reset.
- `snapshot(now_ns)` reports base, next queued sequence, highest released
  sequence, queue count/bytes, prepared/released/cancelled-queued counts
  and the existing in-flight ARQ/feedback/reassembly telemetry.

Retries, fixed timeout, NACK pacing, and terminal error decisions reuse
Phase 9.8. On exhaustion or a terminal reassembly NACK, remove all queued
and released unresolved fragments of the affected message before releasing
subsequent eligible traffic. Cancelled assigned sequences are never reused;
they can appear as gaps at the receiver and feedback for them is unmatched.
A local reset releases all queued and in-flight state. All operations
are serialized using local monotonic timestamps.

The sender's PACKETS_ACKNOWLEDGED outcome is specifically not a guarantee of
end-to-end SDU delivery. Long delays may expire the receiver's incomplete
message before the last window arrives; terminal NACK reports failure
where correlated, and the receiver's final CRC-checked SDU remains the
actual recovery evidence. The window is fixed, not adaptive congestion
control or receiver-credit negotiation. No RF, hardware throughput,
bitmap feedback or dynamic timeout has yet been verified by this stage.

## Verification

Tests verify strict base progression, out-of-order ACKs, release-time
timer registration, missing-base selective retransmission, SDUs spanning
a smaller receiver observation history, best-effort interleaving/burst
bounds, atomic queue and in-flight byte limits, cancellation, retry and
terminal reassembly failure, reset isolation, and actual bidirectional
QPSK/repetition OFDM simulation with a two-packet window and deliberate
data loss.

Run `python -m pytest tests/test_mac_sliding_window.py -v` with src on
PYTHONPATH, then the cumulative tests in both installed project environments.

Next approved milestone: Phase 9.10 — Bitmap ACK.
