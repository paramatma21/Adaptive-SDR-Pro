# Phase 9.17 — Congestion and flow control

The opt-in `mac.flow_control.FlowController` sits above the existing session-bound
sliding-window/bitmap-ACK/adaptive-RTO ARQ and transmission queue. It controls
**new application SDU admission**, not modulation selection, retry timers,
TDD reservations, or hard receiver limits. No new dependencies or hardware
are required.

## Admission policy

- Integer additive increase / multiplicative decrease (AIMD): defaults 1 / 8 /
  64 packets (minimum, initial, maximum), clamped to the configured ARQ window.
  One full current window of newly acknowledged reliable packets adds one
  admission slot. A new observation of retries, queue rejection, transport
  failures or a peer capacity rejection halves the budget (minimum one).
  These are conservative congestion signals, not proof of network congestion.
- Admission of an entire SDU requires fresh peer credit, available packet and
  byte capacity, unretired fragment budget, and enough ARQ sequence space for
  immediate release. The QoS queue's control and realtime reserves remain
  protected. Backpressure does not generate new packet IDs.
- Split large application objects into SDUs that fit the current admission
  budget and negotiated fragment payload capacity. A TOO_LARGE result requires
  smaller SDUs; WINDOW_LIMIT, LOCAL_LIMIT, PEER_LIMIT and NO_CREDIT may be
  retried later. Application policy determines retry/expiry.
- Submissions marked ACCEPTED have already been enqueued. STAGED means packet
  identities have already been generated but a custom queue rejected the
  batch; retry via `flush_staged`, not a new `submit`.
- Reliable retransmissions, ACK/NACK/bitmap responses, channel reports,
  and capacity messages remain independent of new application credit.

## Credit report

`CreditReport` is a versioned, unicast, session-bound best-effort control
PDU (96 bytes including MAC overhead). It carries a report sequence,
measurement time, free reassembly message slots, free reserved-byte capacity,
and cumulative capacity rejections. The report uses the existing robust
control path, CRC and content-derived identity, not cryptographic
authentication. Both ends must recognize the new control message type.

Each receiver computes free capacity from its actual reassembly counters.
Defaults: report every 22 ms, accept/use up to 110 ms old, 22 ms retirement
settling delay. Periodic reporting continues even with no data or zero credits.
Reject wrong session/address/format, future, stale, replayed or regressing
reports. If no fresh report is available, pause new SDUs. Reports have a TTL
when enqueued, and existing QoS control headroom applies.

The sender conservatively charges one slot and the entire SDU byte size to a
bounded debt ledger. While queued, active or awaiting reliable completion,
the debt counts as live. Retirement alone does not restore usable credit: only
a strictly later receiver measurement beyond the settle interval can retire
the charge. This prevents treating duplicate or unchanged snapshots as new
grants. Partial reassembly can cause temporary double subtraction, intentionally
favoring safety over full utilization. Capacity is advisory, not a distributed
reservation; the receiver independently enforces hard limits. Report timestamps
must be comparable to the local clock (the shared simulation/TDD time base);
real hardware will require a validated common time base or explicit clock
mapping and calibration. Fixed defaults are not measured OTA performance.

## Integration

Create one flow controller per established session and serialize operations
with its associated ARQ and transmission queue. Use it as the exclusive
application producer. In each loop:

1. Poll existing ARQ and enqueue its updates through the queue.
2. Poll `flow.poll_credit(now_ns)`; if present, enqueue the returned
   `TxItem`. If the queue rejects it, a future periodic report replaces it.
3. Submit application requests via `flow.submit(request, now_ns)`; do not
   enqueue the submission again. Flush any staged update before producing more.
4. Dispatch decoded credit controls via `is_credit_feedback` and
   `flow.on_credit`, channel reports to existing channel feedback, and
   DATA/ACK/NACK/bitmap traffic to existing ARQ handlers.
5. Prepare and complete TDD transmission leases normally. Use
   `flow.snapshot(now_ns)` for budget, live fragments, debt, credit freshness,
   congestion event and admission counts. On session reset, recreate the
   controller with the new queue/session.

Tests cover the wire envelope, invalid reports, AIMD, bootstrap and stale
credit, retirement, receiver partial capacity, QoS reserve handling, retries,
batch limits, lease completion, session reset and actual bidirectional
OFDM/TDD simulated transport with intentional loss and reliable recovery.
No USRP OTA execution is claimed.
