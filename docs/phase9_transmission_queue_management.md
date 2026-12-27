# Phase 9.15 — Transmission queue management

Adds a bounded, session-bound FIFO between the existing selective-repeat
sliding-window release path and the Phase 9.14 adaptive PHY/TDD preparation
path. The original sliding window remains the owner of unreleased fragments,
ARQ timer generation, retries, sequence numbers, ACKs and message outcomes.
The transmission queue owns released MAC packets awaiting preparation and
one active local transport lease, not application SDUs or RF streaming.
All existing wire formats, modulation settings, TDD plan and AI configuration
are unchanged. No hardware is required for these software tests.

## Queue limits and backpressure

`TransmissionQueue(transmitter, arq, config)` requires the established
`AdaptiveProfileTransmitter` and `AdaptiveTimeoutEndpoint` for the same local
connection session. Use one queue and one TDD port per endpoint, and serialize
calls on the shared schedule timebase.

| Configurable default | Limit |
| --- | ---: |
| Occupied packet count | 256 |
| Occupied MAC PDU bytes | 524,288 (512 KiB) |
| Outstanding prepared transport leases | 1 |

The byte limit counts actual immutable MAC PDU bytes, including headers and
CRC, not Python object overhead or IQ arrays. Both queued and leased packets
count against the packet/byte limits. IQ is encoded only at `prepare_next`,
and returned to the caller; the queue stores no IQ buffers. A lease is a local
reservation and metadata, not evidence of RF transmission. FIFO order is the
order of successful batch admission, with no traffic-class priority yet.

- `enqueue([TxItem(packet, expires_ns), ...], now_ns)` admits a batch atomically.
- `enqueue_update(update, now_ns)` consumes an already generated `WindowUpdate`
  (including `submit().update`) or `BitmapUpdate` from existing ARQ. It retains
  the update's outbound order. Incoming DATA handling may generate a tuple of
  control replies; wrap those as `TxItem` and enqueue separately.
- On `BACKPRESSURE`, no new entry or duplicate replacement from that batch
  was applied. The result carries the rejected item count. The caller retains
  the original batch, drains capacity, and resubmits without regenerating it.
  For an intrinsically oversized batch, configure a suitable limit or split
  the original outbound tuple into sequential sub-batches. Do not keep
  submitting more SDUs while the producer is backpressured. Reconciliation
  may independently prune terminal/expired entries before admission.
- Exact duplicates of a queued packet coalesce in place, and a newer reliable
  retry generation replaces the unsent generation without increasing its
  occupancy. A conflicting packet identity is rejected. A best-effort
  duplicate cannot extend an explicit deadline.
- Best-effort DATA/control can be submitted with an optional absolute shared
  expiry. Quality feedback automatically receives the report measurement's
  age limit even if the caller does not specify one. Expired items are
  suppressed during admission or removed before preparation. For deadlines,
  the existing robust-mode airtime forecast is conservative; a report that
  would complete too late is discarded before reserving TX time. This can
  discard a best-effort DATA item that a faster model profile might have fit.
- `discard_best_effort` explicitly removes a queued best-effort packet.
  Reliable DATA may not be discarded via this method; use ARQ cancellation.

## ARQ ownership, deduplication and lifecycle

Reliable DATA must be a canonical sequenced fragment belonging to this
session and match the actual pending record in the bound ARQ. A queue
reconciliation removes acknowledged, cancelled, exhausted or closed-session
packets by checking live ARQ state. It can suppress an already-terminal
packet if a caller presents an old update. An actual pending packet with a
conflicting body is an error. The queue records the latest generation already
prepared for each live reliable sequence. Replaying that generation does not
prepare another burst; a later ARQ attempt is eligible. A retry generated
while an earlier lease is active can have one coalesced queued entry. This
ledger is bounded by live ARQ pending records and is pruned on reconciliation.

`prepare_next(phy_sequence, now_ns)` returns `TxLease` or `None` if no packet
is ready or a lease is already active. A later reliable generation uses the
existing robust retry profile. Other DATA uses the current AI decision;
CONTROL remains robust. A PHY/configuration error is surfaced to the caller
with the FIFO head retained. Neither an encoding attempt nor a scheduler
reservation claims that the peer received anything.

At the assigned start, `eligible(lease_id, actual_start_ns)` verifies the
session, reliable-packet liveness, exact reserved start, and expiry. This is
an observation before timed TX, not a hardware send. If it returns false,
report local abort/failure; unused TDD reservations remain idle, as before.
`complete(lease_id, PhyTxResult(...))` releases the lease after an actual local
transport result. Successful results cannot precede reserved burst completion.
A failure does not silently requeue data or generate an ARQ attempt. The ARQ
engine continues to decide retries for reliable traffic; best-effort loss is
reported locally. A session reset clears queued work but an active lease
remains accounted for until its explicit local result. No terminal state
attempts to undo a burst that was already sent. Keep all events in timestamp
order and always complete a lease, including transport failures.

The previous ARQ timers are **release/generation-based**, not started by
successful timed transmission. Queue delay and TDD wait may cause a retry
attempt to be generated before a packet was physically sent. The queue
coalesces those generations, but cannot restore their ARQ retry budget or
retime existing deadlines. Configure the source sliding window, producer
admission and RTO for measured scheduling/delay conditions; do not infer an
unbounded producer can be supported by this FIFO. Automatic application
flow control, reserved bandwidth and traffic-class priority remain subsequent
milestones. No new threads or hardware timing claims are introduced here.

## Diagnostics and verification

`TxQueueSnapshot` exposes queued and occupied packet/byte counts, free
capacity, high-water marks, coalesced and suppressed entries, backpressure
batches/items, expiry/prune/discard counts, prepared leases, local completion
success/failure counts, and cumulative/maximum admission-to-reserved-start
wait. These are software queue metrics, not RF or application goodput.

`python -m pytest -q -rs tests/test_mac_transmission_queue.py` checks binding,
limits, atomic admissions, FIFO, one-leased-at-a-time ownership, duplicate and
retry generations, stale/terminal data, cancellation/reset, deadlines, local
result integrity, oversized slots and retrying rejected updates. The
bidirectional simulation uses actual MAC/OFDM bursts, reverse quality and
bitmap ACK feedback and deliberate loss. Both byte payloads are recovered
exactly with non-overlapping TDD intervals and one remaining ARQ message
acknowledged per direction after all queues drain. No hardware access.
