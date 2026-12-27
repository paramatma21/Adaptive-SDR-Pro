# Phase 9.16 — QoS and traffic prioritization

Adds an opt-in `PrioritizedTransmissionQueue` to the Phase 9.15 bounded
post-release MAC queue. The ordinary `TransmissionQueue` remains FIFO with
identical admission and dispatch behavior (two small overridable policy hooks
are added). No change to packet wire formats, ARQ, AI model, TDD reservations,
RF settings, existing hardware interfaces or dependencies. All timing below
is software simulation on the shared TDD schedule clock.

## Traffic classes and configured policy

| Traffic class | Default weight | Best-effort queue age cap |
| --- | ---: | ---: |
| CONTROL (ACK/NACK, connection control, CQ feedback) | 8 | protocol/caller expiry |
| VOICE (live audio/PTT) | 6 | 100 ms |
| VIDEO (live video/screen sharing) | 4 | 250 ms |
| INTERACTIVE | 2 | 500 ms |
| BULK (e.g. reliable file transfer) | 1 | no automatic expiry |
| BEST_EFFORT | 1 | no automatic expiry |

Weights are packet-service opportunities per cycle (22 total by default), not
percent of RF airtime, bytes or guaranteed throughput. All six weights must
be positive. An interleaved weighted round robin cycle visits each class in
priority order once in every round where that class still has a weight unit.
Empty classes are skipped. Each nonempty class has a finite service
opportunity within one cycle of successful reservations under sustained
eligible backlog, assuming the caller drives and completes leases and the PHY
can encode the selected packets. The first cycle starts with control, then
voice, video, interactive, bulk and best effort opportunities; the heavier
classes receive additional opportunities. FIFO is retained within each class.
The cursor advances only on an actual successful preparation/reservation,
never on an expired record, empty queue or failed encoding. Already prepared
TDD bursts are never preempted and local failures still consume the reserved
service opportunity. This does not guarantee per-class latency: a packet
may be delayed by the current lease, a long TDD wait, a blocked source ARQ
window, congestion, channel loss or an oversized/invalid head record.

All CONTROL is classified by packet kind, independently of stream number.
Application DATA classes are configured via an immutable stream-ID mapping;
unknown reliable DATA defaults to BULK, unknown best effort to BEST_EFFORT.
No arbitrary default stream ID is assigned to voice/video. The later media
application must explicitly register its selected stream IDs. Example:

```python
from adaptive_sdr.mac.qos import QoSConfig, TrafficClass, PrioritizedTransmissionQueue

policy = QoSConfig(stream_classes=(
    (1, TrafficClass.VOICE),
    (2, TrafficClass.VIDEO),
    (3, TrafficClass.INTERACTIVE),
    (4, TrafficClass.BULK),
))
queue = PrioritizedTransmissionQueue(adaptive_transmitter, arq_endpoint, qos=policy)
```

These stream IDs are examples, not new MAC protocol IDs. Queue API remains
`enqueue`, `enqueue_update`, `prepare_next`, `eligible`, `complete` and
`snapshot`. Use one serialized owner per connection session.

## Reserved admission capacity

The parent queue's default total bounds remain 256 occupied packets and
512 KiB of occupied MAC PDU bytes (including active lease). Configurable
hierarchical reserves within those bounds:

- CONTROL: 8 packets and 8 KiB headroom. All non-control traffic combined
  may not use this reserve.
- VOICE / VIDEO / INTERACTIVE: 24 packets and 24 KiB additional headroom.
  Ordinary BULK and BEST_EFFORT together may not use either reserve.
- Ordinary traffic can occupy up to 224 packets and 480 KiB by default,
  subject to remaining total capacity. Higher classes may use unreserved
  capacity; control may use the entire budget. The reserve is headroom for
  admission, not exclusive memory pools or guaranteed bandwidth.

All limits apply to counts and wire bytes independently; the active lease
counts against its traffic class. A complete mixed batch must satisfy every
limit. Backpressure rejects a batch atomically, with no reliable eviction,
no implicit drop-oldest and no partial duplicate replacement. Trying a
smaller queue requires compatible reserve sizes; leave nonzero ordinary
capacity. Producer retains rejected batches and may split an oversized one
without regenerating ARQ state. The reserve protects the availability of
high classes from already-admitted lower classes, not from arbitrary control
traffic saturation. Producer rate and congestion/flow control remain later
work (Phase 9.17).

## Deadline and ARQ semantics

For best-effort voice/video/interactive DATA, a default deadline is computed
from local queue admission time, or a stricter explicit `TxItem.expires_ns`.
Duplicates cannot extend the first admitted deadline. Rejected batches have
not yet entered the queue: application-supplied capture-time deadlines are
needed to enforce freshness across retries of admission or pre-queue delays.
The existing conservatively computed robust-OFDM completion check drops
expired best-effort items before committing a TDD reservation. This can drop
an item that a higher modulation might have fit. Reliable DATA, including
reliable voice/video if explicitly configured, never gets a QoS expiry;
cancellation, retry and terminal state remain ARQ's responsibility. A
quality report retains the Phase 9.13 measurement-age expiry. No wire
protocol or acknowledgement semantics are changed.

Traffic classes reorder released PDUs across streams, not the send window's
release policy. The existing bounded receive sequence observation, selective
repeat, gap NACK and reassembly handle the tested out-of-order DATA. The
existing generation-time ARQ timers include queue and TDD wait, and a delayed
low-priority reliable packet can consume attempts before transmission;
coalescing cannot refund those attempts. Configure window, queue and RTO
against observed load. Priority does not override pre-release blocking in
ARQ, or automatically provide a real-time service guarantee.

## Software telemetry and tests

`qos_snapshot(now_ns)` includes existing queue and transport statistics,
per-class queued and occupied counts/bytes, prepared bursts, local success/
failure counts, cumulative/maximum/mean admission-to-reserved-start wait,
reserved-admission rejections and cycle position. The counts do not imply
application delivery; receiver CRC/ARQ outcomes are measured separately.

`python -m pytest -q -rs tests/test_mac_qos.py` checks classification,
ordinary FIFO compatibility, exact weights and within-class FIFO for two
saturated cycles, active lease accounting, atomic reserve backpressure,
packet and byte limits, deadline tightening, reliable no-expiry, empty class
skip, failed encoder handling and metrics. A real software OFDM/TDD test
queues file DATA before best-effort voice and video, demonstrates the latter
are served first, deliberately loses the file burst, and recovers all three
byte payloads with ARQ acknowledgement of the file and reverse channel
quality feedback. This is not a live microphone, camera or RF validation.
