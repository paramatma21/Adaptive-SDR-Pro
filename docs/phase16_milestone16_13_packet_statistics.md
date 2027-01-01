# Phase 16.13 — Packet Statistics and Error Monitoring

## Implementation

Added `PacketStatisticsService`, a thread-safe desktop telemetry adapter that
combines the existing MAC feedback, fragmentation/reassembly and connection
heartbeat snapshots into one immutable packet-statistics snapshot.

It exposes pending reliable packets; generated and received ACK/NACK counts;
unmatched/invalid feedback; abandoned/cancelled packets; completed, expired
and conflicting messages; checksum failures; duplicate/rejected packets;
capacity rejections; cancelled messages; heartbeat probes, replies, timeouts
and ignored control packets; and heartbeat RTT/success-rate telemetry.

The service copies counters from the established protocol components. It does
not create synthetic packet totals, infer successful delivery from fragment
creation, or own transport, retransmission, radio, or GUI operations. Sources
can be updated independently; absent sources are shown as zero or unavailable.

## Files

- `src/adaptive_sdr/desktop/services/packet_statistics.py`
- `tests/test_desktop_packet_statistics.py`

## Validation

```powershell
python -m pytest -v tests/test_desktop_packet_statistics.py
```

**Status:** PASS — developer reported **8 tests passed** for `tests/test_desktop_packet_statistics.py`.
