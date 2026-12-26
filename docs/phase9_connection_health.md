# Phase 9.4 — Connection health monitoring

After Phase 9.3 establishes a session, create one
`ConnectionHealthMonitor(endpoint, config)` per local endpoint. Both endpoints
may independently send PROBE messages and answer REPLY messages. They must
share the same established connection transcript but need no synchronized
clocks. Construct a new monitor only after a new handshake; the connection
reserves one sequence space per session to prevent accidental reuse. A local
reset or replacement of the session irreversibly closes the old monitor.

## Heartbeats

Each probe is a 32-byte network-order body in the existing unicast
best-effort MAC control envelope (68 bytes total, including MAC overhead):

| Field | Bytes |
| --- | --- |
| Magic AHLT | 4 |
| Version 1 | 1 |
| Kind: PROBE 1, REPLY 2 | 1 |
| Reserved zero | 2 |
| Connection session ID (raw digest) | 16 |
| Nonzero probe sequence | 8 |

The reply echoes the sequence and session digest while reversing the addresses.
The packet identifier is a deterministic digest of addresses and body under a
heartbeat-specific domain. Reject invalid formats, wrong sessions, unexpected
addresses, out-of-order/duplicate peer requests and nonmatching or expired
replies. CRC and destination admission precede the monitor; neither CRC,
session identifiers nor packet identifiers authenticate the peer.

## Timing and state

- Default probe interval: 1 second.
- Default reply timeout: 500 ms, no longer than the interval.
- Default LOST threshold: three consecutive timed-out probes.
- All settings are configurable; no radio settings change.
- UNKNOWN before any probe completes; HEALTHY on a matching timely reply;
  DEGRADED after a timeout below the threshold; LOST when the threshold is
  reached; CLOSED when the local session ends. A timely reply to a later probe
  recovers HEALTHY. Receiving a peer probe alone does not establish round-trip
  health.
- `poll(now_ns)` generates at most one new probe per call. There is at most one
  outstanding probe. After a delayed poll, skip unsent intervals rather than
  generating a burst or counting unsent probes as losses. The application must
  actually call poll regularly; the monitor does not own a scheduler.
- `on_packet(packet, now_ns)` returns a reply only to an admitted fresh peer
  probe. A reply at or after its deadline is late. A late reply cannot complete
  a newer probe. Both peers continue probing independently while LOST.
- `snapshot(now_ns)` advances timeouts and returns immutable telemetry: state,
  generated probes, accepted replies, timeouts, cancelled outstanding probes
  on local reset, consecutive misses, peer probes accepted, ignored packets,
  pending sequence, last reply time, last and mean RTT, age of last reply and
  success fraction among completed probes. Unsent, pending and cancelled
  probes are excluded from the fraction. Age and RTT are local nanoseconds.
  RTT is measured from control-packet generation to reply observation, not
  pure RF propagation time; it includes scheduling and processing delays.

Applications serialize calls and use nondecreasing monotonic timestamps.
The module produces and consumes MAC control packets through the existing
addressed port, with no background thread or hardware transmission. Link
health assessment is independent of connection handshake state: LOST reports
missing heartbeat replies, not coordinated teardown. It is not a BER/SNR
estimate or a substitute for the Phase 8 channel-quality metrics. It does not
automatically reconnect, reset, retune, retransmit data, or provide security.

## Verification

The focused tests cover the wire format, valid and invalid monitor
construction, independent bidirectional probes and RTT, loss/recovery,
duplicate and stale packets, one-way failure, slow polling, local reset/new
session, sequence ownership, and four actual heartbeat packets over the
existing QPSK/repetition OFDM simulation port at deterministic 35 dB AWGN.
Run `python -m pytest tests/test_mac_health.py -v` from the project root with
`src` on PYTHONPATH. Run the full suite in both established environments for
cumulative validation.
