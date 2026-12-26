# Phase 9.5 — Packet fragmentation and reassembly

An established Phase 9.3 connection now supports session-bound splitting of
application SDUs into MAC DATA PDUs and reconstruction of complete SDUs at
the receiver. The local application supplies a ServiceRequest; fragmentation
returns a FragmentedSdu with the local correlation ID, a separate wire message
ID and immutable packets. Reassembly returns ReassembledSdu (message ID,
delivery policy, and ServiceIndication). The application transports packets
through the existing addressed PHY port. No RF is opened.

The same established local endpoint can own one fragmentation service and
one health monitor. Fragmentation reserves its own session-local message-ID
space, separate from handshake/heartbeat messages and from future packet
sequencing. One instance per session prevents accidental ID reuse. The
initiator and responder each assign nonzero increasing message IDs locally.
Packet IDs are deterministic digests of the full fragment body and address,
stream, and delivery policy fields. Two directions have separate IDs.

## Wire format

The versioned network-byte-order body starts with a 44-byte header:

| Field | Bytes |
| --- | --- |
| Magic AFRG | 4 |
| Version 1 | 1 |
| Flags/reserved zero | 3 |
| Connection session ID (raw digest) | 16 |
| Message ID | 8 |
| Complete SDU length | 4 |
| Byte offset | 4 |
| Complete SDU CRC-32 | 4 |
| Fragment payload | 1 or more |

The existing 36-byte MAC header/CRC overhead gives 80 total overhead bytes.
Each fragment carries up to negotiated PDU bytes minus 80. At the default
1024-byte PDU limit that is 944 payload bytes. A negotiated 68–80 byte PDU
can support handshake/heartbeat but cannot carry this data format;
fragmentation initialization rejects it explicitly. No existing handshake
minimum or PHY configuration is changed.

Canonical offsets are multiples of the payload capacity; every fragment
except the final one fills that capacity. Fragment count is derived from
the total length and capacity. All fragments for a given message must
agree on the stream, policy, total byte count, complete-payload CRC and
session. Reliable and best-effort policies are preserved as labels; this
stage does not promise reliable delivery. MAC CRC checking and address
admission precede the reassembly service.

## Bounded operation

- Data can arrive in any fragment order. Multiple messages and streams may
  be interleaved. Identical partial duplicates are ignored. Conflicting
  duplicate data or metadata aborts the partial message.
- A message is delivered only after exact canonical byte coverage and
  matching whole-SDU CRC. This is accidental-error detection, not security
  or cryptographic authentication.
- A partial message reserves its full declared SDU length on first admitted
  fragment; no full-size array is allocated before receiving the bytes.
  Admission requires sufficient local SDU/fragment limits, byte reservation
  and message slots. The service reports both reserved and buffered bytes.
  Python container and packet object overhead and the temporary final
  assembled copy are additional memory beyond payload reservation.
- Configurable defaults: at most 4096 fragments per SDU, 16 incomplete
  messages, 4 MiB reserved SDU bytes, 10-second incomplete-message timeout.
  The local MacLimits default SDU size is 1 MiB; larger application content
  needs multiple SDUs or explicit local limits. These reassembly settings
  are local, not negotiated; mismatched limits may lead to rejection.
- The incomplete-message deadline starts on first accepted fragment and
  is not extended by duplicates or later fragments. Time is driven by
  fragment(), on_packet(), or snapshot() using local monotonic nanoseconds.
- Completed, expired, conflicted and checksum-failed IDs are retained in a
  bounded recent-ID cache (4096 IDs, 60-second TTL by default). Delayed
  fragments for those IDs are suppressed while retained. Cache eviction or
  expiry permits old IDs to be accepted again; persistent replay protection
  and ordered delivery belong to the sequencing and security work.
- Reset or replacement of the connection closes the old fragmentation
  instance and releases incomplete state. No automatic session reset is
  initiated by malformed data or timeouts.

There are no acknowledgements, retransmission windows, application message
ordering, flow control, or RF timing controls yet. The sender can generate
PDUs but cannot confirm peer delivery. Missing fragments are not fabricated.

## Verification

Tests verify a golden body and MAC CRC errors, negotiated MTU boundaries,
interleaving, reordering, duplicates, conflicting metadata/content, whole-SDU
checksum, local limits, timeouts, bounded recent cache, old session isolation,
and recovery of a full 1 MiB SDU. A bidirectional test uses the actual
QPSK/repetition OFDM baseband port at deterministic 35 dB AWGN and verifies
byte equality after multiple separately transported PDUs.

Run `python -m pytest tests/test_mac_fragmentation.py -v` from the project
root with `src` on PYTHONPATH, and verify the cumulative suite in both
asdr-sdr and asdr-ai.

Next approved milestone: Phase 9.6 — Packet sequencing.
