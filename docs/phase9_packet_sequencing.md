# Phase 9.6 — Packet sequencing

An established Phase 9.3 connection can now use a
`SequencedFragmentationEndpoint`, which owns the one Phase 9.5 fragmentation
instance for its session. Use this instead of a standalone
`FragmentationEndpoint` at both peers. Both use the identical negotiated PDU
size and sequenced-data format. The standalone unsequenced format and default
fragmentation behavior remain available; sequenced and unsequenced data are not
interchangeable on a single session.

## Packet numbering and format

Every new outgoing data fragment receives a nonzero unsigned 64-bit sequence
number, starting at one, increasing across all streams, message IDs and
delivery policies. Each direction owns its own counter. Numbers do not wrap:
the sender must establish a new session before generating packets beyond the
64-bit range. `fragment(request, now_ns)` returns a SequencedSdu containing
the local request ID, wire message ID, first/last sequence and an immutable
tuple of packets. Generation is not actual RF transmission or peer delivery.

The versioned network-order data body has a 16-byte sequencing header followed
by the unmodified Phase 9.5 fragment header and payload:

| Field | Bytes |
| --- | --- |
| Magic ASEQ | 4 |
| Version 1 | 1 |
| Flags/reserved zero | 3 |
| Nonzero packet sequence | 8 |
| AFRG fragment header | 44 |
| Fragment payload | 1 or more |

Sequence and fragment metadata are protected by the existing MAC CRC.
The outer packet ID is a deterministic, domain-separated digest of addresses,
stream, policy and complete sequenced body. It is distinct from the data
message ID and sequence number. The receiver checks the outer ID and
reconstructs the canonical inner Phase 9.5 packet for reassembly. The
session digest remains in the fragment header.

The total on-wire overhead for sequenced data is 96 bytes (36 MAC + 16
sequence + 44 fragment); minimum data-carrying PDU is 97 bytes. At 1024-byte
negotiated PDU the available fragment payload is 928 bytes. Reservation of
16 bytes happens before splitting, so no final PDU exceeds the agreement.
Connections with smaller negotiated PDU sizes can still perform handshake
and heartbeat, but cannot initialize this sequenced format. No existing
handshake minimum, PHY or RF setting is modified.

## Receive observation and gap reporting

`SequenceWindow` is an independent bounded receive-sequence observation
tracker, default 4096 sequence positions, configurable from 1 to 65536.
It uses a bounded bitset plus a fixed-size ring of packet-ID fingerprints.
It reports these dispositions:

- IN_ORDER: a new number immediately above the highest observed number.
- GAP: a new highest number that skips one or more sequence positions.
- OUT_OF_ORDER: a previously missing number inside the retained range.
- DUPLICATE: a retained number with the same packet fingerprint.
- CONFLICT: a retained number with a different fingerprint.
- STALE: a number below the observation range, even if it was never seen.
- INVALID: malformed, wrong-address/session, bad ID or noncanonical fragment.
- CAPACITY_REJECTED: local reassembly capacity refused an otherwise new packet;
  no sequence observation is committed, so the same packet can be retried.
- CLOSED: local connection session no longer active.

Only new admitted packets reach reassembly. A missing number does not block
later packets, which matters for best-effort traffic; complete SDUs can finish
in arrival/completion order, not necessarily submission order.

The snapshot reports highest observed number, oldest retained position,
inclusive missing ranges, count of permanently aged-out unobserved positions,
unique/reordered/gap/duplicate/conflict/stale counters, and the true contiguous
prefix from sequence one. The prefix never skips an absent number, including
one that has aged out. A large forward jump is bounded in CPU and memory:
it does not enumerate or allocate all skipped numbers. The observation
history is per direction and per session. If a packet arrives farther behind
the high-water mark than the configured window, it cannot fill the old gap.

Session binding and duplicate suppression are not cryptographic authentication.
A correctly constructed but malicious forward jump is not prevented by
this experimental unauthenticated protocol; authenticated sessions are
separate work.

`on_packet(packet, now_ns)` expects a CRC-checked, locally admitted MAC
packet and returns a SequencedReceive, including sequence disposition,
optional completely reassembled SDU, and reassembly-rejection flag.
Stateless fragment geometry and size are checked before changing sequence
history. If reassembly reports a content conflict or SDU checksum failure,
the valid wire sequence remains observed but the rejection flag is set and
no SDU is delivered. Sequence observation is NOT an ACK or application delivery
guarantee. The receive snapshot exposes reassembly statistics separately.

No automatic retransmission, ACK/NACK, application ordered-delivery queue,
ARQ sliding window, scheduling, or actual RF operation is implemented.
Callers serialize calls and use local monotonic timestamps. Reset closes
the data path and releases partial SDUs; a new session starts counters at one.

## Verification

The tests cover the golden wire format and CRC errors, invalid sequence numbers,
gaps and duplicates, stale and conflicting sequence IDs, large jumps,
randomized comparison with a reference set model, minimum and negotiated MTU,
sequence exhaustion, duplicate suppression past the reassembly recent-ID
cache expiry, local capacity rejection and retry, session isolation, a
1 MiB SDU recovered in reverse sequence order, and bidirectional multi-packet
QPSK/repetition OFDM baseband simulation at 35 dB AWGN.

Run `python -m pytest tests/test_mac_sequencing.py -v` with src on PYTHONPATH,
then the cumulative suite in both established environments.

Next approved milestone: Phase 9.7 — ACK/NACK.
