# Phase 9.7 — ACK/NACK feedback

After connection establishment, both peers can create one
`FeedbackEndpoint` per local session. This endpoint owns the sequenced
fragmentation service from Phase 9.6; use it instead of separately
constructing that service. Heartbeat monitoring remains independent.
The transmitter registers reliable generated packets and the receiver
returns best-effort control packets. The application carries these packets
through the existing addressed PHY port; nothing opens an RF device.

## Wire protocol

A versioned 40-byte network-order control body is contained in the existing
36-byte MAC envelope (76 bytes total):

| Field | Bytes |
| --- | --- |
| Magic AFBK | 4 |
| Version 1 | 1 |
| Kind: ACK=1, NACK=2 | 1 |
| Reason: NONE=0, MISSING=1, CAPACITY=2, REASSEMBLY=3 | 1 |
| Reserved zero | 1 |
| Raw session digest | 16 |
| Data packet sequence | 8 |
| Data packet ID/fingerprint | 8 |

Feedback is unicast, best effort, control stream zero. ACK requires NONE;
NACK requires a real reason. A missing packet's fingerprint is unknown and
must be represented by zero. Other feedback identifies the original
sequenced packet by both sequence and fingerprint. Feedback's own packet
ID is a domain-separated deterministic digest of its addresses and body.
The receiver validates CRC (through the MAC codec), addressing, message
structure, ID and active session. The current protocol is not authenticated;
these checks do not prevent a malicious peer from forging feedback.

## Receiving data and generating feedback

`on_data(packet, now_ns)` returns a SequencedReceive plus a tuple of
feedback control packets. It accepts an already CRC-checked locally admitted
packet. For a newly admitted reliable packet, ACK confirms that one packet
was admitted, not that the entire SDU was reassembled or delivered.

- An identical in-window duplicate receives the same previous ACK or terminal
  NACK without reapplying its data. This recovers an ACK loss if a caller
  re-sends the original data packet.
- A temporary reassembly capacity refusal produces a CAPACITY NACK for the
  reliable packet, without committing its sequence; a later identical packet
  may be admitted.
- An SDU checksum failure, conflicting message content, or suppression of
  a previously discarded/completed message fragment under a new sequence
  produces a REASSEMBLY NACK. The rejected wire sequence remains observed,
  but is never positively acknowledged by the feedback endpoint. Retrying
  the same admitted sequence cannot repair a terminal reassembly error.
- New gaps generate at most eight MISSING NACKs per gap arrival by default.
  Only the newly exposed gap positions retained by the observation window
  are eligible. The missing packet's policy is unknown; the sender ignores
  NACKs for unregistered numbers. Gap reporting is deliberately bounded,
  not comprehensive; larger gaps are still visible in the sequencing snapshot.
  Reordering can trigger a MISSING NACK even if the packet arrives later.
- Best-effort data does not receive individual ACKs or capacity/reassembly
  NACKs. New gaps may still generate MISSING NACKs (a missing position might
  belong to reliable data). Stale/conflicting sequence IDs and invalid
  data do not generate feedback. Feedback does not itself require feedback.

The duplicate-response history is a ring bounded by the configured sequence
observation window. Once a sequence is stale, no same-sequence positive
feedback is generated. The later ARQ window must respect this bound.

## Sending and processing feedback

`fragment(request, now_ns)` returns the existing SequencedSdu, with each
reliable packet registered under its sequence, packet ID, local request ID
and message ID. This is generated-packet registration, not evidence of
RF transmission. Best-effort packets are not registered. Default pending
limit is 4096 (configurable from 1 to 65536); a request exceeding available
slots raises BufferError before allocating its sequences. The caller owns
the generated packet bytes for any later retry.

`on_feedback(packet, now_ns)` correlates valid feedback against the pending
record. ACK removes the exact matching record and returns ACKNOWLEDGED.
Correlated NACK returns NEGATIVE and retains the record, carrying the specific
reason. A MISSING NACK matches by session and sequence alone; other replies
also require the original data packet fingerprint. Unknown/retired
sequences return UNMATCHED, wrong fingerprints or malformed/foreign
feedback return INVALID. No incoming feedback automatically transmits
anything. Repeated feedback for an already acknowledged packet cannot
change its state, and repeated NACKs can report the same pending sequence.

`abandon(sequence, now_ns)` explicitly releases a record without asserting
delivery. A local reset/replaced session cancels all its pending registrations
on the next operation. Snapshot reports pending records, generated and
received feedback counters, invalid/unmatched responses, abandon/cancel counts
and existing sequence/reassembly telemetry. All calls are serialized with
local nondecreasing monotonic timestamps.

This milestone implements feedback, not an ARQ algorithm. There is no
automatic retransmission, timer, retry budget, cumulative ACK/bitmap,
congestion/flow control, or application delivery confirmation. It does not
guarantee SDU delivery just because every individually admitted packet was
ACKed (earlier fragments may expire before the last is accepted).
The next selective-repeat ARQ stage must explicitly manage packet retries
and terminal SDU failures.

## Verification

Tests cover golden wire format, partial packet admission ACK, duplicate ACK
recovery, missing feedback with manual recovery, best effort, temporary
capacity rejection, terminal reassembly errors (including a late fragment
of an expired message), invalid and stale feedback, bounded gaps/pending
entries, local reset/session isolation, and bidirectional data plus ACK/NACK
transport through the QPSK/repetition OFDM simulation at deterministic
35 dB AWGN.

Run `python -m pytest tests/test_mac_feedback.py -v` with src on PYTHONPATH,
then verify the cumulative suite in both installed project environments.

Next approved milestone: Phase 9.8 — Selective-repeat ARQ.
