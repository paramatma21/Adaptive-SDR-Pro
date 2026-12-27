# Phase 9.10 — Bitmap ACK

After connection establishment, use one `BitmapAckEndpoint` per local
session at both peers. It owns the earlier sliding-window, ARQ, feedback,
and sequenced-fragmentation components. The previous individual ACK/NACK
format and individual-feedback endpoints remain available. The new endpoint
can receive legacy individual feedback as well as bitmap ACKs. Legacy-only
receivers do not parse bitmap ACKs; there is no automatic feature negotiation
or fallback to individual positive feedback in the current handshake.

## Wire format

The positive bitmap ACK is a unicast best-effort control-stream-zero MAC PDU.

| Field | Bytes |
| --- | --- |
| Magic ABAK | 4 |
| Version 1 | 1 |
| Flags zero | 1 |
| Span in bits (unsigned 1–256) | 2 |
| Raw connection session digest | 16 |
| Nonzero base packet sequence | 8 |
| Positive bitmap, LSB-first within each byte | ceil(span/8) |
| Ordered-entry fingerprint | 8 |

The 32-byte header and 8-byte fingerprint plus the existing 36-byte MAC
envelope give 76 fixed bytes plus bitmap bytes. Bit i acknowledges
sequence base+i. The first and last bits must be set; unused padding bits
must be zero. A zero bit makes **no** claim about loss and is never treated
as a NACK. The bitmap cannot overflow the unsigned 64-bit sequence range.
Use the existing individual format for MISSING, CAPACITY and terminal
REASSEMBLY NACKs.

The entry fingerprint is the first eight bytes of a domain-separated
SHA-256 digest over the session digest followed by all acknowledged
(sequence, original data packet ID) pairs in increasing sequence order.
Pairs are packed as two network-order unsigned 64-bit integers. The
feedback packet's separate ID covers addresses and the whole bitmap body.
A sender retains a bounded ring of original released reliable packet
fingerprints (send-window width + 256 positions), allowing a bitmap
containing both retired and pending entries to be checked. A bitmap with
any active matches must have valid fingerprints for every set bit before
any pending record is changed. An unmatched bitmap changes no state.
This is accidental-error/correlation checking, not cryptographic
authentication; a malicious peer can still forge feedback.

## Coalescing and sender handling

| Configurable setting | Default |
| --- | --- |
| Maximum bitmap span | 64 positions |
| Positive ACKs before flush | 8 distinct packets |
| Flush timer | 10 ms |

The configured maximum encoded bitmap must fit the negotiated PDU.
The flush timeout must be shorter than the local fixed ARQ retry timeout;
both peers should choose compatible timers with sufficient headroom for
transport/scheduling delay. The application must poll regularly.

- `on_data` returns the existing ARQ data result. Individually generated
  positive ACKs are intercepted into a bounded dirty-entry set rather
  than transmitted as separate control PDUs. Negative feedback passes
  through unchanged. Best-effort data generates no individual positive
  ACK.
- When the dirty set reaches the threshold, flush. Start the flush
  timeout on the first entry, not on later additions. Sparse entries
  farther apart than the configured span are partitioned into multiple
  canonical bitmap packets. A duplicate reliable packet with a previously
  admitted positive ACK triggers immediate flush (for recovery of lost
  feedback). A stale sequence has the same restrictions as before.
- `poll(now_ns)` returns BitmapUpdate, with due retries, newly released
  data and any due bitmap feedback. Calling
  `flush_feedback(now_ns)` explicitly emits pending bitmap feedback at
  a burst boundary. BitmapUpdate.outbound orders feedback before retries
  and new data; distinguish feedback CONTROL from DATA at the peer.
- `on_feedback(packet, now_ns)` distinguishes bitmap and individual
  feedback. It returns BitmapFeedbackResult: bitmap outcome or existing
  individual feedback event, and an update. The sender validates CRC
  through the MAC codec, peer addresses, session, bitmap format, packet
  ID and ordered-entry fingerprint. A well-formed bitmap with no pending
  matches is unmatched (not a success). A bitmap claiming an unreleased
  or best-effort sequence together with a pending one fails validation
  atomically.
- Every validated pending bit becomes a logical ACK in the ARQ state
  machine. Retired entries are not counted again. Apply all matching ACKs
  before releasing one next sliding-window burst; individual NACKs and
  retry timers still recover unacknowledged packets. There is no inferred
  cumulative ACK and no automatic retransmission due to an unset bit.
- If all bitmap feedback is lost, unchanged ARQ timers retransmit
  outstanding reliable packets. Duplicate admitted data generates fresh
  bitmap ACKs without duplicate SDU delivery. Local reset drops dirty
  feedback and all queued and pending data; old-session bitmaps cannot
  confirm the new session.

Snapshot exposes pending dirty entries/deadline, logically coalesced ACKs,
generated bitmap packet/entry counts, applied bitmap/acknowledged-entry
counts, invalid/unmatched bitmaps and existing window/ARQ telemetry.
The existing generated-individual-ACK counter measures logical per-packet
ACKs prior to coalescing, not physical control packets sent in bitmap mode.

## Verification and limits

For eight contiguous positive acknowledgements, eight individual 76-byte
MAC PDUs are replaced by one 77-byte bitmap PDU: 608 versus 77 MAC bytes
(about 87.3% less positive-feedback MAC bytes; no PHY airtime/throughput
claim). Gap NACKs, retransmissions, and other control traffic are excluded
from this example. QPSK/repetition OFDM simulation with deterministic 35 dB
AWGN verifies exact data recovery over multiple windows in both directions
with intentionally missing packets. Additional tests cover canonical sparse
bitmaps, bounds, aggregate fingerprint validation, retirement, flush timing,
lost bitmap recovery, MTU validation, old sessions and terminal NACKs.

The stage does not add adaptive RTO, cumulative message-completion
confirmation, RF scheduling, true full-duplex behavior, authentication or
measured hardware performance. PACKETS_ACKNOWLEDGED still indicates
packet admission, not final application delivery.

Run `python -m pytest tests/test_mac_bitmap_ack.py -v` with src on PYTHONPATH,
then the cumulative tests in both installed project environments.

Next approved milestone: Phase 9.11 — Adaptive retransmission timeouts.
