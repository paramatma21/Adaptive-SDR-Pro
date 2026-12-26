# Phase 9.2 — Packet identification and addressing

Adds a versioned, fixed-width experimental MAC PDU format over
the Phase 9.1 reference PHY boundary. It is not a standardized
Ethernet or Wi-Fi packet, and does not activate RF hardware.

## Wire format (network byte order)

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 4 | Magic AMAC |
| 4 | 1 | Version (1) |
| 5 | 1 | Kind: DATA=1, CONTROL=2 |
| 6 | 2 | Flags: bit 0 indicates reliable policy; others reserved |
| 8 | 4 | Source endpoint address |
| 12 | 4 | Destination endpoint address |
| 16 | 8 | Source-qualified packet ID |
| 24 | 4 | Logical stream ID |
| 28 | 4 | Body length in bytes |
| 32 | N | Body |
| 32+N | 4 | CRC-32 over entire MAC header and body |

Total wire overhead: **36 bytes**. The existing configurable 1,024-byte
PDU limit therefore permits a 988-byte MAC body. The maximum wire
length cannot exceed the existing PHY limit. DATA bodies are nonempty;
CONTROL bodies may be empty. Unknown versions, kinds, flags, incorrect
lengths, trailing bytes and CRC errors are rejected. CRC detects
accidental corruption; it neither authenticates addresses nor provides
cryptographic security.

Addresses are unsigned 32-bit values. Zero is reserved/unassigned,
0xffffffff is broadcast, and 1 through 0xfffffffe are unicast. A source
must be unicast; a unicast packet cannot target its own source.
Broadcast requires best-effort policy, because reliable acknowledgements
for broadcast have not been defined. The receiver can disable
broadcast admission.

Packet identity is the tuple (source, packet_id), where packet_id
is an unsigned 64-bit caller-assigned identifier. It is distinct
from the PHY sequence and the local application request ID. Session
scope, packet-number allocation, wrap rules, deduplication and ARQ
are later milestones. Stream IDs remain 32-bit. Reliable policy is
only metadata at this stage, not a reliability claim.

## API and actual baseband integration

`MacPacketCodec.encode/decode` handles the complete binary PDU.
`AddressFilter.classify` identifies local, broadcast, foreign,
self-originated and blocked-broadcast packets.

`AddressedMacPort.prepare_tx` checks the caller's source address
and returns the existing Phase 9.1 PhyTxRequest. `encode` uses
the real Phase 7 transmitter to return IQ. `receive` passes real
decoded PHY frames through MAC CRC/length and destination admission.
`admit` allows later transport/scheduler code to use the same
validation. The result distinguishes accepted packets, malformed
PDUs, foreign destinations, looped-back source and blocked broadcast.
Counters cover only CRC-valid PHY PDUs arriving at the MAC
boundary; losses below that layer are separate.

MAC packet admission is not application delivery or a peer ACK.
This milestone does not implement connection establishment,
peer authentication, routing, retransmission, or live streaming.
The previous 8-byte AI calibration cannot fit this 36-byte MAC
overhead. Larger exact on-air PDU-length calibration and negotiated
rate switching must be addressed in the appropriate later milestone;
no AI extrapolation or changes to existing PHY or AI are made.

## Local verification

Seven unit tests cover:

- Golden network-byte-order packet bytes and CRC round-trip.
- CONTROL, broadcast policy, and configured limits.
- Invalid addresses, identifiers, packet kinds and payloads.
- Corrupt/truncated/unsupported headers, body lengths and CRC.
- Address disposition and explicit rejection counters.
- Actual sequential A-to-B and B-to-A Phase 7 OFDM transfer over
  deterministic 35 dB AWGN with different modulation and FEC,
  and a valid packet addressed to a third logical address rejected.
- A waveform with a valid PHY CRC but deliberately invalid MAC CRC
  is decoded by the PHY and rejected by the MAC.

No new dependencies or hardware. Run both existing environment
suites. Next: Phase 9.3 connection establishment.
