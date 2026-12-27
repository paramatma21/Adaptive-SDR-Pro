# Phase 10.12 — H.264 video packetization and reassembly

## Scope
- One encoded H.264 Annex-B access unit is split into bounded VIDEO-stream MAC SDUs.
- Each SDU carries session/frame metadata, chunk index/count, SHA-256 frame digest and CRC32 chunk check.
- Receiver accepts out-of-order chunks, ignores exact duplicates, rejects conflicting metadata/chunks, and emits an EncodedFrame only after complete length and SHA-256 validation.
- Partial assemblies are bounded by frame count, bytes, access-unit size, chunk count and age.

## MAC boundary
Each packet returned by VideoPacketizer is one application SDU for MediaRoute.VIDEO (stream 2). The existing MAC remains responsible for fragmentation into PHY PDUs, sequence numbers, ARQ, queueing and delivery. VideoReassembler consumes only completed ServiceIndication objects from stream 2. This module does not open hardware, transmit RF, or integrate keyframe feedback into the MAC control plane.

## Validation
Run the full project suite in both supported environments. Dedicated tests cover multi-SDU round trip, out-of-order delivery, duplicate handling, CRC failure, foreign sessions, expiry, bounded inflight capacity, stream validation and clock monotonicity.
