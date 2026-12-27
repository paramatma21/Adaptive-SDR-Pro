# Phase 10.21 — Encoded Media to MAC SDU Packetization

## Purpose

MediaSduPacketizer converts the Phase 10.20 encoded audio/video batch into
the existing application-to-MAC ServiceRequest contract.

## Audio path

- The existing PttController admits the Opus access unit against the active
  local talk-floor token and capture-age rules.
- Accepted audio is serialized using the established VoicePacket wire format.
- The resulting request uses the existing AUDIO stream and best-effort policy.
- If the local floor does not admit the frame, no audio request is produced.

## Video path

- H.264 access units use the existing VideoPacketizer AVVD chunk format.
- Each bounded chunk becomes one VIDEO stream ServiceRequest.
- The negotiated MediaMacBudget bounds every resulting SDU.
- Video frames older than the default 250 ms admission age are rejected; future or batch-inconsistent capture timestamps are rejected.
- Existing MAC fragmentation, sequencing, ARQ and delivery indications remain
  responsible for lower-layer transport and reassembly.

## Boundaries

This component creates ServiceRequest objects only. It does not call
FlowController.submit, reserve queue capacity, schedule a TX lease, encode
PHY frames, transmit RF, or perform receive/playback. The caller remains the
serialized owner of MAC submission and must handle per-request admission
results. Video chunks are separate best-effort SDUs; partial admission or
delivery can leave a frame incomplete, which the existing bounded reassembler
detects rather than presenting as a complete H.264 access unit.

Codec-drain batches have no live capture timestamp and are not accepted as
new real-time media submissions. No device or hardware is opened.
