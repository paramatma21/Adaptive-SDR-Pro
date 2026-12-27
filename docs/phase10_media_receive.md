# Phase 10.24 — Unified Multimedia MAC Receive Demultiplexer

## Purpose

The MAC delivers reassembled, CRC-checked application SDUs as
\`ServiceIndication\` objects. This phase adds one session-bound application
entry point that routes those indications to the existing receive pipelines.

## Routing

- AUDIO stream: original indication is passed to \`AudioPlayoutScheduler.receive()\`.
  The existing \`VoiceReceiver\` continues to validate peer/session, PTT token,
  audio format, sequence window, and receiver-local age before jitter admission.
- VIDEO stream: indication is passed to \`VideoReceivePipeline.receive()\`,
  preserving bounded chunk reassembly, CRC/SHA-256 checks, H.264 recovery, and
  scheduled RGB24 playout.
- CONTROL stream: indication is passed to \`PttController.on_indication()\`.
  Any generated PTT control responses are returned to the caller; this
  coordinator does not allocate request IDs or submit control SDUs.
- Unknown stream IDs and indications with invalid receive timestamps are
  reported without entering a media decoder.

## Session and ownership

- The audio playout scheduler and coordinator must share the exact same
  \`PttController\`.
- The video receive pipeline and PTT controller must use the same 16-byte
  established MAC session ID.
- Calls are serialized by the application MAC owner and use one receiver-local
  monotonic clock. PTT control handling enters the audio playout scheduler's
  `serialized()` guard so the shared PTT controller is never advanced outside
  its owning lock/clock.
- Known full-frame video loss is forwarded through \`notify_video_loss()\`;
  sequence gaps alone are not treated as confirmed loss.
- \`poll_video()\` exposes the existing pipeline's due frame. Display sinks,
  audio device lifecycle, MAC control submission, ARQ, and PHY scheduling
  remain owned by their existing components.

## Validation scope

Deterministic tests cover AUDIO/VIDEO/CONTROL demultiplexing, invalid and
unknown indications, session/controller mismatch, loss forwarding, polling,
monotonic time, and close behavior. No physical audio device, display,
USRP, RF, or hardware transmission is opened.
