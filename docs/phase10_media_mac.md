# Phase 10.22 — Unified Multimedia MAC Submission Coordinator

## Purpose

`MediaMacSubmissionCoordinator` connects the Phase 10.20 encoded capture
batch and Phase 10.21 packetizer to the existing MAC application submission
interfaces. It is a serialized software coordinator, not a PHY transmitter.

## Audio submission

- The packetizer retains the exact `PttAudioUnit` admitted by the local
  `PttController`, alongside the compatible token-bound audio SDU.
- The coordinator submits that unit through the existing `VoiceTransmitter`.
- Existing PTT eligibility, duplicate sequence protection, voice deadlines,
  queue tracking, and final timed TX-lease authorization remain in force.
- The coordinator never submits an audio SDU directly through
  `FlowController`.

## Video submission

- Each bounded H.264 AVVD chunk is submitted independently through the shared
  `FlowController`.
- Each request reports its own accepted/rejected disposition, flow disposition,
  and generated MAC packet IDs.
- Partial admission is visible to the caller; this layer does not claim that a
  frame is complete or delivered when only some chunks are accepted.

## Results and ownership

- `MediaMacSubmission` retains the packetized batch and one result per SDU.
- Audio results preserve both the voice disposition and underlying flow
  disposition. Video results preserve the flow disposition directly.
- `maintain(now_ns)` advances the existing voice maintenance path and flushes
  any remaining staged flow update.
- The caller must serialize this coordinator with all other MAC operations
  and continue driving ARQ, peer-credit updates, queue scheduling, and the
  shared TX lease lifecycle.
- This component does not prepare or authorize TX leases, submit timed IQ,
  open hardware, transmit RF, receive media, or perform playback.
- No camera, audio device, USRP, or RF hardware is opened by this phase.

## Validation scope

The focused tests cover audio routing through `VoiceTransmitter`, video
routing through `FlowController`, inactive-PTT audio suppression while video
continues, no-credit rejection reporting, and constructor protection against
mismatched controller/flow ownership.
