# Phase 10.23 — Unified Multimedia MAC TX Lease Lifecycle

## Purpose

\`MediaMacSubmissionCoordinator\` now owns the application-facing path from
multimedia SDU admission to the existing shared MAC TX lease lifecycle. Audio
and video use one \`FlowController\` and one \`TransmissionQueue\`; this phase
does not add another scheduler or queue.

## Lifecycle

- \`prepare_next(phy_sequence, now_ns)\` runs staged voice/flow maintenance
  and delegates burst preparation to the existing \`VoiceTransmitter\` and
  \`TransmissionQueue\`.
- The returned lease is an encoded adaptive burst. It is not proof of an RF
  transmission.
- \`eligible(lease_id, actual_start_ns)\` delegates the final queue check and
  voice-specific PTT, token, and deadline checks. Video leases use the same
  queue check without being subjected to voice floor rules.
- \`complete(lease_id, PhyTxResult)\` reports the local transport outcome to
  the existing queue/voice owner. A successful local transport result is not a
  peer acknowledgement or application delivery confirmation.

## Ownership and safety

- The coordinator does not send IQ, open UHD/USRP devices, or perform timed
  hardware transmission.
- The caller remains the single serialized MAC owner and must invoke
  \`eligible()\` immediately before actual timed transmission, then \`complete()\`
  with the real local transport result.
- Audio cannot bypass \`VoiceTransmitter\`; existing PTT eligibility and
  deadline protection remain mandatory.
- Video shares the established MAC queue and scheduling policy with voice.
- Existing ARQ, peer credit, queue expiry, and retry ownership remain unchanged.

## Validation scope

Focused tests exercise both video and voice through coordinator preparation,
final lease eligibility, and local completion. Tests use the repository's
existing deterministic MAC/TDD fixtures; no physical radio, RF, or hardware
transmission is performed.
