# Phase 16.8 — Live Audio Communication Service

## Implementation

Added `AudioCommunicationService` as a desktop orchestration layer over the
existing `AudioCapture` and `AudioPlayback` device adapters and the established
voice transmit/receive pipeline.

- Audio devices are opened only after an explicit `start()`.
- Capture polling delegates each PCM frame to the injected established voice
  transmit path; it does not create PTT authorization or bypass MAC admission.
- Receive polling forwards decoded PCM frames to the existing playback adapter.
- Startup rolls back a partially opened capture device if playback startup fails.
- Shutdown closes both devices and is idempotent.
- Snapshot counters expose captured, transmitted, received, played, empty-poll,
  and error totals.
- No GUI controls are added; GUI refinement remains deferred.

## Integration boundary

The caller supplies the existing PTT/Opus/voice-MAC transmit callback and
decoded voice receive callback. This service does not directly send IQ, own
PHY leases, or claim a live radio link. Those callbacks must remain connected
to the established session runtime.

## Tests

`tests/test_desktop_audio.py` covers explicit device lifecycle, TX/RX callback
delegation, empty capture, startup rollback, idempotent shutdown, and inactive
poll rejection. The developer reported **19 passed in 2.08s** across the Phase
16.6–16.8 focused suites, including all 7 audio tests.
