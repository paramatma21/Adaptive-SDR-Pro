# Phase 16.9 — Live Video Communication

## Implementation

Added `VideoCommunicationService` as a desktop orchestration adapter over the existing Phase 10 video components:

- Explicit lifecycle for a configured video source, H.264 encoder, and video playback worker.
- Captured RGB24 frames are validated, encoded to H.264 access units, and passed to an injected callback representing the existing video packetization/MAC admission path.
- Incoming MAC `ServiceIndication` objects are delegated to the existing `VideoPlaybackWorker`, which owns receive reassembly, recovery, decoding, and scheduled playout.
- A latest-frame sink can be read by the presentation thread without creating or modifying GUI widgets.
- Background and deterministic manual service modes are supported.
- Startup rollback, idempotent close, error snapshots, and frame/access-unit counters are included.

## Integration boundary

The service does not open an SDR, send IQ, bypass MAC admission, invent a receive path, or create a GUI. The application composition layer must inject the actual H.264 encoder, source, playback worker, and callback connected to the established video MAC transmit path. This milestone is a software service integration; it does not claim end-to-end RF video validation.

## Tests

Focused tests cover explicit lifecycle, manual capture/encode/transmit delegation, empty capture, receive indication delegation, UI-thread frame handoff, startup rollback, invalid source rejection, idempotent cleanup, and inactive-operation rejection.

**Validation:** the developer ran `pytest -v tests/test_desktop_video.py` on Windows with Python 3.12; **9 passed in 4.06s**.

**Status:** implementation and focused software tests PASS.
