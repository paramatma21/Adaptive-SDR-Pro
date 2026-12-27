# Phase 10.19 — Coordinated Audio/Video Capture Session

## Purpose

MediaCaptureSession owns the lifecycle of one sender-side audio/video capture
pair. It requires both sources to share the exact same MediaSessionTimeline
instance, starts that timeline and both sources as one session, and returns
the latest available audio/video frames together for the existing encode and
transport stages.

## Construction

Construct AudioCapture and a ScheduledVideoSource with the same timeline and
same sender-local monotonic clock, then pass both to MediaCaptureSession.
The default session-origin lead uses the audio source's bounded max_age_ns
window to allow PortAudio ADC timestamp backdating on the first callback.

Use background_video=True for the video source worker, or False when the
application will call service() manually. Audio capture remains callback
driven. service() never waits for a new audio frame; both source reads are
latest-frame/nonblocking operations.

## Lifecycle and behavior

- start() starts the shared timeline, audio source and video source.
- If source startup fails, already-started sources are closed and the
  timeline is closed; the session enters FAILED and cannot restart.
- service() returns a MediaCaptureBatch with optional PCM16Frame and
  RGB24Frame plus a sender-local observation timestamp.
- close() stops video then audio and closes the timeline; it is idempotent.
- Sources must have been constructed with this exact timeline instance.
- The session does not encode, packetize, transmit, open an SDR, or implement
  a GUI. Those remain separate application stages.

## Validation

tests/test_media_capture.py covers common-origin capture, source lifecycle,
startup rollback, manual/background video operation, and single-use close.
Tests use fake sources and no physical devices.