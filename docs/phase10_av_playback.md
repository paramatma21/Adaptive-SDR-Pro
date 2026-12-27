# Phase 10.17 — Audio/Video Playback Worker Integration

## Purpose

Connect the existing audio playout scheduler, H.264 video playback worker, and
Phase 10.16 shared presentation timeline. The coordinator is device/application
orchestration; it does not change MAC, PHY, modulation, packet formats, codecs,
or RF behavior.

## Construction

- Create `AudioPlayoutScheduler(..., defer_playback=True)`.
- Create `VideoPlaybackWorker(..., defer_sink=True)`.
- Give both workers and `AVPlaybackCoordinator` the same receiver-local
  monotonic clock domain.
- Create `AVPlaybackCoordinator(audio_playout, video_playback, config, clock=...)`.
- Call `start()` once. Route audio and video MAC indications to
  `receive_audio()` and `receive_video()`; call `service()` periodically
  from one application worker.
- Consume display frames from the existing video sink on the UI thread.
  Speaker output remains owned by AudioPlayoutScheduler.

## Timing contract

Both tracks' `FrameStamp.pts_ns` values must be relative to the same
media-session origin and strictly increasing within each track. The
coordinator does not infer a shared origin from independent audio/video
sequence counters and never compares sender `captured_ns` to receiver time.
Use AVSyncConfig offsets only when an explicit measured/configured track
offset is known.

The audio jitter buffer still controls voice decode cadence and packet-loss
concealment. The shared scheduler controls final speaker/display release.
Before speaker submission, the audio worker rechecks the active PTT receive
token and grant deadline. Its final device queue remains bounded and expires
after one audio frame period.

## Lifecycle and limits

The coordinator runs both workers in manual mode under one service loop.
Background polling is intentionally disabled in deferred mode so two
independent worker clocks cannot race the shared timeline. Closing the
coordinator closes the shared scheduler, audio playout worker, video receive
pipeline, and video sink. It does not close the application's MAC/PTT owner
or radio devices.

Tests use synthetic frames and fake output adapters. No camera, physical
display, sound device, USRP, or RF transmission is opened by these tests.
This phase does not implement clock-rate drift correction or estimate
unknown capture offsets; reliable synchronization depends on the common PTS
contract being honored by the media source.
