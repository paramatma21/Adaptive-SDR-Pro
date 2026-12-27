# Phase 10.15 — Video display sink and playback worker

## Integrated playback path

The public entry point is
`adaptive_sdr.multimedia.video_playback.VideoPlaybackWorker`. It owns the
polling lifecycle around the Phase 10.14 `VideoReceivePipeline`:

1. The application's MAC receive loop calls `worker.receive(indication)`.
2. The worker serializes receive calls with background playout polling.
3. A playback thread polls the receive pipeline using the receiver-local
   monotonic clock at a configurable cadence (default 5 ms).
4. When a decoded RGB24 frame becomes due, the worker writes it to the sink.
5. The display/UI thread consumes the newest frame from
   `LatestFrameVideoSink.read()`.

Example:

```python
from adaptive_sdr.multimedia.video_playback import (
    LatestFrameVideoSink, VideoPlaybackWorker,
)

sink = LatestFrameVideoSink()
playback = VideoPlaybackWorker(video_receive_pipeline, sink)
playback.start()

try:
    # In the MAC receive loop:
    playback.receive(service_indication)

    # In the GUI's own UI thread/timer callback:
    frame = sink.read()
    if frame is not None:
        # Convert frame.rgb (packed top-down RGB24) to the GUI toolkit's
        # image type and present it on that toolkit's UI thread.
        display_rgb24(frame.rgb, frame.config.width, frame.config.height)
finally:
    playback.close()
```

`display_rgb24` is intentionally a GUI-application adapter, not a function
provided by this package. The sink is a thread-safe one-frame handoff, not a
window or renderer. GUI toolkits generally require painting on their own UI
thread; the playback worker never calls GUI APIs.

## Buffering and thread lifecycle

- The decoder/playout pipeline remains bounded by Phase 10.13's frame queue.
- The display handoff has exactly one latest-frame slot. A slow UI consumer
  receives the newest picture and increments an overwrite counter rather than
  accumulating display latency.
- Pipeline receive and poll calls are serialized by the playback worker.
  Sink writes happen outside the pipeline lock.
- The default poll cadence is 5 ms and can be configured from 1 ms to 1 s.
  This is a scheduling target, not a hard real-time guarantee.
- `start(background=False)` plus `service()` provides deterministic manual
  polling for tests. A background worker owns polling once started.
- `close()` stops and joins the worker before closing the decoder pipeline
  and sink. Workers are single-use; no unsafe thread termination is used.
- A sink failure moves the worker to FAILED and is reported in its snapshot.
- The default `LatestFrameVideoSink` does not open a display, camera, file,
  USRP or RF device.

## Counters

`VideoPlaybackWorker.snapshot()` reports worker state, thread liveness,
delivered frames, empty polls, sink errors and the last error.
`LatestFrameVideoSink.snapshot()` reports whether a frame is waiting and
written/read/overwritten counts.

## Boundaries

This milestone integrates the receive pipeline with a thread-safe display
handoff and playback worker. It does not create a platform-specific GUI
window, call a GUI toolkit from the worker, add an on-air keyframe control
message, or perform USRP/RF testing. The application supplies its GUI
adapter and presents frames on its UI thread. Audio/video synchronization
and a complete unified bidirectional GUI remain separate milestones.

## Validation

Run `tests/test_video_playback.py`, then the complete suite in both
`asdr-sdr` and `asdr-ai`. Tests cover manual and background polling,
MAC-indication integration, bounded latest-frame handoff, sink overwrite
accounting, worker shutdown/join, single-use lifecycle and sink failures.
