# Phase 10.16 — Shared audio/video presentation timeline

## Implementation

`adaptive_sdr.multimedia.av_sync.AVSyncScheduler` provides a common
receiver-local presentation timeline for decoded `PCM16Frame` audio and
`RGB24Frame` video. It maps both tracks' media PTS values to one monotonic
clock anchor and returns due frames together from `poll(now_ns)`.

The first accepted frame anchors the media timeline at
`arrival_time + startup_delay_ns`. The mapping is:

`local_due = local_anchor + (media_pts - media_origin_pts) + track_offset`

Audio and video PTS MUST use the same media-session origin. The sender's
`captured_ns` is not compared with receiver time. If the source produces
separate track PTS origins, the application must establish the corresponding
`media_origin_pts_ns` and explicit per-track offsets; the scheduler does
not guess them.

## Bounded operation

- Independent bounded audio and video queues.
- Duplicate or non-increasing PTS is rejected per track.
- Queue overflow drops the oldest queued frame.
- Expired frames are discarded using receiver-local arrival time.
- Poll returns at most the newest due frame per track; obsolete due frames
  are counted and dropped rather than burst-played.
- Frames beyond the configured lateness limit are discarded.
- Snapshots expose queue, acceptance, playout, expiry, overflow and late
  counters.
- `close()` clears queues; no audio device, display, camera, file, USRP or
  RF hardware is opened.

## Integration boundary and limitations

This is the shared timing/scheduling primitive for the application layer.
The existing `AudioPlayoutScheduler` and `VideoPlaybackWorker` remain
independent and unchanged in this milestone; the application can route
decoded frames through this coordinator when it owns both tracks. Actual
speaker/display presentation latency, device clock drift, resampling and
physical A/V offset still require application integration and measurement.
The scheduler does not infer clock-rate drift from network arrival jitter
and does not claim hard real-time synchronization.

## Validation

Run `tests/test_av_sync.py` in both `asdr-sdr` and `asdr-ai`, then run
the complete test suite in both environments. Tests use synthetic frames
and a controllable receiver clock; no hardware is opened.
