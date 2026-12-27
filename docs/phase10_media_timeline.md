# Phase 10.18 — Shared media-session timestamp alignment

## Purpose

MediaSessionTimeline gives audio and video capture sources one sender-side
monotonic origin. The resulting FrameStamp.pts_ns values are relative to
that shared origin, so the Phase 10.16 scheduler and Phase 10.17 coordinator
can compare the tracks without guessing independent offsets.

## Session setup

Create one timeline for each outgoing media session and start it with a
timestamp from the same monotonic clock used by both sources:

```python
import time

from adaptive_sdr.multimedia.media_timeline import MediaSessionTimeline
from adaptive_sdr.multimedia.audio_io import AudioCapture
from adaptive_sdr.multimedia.video_sources import SyntheticVideoSource

timeline = MediaSessionTimeline()
timeline.start(time.monotonic_ns())

audio_source = AudioCapture(timeline=timeline)
video_source = SyntheticVideoSource(timeline=timeline)
```

The same timeline instance must be passed to both tracks. Both source clocks
must use the same sender-local monotonic clock domain. Existing pts_offset_ns
behavior remains available for independent legacy sources, but it cannot be
combined with a shared timeline.

## Timestamp contract

- pts_ns = captured_ns - session_origin_ns for both audio and video.
- Audio and video retain independent sequence counters.
- PTS must increase strictly within each track; gaps are allowed.
- Audio/video PTS values are directly comparable across tracks.
- The source capture timestamp is sender-local metadata. It is not compared
  with receiver monotonic time.
- The timeline does not estimate clock-rate drift, network delay, or device
  presentation latency. Receiver-side scheduling continues to use the
  receiver-local clock in AVSyncScheduler.

## Session lifecycle

A timeline is single-use. Call close() when the media session ends. Create
and start a new MediaSessionTimeline for a new session; this resets the PTS
origin and per-track sequence validation without allowing stale frames from
the previous timeline to be silently reinterpreted.

## Validation

tests/test_media_timeline.py covers common-origin mapping, independent track
sequence validation, invalid/pre-session timestamps, and new-session
re-anchoring. Audio and video source tests exercise the shared timeline
through their actual capture/source paths. Tests use fake audio streams and
synthetic video; no physical audio device, camera, USRP, or RF is opened.
