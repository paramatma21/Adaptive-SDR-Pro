# Phase 17.5 — Real-time processing optimization

## Target

Optimize the decoded-video playout scheduler's hot queue path without changing
frame ordering, PTS deadlines, queue capacity, late/expired-frame policy, or
the one-frame-per-poll contract.

## Changes

- Cache the queue's PTS/sequence ordering and reuse it while the queue is
  unchanged. Push, expiry, poll removal, reset, and close invalidate the cache.
- In `poll()`, exploit the existing PTS ordering: inspect only the due prefix
  and stop at the first future frame, rather than building a second list by
  scanning every queued frame.
- Preserve catch-up behavior: when several frames are due, emit only the
  newest due frame and count earlier due frames as dropped.

The optimization is confined to the software video playout scheduler. It
does not change codecs, media formats, RF framing, MAC reliability, or GUI
behavior.

## Validation

Validation is pending. Run the focused video scheduler regression tests and
the new Phase 17.5 tests on Laptop 1:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -v tests/test_video_playout.py tests/test_phase17_realtime_processing.py
```

A passing software test run validates behavior, not measured real-time
deadlines on a particular CPU or hardware platform. Performance improvement
should be quantified with a repeatable benchmark before claiming a numeric
speedup.
