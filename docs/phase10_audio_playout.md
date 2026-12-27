# Phase 10.8 — Deadline-driven audio playout and device integration

The receive path now connects the validated Phase 10.6 voice MAC indication,
the Phase 10.7 adaptive jitter buffer and persistent Opus decoder, and the
Phase 10.3 PortAudio PCM playback adapter. AudioPlayoutScheduler opens the
selected speaker only on explicit start(); no capture, RF, camera access,
or physical speaker activation is needed in its tests.

## Scheduling and latency

- The default background worker sleeps on a condition variable until a
  packet/control notification, the next local jitter deadline, or a
  configurable health-check interval (default 5 ms). Windows timer and
  OS scheduling granularity can exceed this requested interval.
- Each worker iteration polls at most one due frame; after a stall, the
  jitter buffer skips obsolete positions instead of burst replaying audio.
- The default speaker queue holds at most two frames (configurable 1–4).
  Its maximum local enqueue age is one frame. A timed write also expires
  at the earlier of the next jitter slot and the local receive-grant
  deadline. At the default 20 ms frame duration, the output queue can
  therefore wait less than 20 ms for an output callback. This does not
  change Phase 10.7's adaptive target or guarantee measured latency.
- The worker checks token and frame eligibility again after decoding.
  PortAudio callbacks use the same local clock to enforce the absolute
  deadline without acquiring application locks or calling the decoder.
  Starved, expired, and contended callbacks emit silence. A queued frame
  does not count as delivered until copied into the output buffer.
- The callback cannot retract audio already supplied to PortAudio or the
  device. Device buffering, sample-clock drift, hardware latency and
  scheduling jitter need later physical measurement; no hard-real-time
  guarantee, resampler, echo cancellation or clock-rate servo is claimed.

## Application ownership

Construct with an AudioJitterBuffer whose VoiceReceiver and persistent
decoder match the endpoint's PttController. The scheduler owns its
AudioPlayback and exclusive jitter operations; the decoder, MAC, PTT
controller and transport remain owned by the application.

```python
playout = AudioPlayoutScheduler(jitter, device=None)
playout.start()   # explicit activation; default speaker, low-latency hint
try:
    # Incoming validated voice MAC indication:
    rx_result, admission = playout.receive(indication)

    # Existing MAC/control/TX/timer operations sharing the same controller:
    with playout.serialized() as now:
        controls = controller.on_indication(control_indication, now)
        # Submit returned controls using the existing MAC service.
        # Do not wait for RF/device I/O while holding this lock.
finally:
    playout.close()
    decoder.close()
```

Use the same receiver-local monotonic clock for MAC indication arrival,
controller construction/operations and the scheduler. All external
access to the shared PTT/receiver/codec gate must be inside serialized()
while running (do not share this receive decoder with immediate decoding).
Sample the clock after entering the lock; do not pass a stale timestamp
captured on a different thread. serialize short control/voice operations;
no blocking radio I/O or lifecycle operation inside that context.
Alternatively push() accepts an already validated ReceivedVoice when
receiver admission was serialized. The application remains responsible for
periodically polling the PTT controller and transmitting returned controls;
the scheduler does not consume them or generate new request IDs.

On receive-token loss/change, the scheduler flushes the playback queue
and resets the sink ordering timeline so a new spurt can start at a lower
sequence. serialized() synchronizes this change before releasing the lock;
the worker also rechecks it on each pass. The exact local grant expiry is
enforced at callback time even if the worker is delayed. A control event
that has not yet been received cannot revoke previously authorized speech,
and there is an inherent race with an already running device callback.

For deterministic simulations start(background=False) and call service()
explicitly. service() is prohibited while the background worker owns
scheduling. Unexpected decoder or device failure stops admission, flushes
the queue, aborts/closes the device and closes the jitter buffer. close()
joins the worker, is retryable if native close failed, and must precede
closing the externally owned decoder. Native driver start/stop may block;
there is no forced thread termination. No automatic device restart or
device switch is performed.

Snapshots expose scheduler ticks, queued decoded/PLC/silent frames,
eligibility/deadline rejections, queue flushes, maximum observed deadline
lateness, device state and existing jitter/callback counters.

## Scope and tests

The existing untimed AudioPlayback.write(frame) interface is preserved.
New write_timed and flush methods enforce per-frame expiration and atomic
discard/reset, and PttController exposes the exclusive receive deadline.
No dependencies, RF configuration, MAC protocol, or earlier PHY algorithms
are changed.

Tests inject PortAudio-style output streams and a local controllable clock,
checking reorder, concealment and corruption handling, timed expiry,
short queues, release/new token, delayed scheduling/decoding, device and
decoder failure, background worker wake/stop and shutdown. A native Opus
test passes actual compressed speech through VoiceReceiver, jitter and a
simulated PortAudio callback, including native PLC. The physical device
and over-the-air tests are still pending.
