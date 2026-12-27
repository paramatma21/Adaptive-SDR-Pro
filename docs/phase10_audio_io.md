# Phase 10.3 — Real-time PCM capture and playback

The `AudioCapture` and `AudioPlayback` adapters in
`adaptive_sdr.multimedia.audio_io` implement the Phase 10.1 frame-source
and frame-sink contracts using optional Sounddevice/PortAudio raw streams.
They are independent of radio I/O and encoding. Importing and constructing
them does not import Sounddevice or open a microphone or speaker.
Only an explicit application call to `start()` opens the chosen device.

## Format and timing

- Default is mono, signed little-endian PCM16, 48 kHz, 20 ms per block:
  960 samples, 1920 bytes. Other supported AudioConfig sample rates,
  channel counts and frame durations remain configurable.
- The backend requests the exact configured block size, sample rate and
  channels. An unsupported device/format fails explicitly; there is no
  hidden resampler, device switch, or format fallback.
- Capture copies the bounded callback buffer into an immutable PCM16Frame.
  Sequence numbers and PTS use integer configured frame intervals. An
  invalid or dropped callback leaves a sequence gap. Driver overflow/
  unexpected-size events are observable; they cannot reconstruct unknown
  missing audio or guarantee a sample-accurate timeline across driver faults.
- Local capture time estimates the first sample from the difference between
  PortAudio's current and ADC timestamps, if valid, conservatively at least
  one frame period before the callback clock. If timing is unavailable it
  falls back to that one-period estimate. This is not a hardware-calibrated
  timestamp, and future A/V synchronization and PTT must handle capture and
  driver buffering explicitly.
- Playback uses its local enqueue time for expiry, not a remote capture
  epoch. The later jitter buffer will handle reordered arrivals, playout
  timestamps, loss concealment and clock recovery.

## Bounded buffers and callback behavior

Both adapters default to five frames (100 ms at the default frame duration).
The capacity (1–64 frames), local max age (default capacity × duration),
device index/name, and PortAudio latency hint are configurable. Capture
expiry is based on the estimated first-sample time; playback expiry is
based on local queue admission. This bounds application buffering, **not**
measured end-to-end latency or device/OS buffering.

The application never waits for a frame or speaker capacity. Short queue
operations are serialized by a lock. Callbacks use nonblocking attempts to
acquire that lock. Oldest frames are dropped when full; expired frames are
discarded, and contended callbacks are counted. Playback initializes every
output buffer to silence, then replaces it with a complete queued PCM frame
when available. This avoids reading stale/uninitialized memory during
starvation, contention, or shutdown. Playback rejects duplicate/backwards
sequence or overlapping presentation positions, rather than guessing at
reordering. Queue admission and callbacks are software low-latency methods,
not hard real-time guarantees in Python.

## Lifecycle and diagnostics

Each adapter is single-use: new → starting → active → closed, with an explicit
failed state for device errors or unexpected backend completion. Open/start
failures attempt to abort and close any acquired stream. Close discards
queued media, aborts rather than letting old output drain, and closes the
device. A failed resource release is reported and can be retried. Audio that
has already reached the hardware cannot be retroactively withdrawn.
Snapshots include callbacks, queued/accepted/delivered frames, full/expired/
contended drops, invalid callback counts, device status events, playback
silence, ordering rejections and errors. Active callback counters are
approximate snapshots; stopped counters are stable.

No file recording, automatic playback, microphone-to-speaker loopback, RF
transmission, codec, push-to-talk activation or GUI is introduced here.
The tests inject PortAudio-style fake streams and synthetic PCM byte buffers;
they require no actual microphone, speakers, webcam, USRP, or second laptop.
They exercise exact capture-to-playback PCM and timing, overflow and expiry,
contention, silence, configuration, startup failures and shutdown. A real
device test requires explicit user activation later. The existing verified
Radioconda environments and Phase 9 transport remain unchanged.
