# Phase 10.9 — Webcam-free video sources and optional region sharing

The approved Phase 10 prerecorded/synthetic-video and optional live-screen
source milestones are implemented together after the additional voice
packetization, jitter, and playout milestones. The original feature scope
is preserved. The bidirectional voice simulation also now exercises the
full receive-to-speaker path in each direction (see tests below).

## Video sources

All sources return the Phase 10.1 immutable packed top-down RGB24Frame
format with its VideoConfig and FrameStamp. Default format remains
320 × 240, 15 fps, with a future H.264 encoder target of 200 kbit/s.
The bitrate does not limit or describe the uncompressed RGB source.

| Adapter | Input | Behavior |
| --- | --- | --- |
| SyntheticVideoSource | Original deterministic moving bars and a marker | No device or file needed |
| PrerecordedVideoSource | Explicitly selected existing local video file | First video track only, read incrementally with PyAV |
| ScreenVideoSource | Explicit selected desktop rectangle | Opt-in platform capture using Pillow ImageGrab |

The local file adapter supports MP4/M4V, MOV, AVI, MKV/WebM, MPEG/TS and Y4M
containers if their video codec is available in the installed PyAV build.
It selects the corresponding demuxer and restricts protocols to local files.
It does not read network URLs, open a webcam, accept playlists, automatically
loop, decode the audio track, or upload the selected file. Untrusted files
still go through a native decoder; this is not a decoder sandbox.

File replay uses source presentation timestamps normalized to the first
frame. It repeats or omits frames to match the configured fixed output rate.
Non-increasing or absent source timestamps use a monotonic fallback based
on the source average rate where available. Conversion is cached for
repeated output frames. The source preserves display aspect ratio by
letterboxing the decoded raster into the configured RGB target (rotation
metadata, anamorphic sample aspect ratios and color-management workflows
are not yet implemented). At EOF, playout stops instead of silently
restarting. The output PTS is the configured rational-rate timeline; the
capture timestamp refers to the local replay/acquisition observation,
not the original recording date.

An explicit rectangular region is required for screen sharing. The
adapter allows signed desktop coordinates for multimonitor configurations
and validates the returned image dimensions. The OS/Pillow backend may
internally capture a larger virtual desktop before cropping; only the
selected region is returned to the application. Screen dimensions,
DPI/multimonitor behavior, permissions and capture throughput must be
verified on the real Windows laptop later. There is no real screenshot
taken by these tests and no saving, transmitting or automatic sharing by
the source adapter itself.

## Scheduling, resource limits and lifecycle

- An explicit start() opens the selected backend and starts one producer
  thread; construction/import opens no device or file. For deterministic
  simulation start(background=False) and call service() at local deadlines.
- Integer rational-rate frame boundaries avoid cumulative rounding drift.
  The worker skips elapsed slots following a scheduling stall rather than
  generating a burst of old video.
- A single latest-frame slot is maintained. read() consumes it without
  waiting for acquisition or native decoding. New frames overwrite old
  ones; frames older than the default 250 ms local age limit expire.
  A slow acquisition is also dropped if it exceeds that age.
- File decoding keeps the current frame and at most one look-ahead frame
  plus the cached converted raster. Each acquisition slot advances at
  most 64 decoded frames by default (configurable 1–256); if it cannot
  catch up within the budget, it emits no stale output for that slot.
  Native decoder buffers and wall-time per decode are library-dependent.
  Decoded frames above 7680 × 4320 pixels of total area are rejected
  after decode; this cannot constrain allocations internal to a native
  decoder of an untrusted file.
- Snapshots report lifecycle, frame counts, overwritten/expired frames,
  skipped slots, unavailable slots, timestamp repairs, decode budget
  hits, and errors. Live producer counters are approximate.
- close() stops delivery, joins the worker and releases the source.
  Explicitly close even after EOF or failure. Native capture/decode
  can block inside OS/library calls; there is no hard-real-time or forced
  thread-termination guarantee. Sources are single-use.

## Example (local source only)

```python
from adaptive_sdr.multimedia.video_sources import SyntheticVideoSource

source = SyntheticVideoSource()
source.start()
try:
    # Poll from the application loop. None means no ready frame yet.
    rgb = source.read()
finally:
    source.close()
```

Use PrerecordedVideoSource(path) for an explicitly selected local file;
use ScreenVideoSource((left, top, right, bottom)) only when the user
explicitly chooses to capture that region. The exact same RGB24 source
contract can feed the upcoming H.264 codec. Encoding, video
packetization, receive playback, A/V synchronization and on-air tests
are separate later milestones. No dependency installation or RF
configuration change is introduced; Pillow and PyAV were already part
of the verified SDR environment. Optional backend imports remain lazy.

## Tests

Deterministic tests cover lazy acquisition, reproducible moving patterns,
fractional frame rate boundaries, local age/skip/drop behavior, single-slot
memory, background lifecycle and nonblocking reads, fake local decoding
with timestamp-based upsampling/downsampling, malformed timestamps,
budgeted catch-up, EOF, aspect ratio and fake region capture. A native
PyAV test reads a temporary generated three-frame Y4M video (no external
media, camera or microphone). It skips explicitly in environments without
PyAV and is expected to run in the installed asdr-sdr environment.

A separate native bidirectional voice simulation sends three Opus access
units in each direction through the existing TDD/OFDM/MAC voice path,
intentionally loses the middle frame of each spurt, and verifies decoded,
PLC, decoded delivery into simulated PortAudio output. The opposite
speaker stays silent and no voice ARQ is generated. It verifies token
switching and end-of-spurt shutdown using the playout scheduler. Physical
USRP, microphone and speaker tests remain unperformed.
