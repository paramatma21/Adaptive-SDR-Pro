# Phase 10.14 — Integrated H.264 video receive and playout

## Completed path

This milestone composes the existing video receive components into one
serialized receiver API:

1. Accept a MAC `ServiceIndication` from the VIDEO stream (stream ID 2).
2. Reassemble bounded H.264 access-unit chunks and validate CRC32 and SHA-256.
3. Pass only complete access units to the H.264 recovery receiver.
4. Wait for an IDR at startup and after explicitly reported transport loss.
5. Decode recovered access units to RGB24 frames.
6. Insert decoded frames into the bounded PTS scheduler.
7. Let the application poll for the next due frame and deliver it to its display
   sink.

The public entry point is
`adaptive_sdr.multimedia.video_receive.VideoReceivePipeline`.

## Loss and keyframe feedback boundary

The MAC/transport owner must call `notify_loss(first_missing_sequence,
last_missing_sequence, now_ns)` when it knows one or more complete video
frames were lost. The pipeline clears queued pre-loss display frames, resets
the scheduler's PTS anchor, and returns a `KeyframeRequest` when request
throttling permits. Corrupt access units and decoder failures also move the
recovery receiver back to WAITING_FOR_IDR; the pipeline clears queued decoded
frames in that state so pre-error pictures are not displayed afterward.

A sequence gap by itself is not classified as packet loss. Reassembly expiry
does not identify a missing complete-frame range to this pipeline; the
transport owner must report known loss explicitly.

Returned `KeyframeRequest` values are local control intent. This milestone
does not serialize or transmit them over the MAC control plane. The application
must poll `poll(now_ns)` on its display cadence and write returned RGB24
frames to its selected display sink.

## Lifecycle and boundaries

- Calls to `receive`, `notify_loss`, `request_keyframe`, `poll`,
  `snapshot`, and `close` must be serialized.
- All time arguments use one receiver-local monotonic clock.
- The pipeline is single-session and closes its decoder/recovery and playout
  resources on shutdown.
- No camera, display device, GUI, USRP, RF link, or hardware is opened.
- Native PyAV decoding is supplied by the existing H.264 decoder; deterministic
  integration tests use an injected decoder so the receive orchestration can
  be tested without native codec availability.

## Validation

Run `tests/test_video_receive.py`, then the complete test suite in both
`asdr-sdr` and `asdr-ai`. Tests cover MAC indication reassembly through
decode and scheduling, startup IDR requests, explicit transport-loss recovery,
stale playout clearing, incomplete access-unit isolation, wrong-stream
rejection, and shutdown behavior.
