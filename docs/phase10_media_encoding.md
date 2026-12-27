# Phase 10.20 — Coordinated Audio/Video Capture-to-Codec Session

## Purpose

MediaEncodingSession composes the Phase 10.19 coordinated capture pair with
the existing persistent Opus and H.264 encoders. A single service call reads
one nonblocking capture batch and independently encodes whichever tracks
have a frame available.

## Behavior

- Requires the Opus encoder configuration to match the audio capture source
  and the H.264 encoder configuration to match the video capture source.
- Starts the shared-timeline capture session as one operation.
- Preserves each captured frame's sequence, PTS, duration and capture stamp
  through the existing codec contracts.
- Returns immutable tuples of encoded Opus and H.264 access units. H.264 may
  buffer input and return no output until a later service call or flush.
- Missing audio or video frames are independently permitted; one track does
  not block the other.
- flush() stops capture and drains both codecs. close() releases capture and
  codec resources without implicitly transmitting or flushing data.
- Codec/capture errors move the wrapper into FAILED; sessions are single-use.

## Boundaries

This milestone ends at encoded access units. It does not packetize media,
submit MAC requests, transmit, receive, play media, open an SDR, or create a
GUI. Existing voice/video transports and MAC services remain separate.

## Validation

The focused tests use deterministic fake capture and codec adapters. Existing
native Opus/H.264 tests remain responsible for validating the actual codecs.
No sound device, camera, display, USRP or RF hardware is opened.
