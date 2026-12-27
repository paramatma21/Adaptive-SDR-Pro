# Phase 10.11 — H.264 keyframe recovery and video error resilience

This milestone adds a receiver recovery controller, a rate-limited keyframe
request object, duplicate request suppression at the sender, and a forced
IDR response in the existing libx264 encoder.

## Recovery behavior

- Startup waits for an IDR. Non-IDR access units are discarded until one
  arrives, and a keyframe request is returned to the application.
- A transport/reassembly layer reports a known missing frame range through
  VideoRecoveryReceiver.notify_loss(first_missing, last_missing, now_ns).
  The decoder is closed and its reference state discarded. Non-IDR frames
  are dropped until a fresh IDR arrives.
- Invalid Annex B framing, disagreement between the NAL type and the
  outer keyframe flag, and decoder errors trigger the same recovery path.
- Late, duplicate and out-of-order video units are dropped.
- Keyframe requests are rate-limited (500 ms by default) to prevent a
  damaged link from creating a feedback storm.
- KeyframeRequestResponder deduplicates request IDs for one media session
  and calls H264Encoder.request_keyframe(). The encoder forces the next
  submitted frame to be an IDR with repeated SPS/PPS headers.
- A natural sequence gap alone is not treated as packet loss. Live
  capture can intentionally skip source slots; the future video
  reassembler must report actual missing access units explicitly.

## API

The receiver side calls VideoRecoveryReceiver.decode(encoded_access_unit,
now_ns). When result.request is not None, the application can pass
result.request.to_dict() to the future reliable MAC control route.

The reassembler reports confirmed loss with notify_loss. The sender
reconstructs a KeyframeRequest from the validated control payload and
passes it to KeyframeRequestResponder.handle. The responder assumes that
the caller has authenticated and authorized the peer and validated the
session. Reset it when a new media session begins. Codec and receiver
calls must be serialized.

KeyframeRequest is a local serializable control intent, not yet an on-air
MAC message. The sender responder does not itself open a network or radio.

## Verification

tests/test_video_recovery.py exercises startup gating, packet-loss
notification, corrupted access units, decoder exceptions and restart,
IDR recovery, request throttling and deduplication, stale frames, and
source-sequence gaps. tests/test_h264_codec.py verifies the forced-IDR
encoder path and its native PyAV integration. The PyAV native test skips
when PyAV is absent; the Windows verification must require a real
libx264/PyAV forced-IDR check.

This is software-level recovery. It does not yet implement video
packetization/reassembly, MAC control transport, retransmission of video,
receiver display, or live USRP streaming.
