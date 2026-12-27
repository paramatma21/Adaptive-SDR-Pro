# Phase 10.1 — Unified real-time multimedia architecture

This milestone defines local application contracts shared by the future
capture, encoding, transport and playback implementations. It introduces no
new runtime dependency, device access or RF transmission.

## Initial configurations

| Track | Default | Local admission age limit |
| --- | --- | --- |
| Audio | PCM16LE, 48 kHz, mono, 20 ms (960 samples / 1920 bytes), Opus target 24 kbit/s | 100 ms |
| Video | Packed RGB24, 320 × 240, 15 fps, H.264 target 200 kbit/s | 250 ms |

Configurations are immutable during a media session. Rates and dimensions are
configurable within the validated bounds. The bitrates are encoder targets for
future implementations, not measured SDR link throughput or latency guarantees.
Audio-only sessions do not require a camera. No source or sink is opened
automatically.

## Frame and lifecycle contracts

- `FrameStamp` uses per-track sequence numbers, a relative presentation timeline
  (PTS and duration in integer nanoseconds), and a **local monotonic**
  capture clock. Capture clocks are not comparable across peer computers.
  Sources using a common session timeline may provide a PTS offset.
- Audio timestamps have exact frame periods. Video calculates consecutive
  rational-rate frame boundaries instead of accumulating rounded frame periods.
- `PCM16Frame` and `RGB24Frame` require immutable, exact-size raw buffers.
  `EncodedFrame` carries an Opus or H.264 access unit, format, timestamp
  and keyframe metadata. This contract checks metadata and size, **not**
  codec bitstream validity. Codec implementations and on-air framing follow.
- `MediaSession` has new, active and closed states. Transmit tracks start
  disabled and require an explicit enable operation. Frames captured before
  the current enable transition are rejected, including delayed encoder output.
  Each track keeps separate sequence/PTS history across disable/re-enable.
- Admission consumes valid timeline positions even when frames are dropped.
  Dropped frames cannot later be resubmitted as fresh frames. Stale,
  out-of-order, oversized, disabled and closed-frame outcomes are counted.
  READY grants permission for subsequent packetization, not guaranteed delivery.
  A future queue/scheduler must continue to enforce the returned deadline
  and flush pending media when a track is disabled.
- Calls to the local session must be serialized. Reconfiguration, distributed
  clock recovery, playout buffering, and push-to-talk control are later work.

## Integration with Phase 9

| Media route | MAC stream | Delivery | Existing QoS class |
| --- | --- | --- | --- |
| Audio | 1 | Best effort | Voice |
| Video | 2 | Best effort | Video |
| Control | 3 | Reliable | Interactive |

Stream 4 stays available for existing bulk traffic.

`MediaMacBudget` derives a bounded SDU size from the negotiated PDU length,
existing sequenced-frame overhead and permitted fragment count. A 512-byte
PDU with the current 96-byte overhead permits a 416-byte SDU with the
default one-fragment budget. Any future media header must fit inside that
SDU budget. Large encoded access units must be packetized first; the
architecture does not silently fragment them or bypass MAC credit admission.
`request` wraps already-packetized bytes in the unchanged
`ServiceRequest` contract. `receive` identifies the stream in an existing
`ServiceIndication`; media wire parsing is not yet implemented.

Generic source, sink, encoder and decoder protocols let later live, file and
synthetic adapters use the same interfaces.

## Validation

The tests cover format bounds, exact frame sizes, timestamp drift, lifecycle
and enable gating, deadlines, ordering, MAC geometry and routing, including
submissions through the actual existing flow-control and QoS path.
This is a software foundation, not a live multimedia or USRP hardware test.
