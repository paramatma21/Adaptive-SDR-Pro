# Phase 10.13 — Decoded video buffering and frame scheduling

## Scope
- Adds a device-independent bounded buffer for decoded RGB24 video frames.
- Schedules frames against their relative presentation timestamps (PTS) using a receiver-local monotonic clock and a configurable target delay.
- Allows startup reordering to establish the earliest PTS anchor before playback begins.
- Rejects duplicate, stale, out-of-order-after-playout, and format-changing frames.
- Expires queued frames by local arrival age and bounds memory by frame count.
- If polling falls behind, drops older due frames and emits at most the newest due frame; it never bursts a backlog to catch up.
- Exposes counters and the next presentation deadline for application integration.

## Clock boundary
FrameStamp.captured_ns belongs to the sender's local monotonic clock and is never compared with the receiver clock. The scheduler maps relative PTS to local deadlines from the earliest startup frame's arrival. Calls to push, poll, snapshot, and close must be serialized.

## Integration boundary
The scheduler accepts decoded RGB24Frame objects. H.264 decoding and keyframe recovery remain in the existing codec/recovery layer. Display-device integration, worker-thread lifecycle, cross-peer clock synchronization, and RF/USRP transport are outside this milestone.

## Validation
Run the focused test module and then the full project test suite in both supported Python environments. Tests cover target delay, PTS spacing, startup reordering, duplicates, bounded capacity, late/expired frames, catch-up dropping, format consistency, monotonic time, and close behavior.
