# Phase 10.5 — Two-peer push-to-talk floor control

This milestone implements half-duplex **application speech-floor** control
on top of the existing Phase 9 connection, flow control, TDD and ARQ layers.
It does not introduce a second RF scheduler. Control/feedback messages
continue to use the existing radio schedule while application speech is
authorized in only one direction at a time.

## Ownership and control

Create exactly one PttController at each endpoint of an established
ConnectionSession. Its MAC initiator is the fixed floor coordinator;
there is no independent election or automatic failover. Each talk request
has a nonzero monotonically increasing owner-specific FloorToken. A
versioned 44-byte PttControl includes the established connection ID,
source/destination addresses, control kind, and talk-spurt token.

| Message | Purpose |
| --- | --- |
| REQUEST | Follower asks coordinator for the floor |
| GRANT | Coordinator reserves the floor for one owner |
| READY | Peer confirms a grant; coordinator waits for this before its own speech |
| DENY | Request is rejected; button release and fresh press are required |
| RELEASE | Owner disables speech and cancels/releases its token |
| RELEASE_ACK | Coordinator or follower acknowledges the corresponding release |
| REVOKE | Coordinator requests the remote owner stop; floor remains reserved |

The follower only activates its speech gate on a matching grant while its
button is still held. The coordinator also waits for peer READY before
activating its own speech. Simultaneous requests are resolved by which
reservation the coordinator serially processes first. A busy/denied
held button is never automatically promoted into a later grant.

A release disables local PCM admission immediately, before sending any
control. Stale grants cannot activate a canceled or expired request.
Duplicates are idempotent; high-water tracking prevents a canceled request
or a released coordinator grant from being revived by reordering.
Each local endpoint uses its own monotonic clock; no peer-clock timestamp
is used to establish permission.

## Timeout and delivery behavior

Defaults: a 2-second request timeout, a 30-second maximum talk interval,
250 ms application control retry interval and at most 8 retries after an
initial control, all configurable. The sender's talk deadline gates
speech admission even when the next timer poll has not yet happened.
The receiver also bounds its local receive-grant window. Repeated grants
do not extend an active talk interval.

If the coordinator's remote reservation expires, it revokes and **keeps
the floor reserved** until a matching RELEASE arrives. Receipt of a
timeout is not proof the remote speaker has stopped. A lost release or
acknowledgement is retried with the same token. Retry exhaustion can leave
the session safely blocked rather than falsely reassigning the floor.
Permanent loss requires closing both old endpoints and explicitly
establishing a fresh MAC connection; do not instantiate replacement
controllers inside the same live MAC session.

Calls to press, release, poll, on_indication, receive and close return
bounded tuples of PttControl values. The application submits them through
PttControl.request(MediaMacBudget, local_request_id, now_ns). This wraps
the 44-byte message in the existing **reliable stream 3 / interactive QoS**
service. FlowController still enforces credit, queue limits, fragmentation
and ARQ. Each submission has a distinct caller-allocated MAC request ID;
retries retain the application token. A successful submit is not proof of
peer delivery. Call poll periodically and pass only session-validated
MAC ServiceIndication objects to on_indication. Control packets re-use the
existing MAC session protection, not cryptographic peer authentication.

## Voice gating

PttVoiceCodec accepts the controller and persistent Opus encoder/decoder.
It checks the exact configured PCM frame and the current transmit grant
**before** compression. The estimated capture time must follow the grant
and meet the existing audio age limit. It resets codec history for a new
talk spurt, preserves frame metadata, and uses MediaSession admission
to reject stale and backwards frames. Output PttAudioUnit carries the
current token, encoded frame, and local sender deadline. Recheck eligible
immediately before future packetization/queue admission. The peer checks
the active receive token and configured format before decoding, resetting
decoder history for a new talk spurt.

The token/deadline wrapper is currently an in-memory interface, not the
future on-air audio packet format. Audio packetization, jitter buffering,
queue cancellation, playout and the GUI button binding are later
milestones. A release cannot recall audio already transmitted or played;
the receiver drops obsolete tokens once its floor state changes. PTT
does not itself open/close microphones or speakers; any local capture must
be explicitly authorized, and physical device/driver buffering needs
validation for a real privacy-sensitive talk switch.

## Verification

- Unit tests cover control serialization, simultaneous presses, delayed
  requests/grants/releases, duplicate delivery, bounded retries, local
  deadline gating, separate clock epochs and fail-closed session teardown.
- Fault-injection tests use 35 deterministic seeds with message loss,
  duplication and reordering and check that no two talk gates overlap.
- A native Opus software test alternates both directions using in-memory
  PCM frames, checking token and frame metadata. No audio device is opened.
- MAC integration checks actual flow credit, reliable stream-3 QoS, and
  receiver reassembly. A bidirectional TDD/OFDM test carries control messages
  through the real existing PHY and MAC reference stack and recovers from
  an intentionally dropped DATA/control SDU using ARQ. Its media frames
  are not yet transmitted as on-air audio packets.

No new dependency, SDR hardware setting, RF transmission, or change to
the verified MAC modules is introduced by this milestone.
