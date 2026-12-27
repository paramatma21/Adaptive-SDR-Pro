# Phase 9.12 — Bidirectional TDD scheduling

A deterministic half-duplex time-division duplex (TDD) schedule allocates
non-overlapping transmit opportunities to the Phase 9.3 initiator and
responder. It can carry connection establishment, heartbeat, DATA, ACK/NACK
and other control packets through the existing addressed OFDM simulation
port. No on-air packet format or existing radio, PHY, AI or ARQ settings
are changed. This is a software reservation mechanism, not hardware
clock synchronization or timed UHD streaming.

## Shared time plan

Both peers must use an identical plan and a common schedule-time
reference, including the same epoch and complementary roles. A local
monotonic clock cannot be compared directly with an unrelated remote
monotonic clock; in simulation both use one logical timebase. Real
deployment requires a verified common clock or synchronized mapping,
timed TX/RX operations and measured switching/propagation margins.
No automatic synchronization is inferred from a MAC handshake.

Default configurable schedule:

| Phase | Duration | Initiator | Responder |
| --- | ---: | --- | --- |
| Initiator slot | 10 ms | TX | RX |
| Guard | 1 ms | Guard | Guard |
| Responder slot | 10 ms | RX | TX |
| Guard | 1 ms | Guard | Guard |

Total period: 22 ms with 20 ms of nominal active slot time (about 90.9%
of the schedule; this is not application throughput). Slot durations can
be asymmetric. Each duration must be positive; an epoch before which
both endpoints are IDLE is configurable. All intervals are half-open:
start included, end excluded. The active TX roles are complementary;
guard intervals allow neither role to transmit. Default guard length is
a simulation parameter, not a calibrated USRP turnaround requirement.

`TddPlan.slot_at(now_ns)` returns frame index, phase, boundaries and
owner. direction_at gives IDLE, TX, RX or GUARD for a role. next_tx_slot
returns the current owned slot if still open or the next owned slot.
contains_tx / contains_rx check that an entire interval lies within
one appropriate active slot, with no boundary crossing.

## Burst reservation and actual sample count

`TddScheduler(plan, role)` owns one local reservation cursor. Create
exactly one scheduler per physical endpoint; callers serialize calls.
reserve(sample_count, sample_rate_hz, now_ns) calculates the airtime in
integer nanoseconds:

    airtime_ns = ceil(sample_count * 1e9 / sample_rate_hz)

It places the burst at the earliest feasible time not before either
the request timestamp or the end of the endpoint's previous reservation.
If the remaining slot cannot fit the entire burst, defer to the next own
active slot. Reject a burst longer than the full slot rather than
splitting IQ across guard intervals. This is constant-time scheduling
without iteration across arbitrarily many future empty frames.
Reservations do not automatically transmit or own a queue, and abandoned
reservations leave unused airtime rather than being reused.

The reservation records the exact time interval, role, slot, sample count
and rate. fits_actual_start checks that the full burst would fit its
reserved interval; a missed reservation must not be transmitted late
into a different reservation or guard. The snapshot reports reservations,
deferrals, reserved airtime, total wait time and oversized rejections.
It reports planned, not measured airtime.

`TddScheduledPort` wraps the existing AddressedMacPort and a local
TddScheduler. prepare(packet, phy_sequence, modulation, coding, now_ns)
encodes an actual OFDM IQ burst (including preamble and coding overhead),
then reserves time using its length and fixed port sample rate. It returns
ScheduledBurst (packet, PHY profile, read-only IQ and exact reservation).
The caller transports the IQ during its reserved interval; there is no RF
transmitter in this reference implementation.

receive(iq, noise_variance, start_ns, received_ns) first computes the
entire received sample interval. It rejects an interval outside the peer's
active TX slot, before burst completion, overlapping a previously admitted
receive interval, or with a backwards observation clock. Then it performs
the actual OFDM decode and existing MAC CRC/address admission, and rejects
packets from any peer other than the configured remote address. No
broadcast transmit or receive is enabled in this point-to-point adapter.

## Protocol integration and timing limitations

A simulator can send the four handshake control frames in their assigned
roles, then transport independently generated bidirectional data and
feedback using the same TDD plan. Retain the Phase 9.11 adaptive timeout
and sliding-window logic; feedback packets wait for the associated
receiver's next TX slot. The existing ARQ timers are release/generation-
based and include pending TDD reservation delay. They do not use a real
radio TX-completion timestamp. The current caller must bound its release
burst/backlog and choose timeout/bitmap/heartbeat parameters that tolerate
turnaround, queueing, the TDD period and processing. The later integrated
scheduler must account for those delays; over-queuing an active send
window across many slots may create avoidable timeout/retry events.

This stage does not implement negotiated TDD profiles, over-the-air epoch
alignment, dynamic direction assignment, automatic hardware retuning,
packet scheduling priorities, credit/congestion control, concurrent
full-duplex RF or measured hardware throughput. Both peers must have
compatible sample rate, address, PHY profile and schedule configuration.

## Verification

Tests check exact boundaries with an asymmetric plan/epoch, role
complementarity, airtime rounding, exact fits, deferral and oversize
rejection, hundreds of randomized non-overlapping reservations, invalid
timing, and wrong peer/direction/guard receive rejection. The actual
QPSK/repetition OFDM test transports the four connection control frames,
then queues data in both directions, deliberately drops one allocated
data burst, recovers via existing adaptive ARQ and bitmap feedback, and
checks exact payload reconstruction and disjoint reserved intervals
at deterministic 35 dB AWGN. Time is synthetic and no USRP is required.

Run `python -m pytest tests/test_mac_tdd.py -v` with src on PYTHONPATH,
then the cumulative tests in both installed project environments.

Next approved milestone: Phase 9.13 — Fast channel-quality feedback.
