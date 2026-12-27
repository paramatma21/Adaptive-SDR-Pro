# Phase 9.11 — Adaptive retransmission timeouts

Use one `AdaptiveTimeoutEndpoint` per established local session. It owns
the Phase 9.10 bitmap ACK, sliding-window ARQ, feedback and fragmentation
components. Previous fixed-timeout endpoints remain available and retain
their behavior. No wire formats, PHY settings, AI models or hardware
interfaces change.

## Timing estimator

`RtoEstimator` maintains a local smoothed RTT (SRTT), variation (RTTVAR),
last sample and bounded base retransmission timeout (RTO), in integer
nanoseconds. The estimator starts from the existing ArqConfig.retry_timeout_ns.

| Setting | Configurable default |
| --- | --- |
| Initial RTO | 250 ms |
| Minimum RTO | 50 ms |
| Maximum RTO | 2 seconds |
| Clock granularity contribution | 1 ms |
| SRTT smoothing | 1/8 |
| RTT variation smoothing | 1/4 |
| Timeout backoff factor | 2 |
| Maximum packet attempts including initial | 5 (existing ARQ config) |

On the first positive RTT sample R:

    SRTT = R
    RTTVAR = floor(R / 2)

Update later samples using previous SRTT and nearest-integer rounding:

    RTTVAR = round((3 * RTTVAR + abs(previous_SRTT - R)) / 4)
    SRTT = round((7 * previous_SRTT + R) / 8)
    RTO = clamp(SRTT + max(clock_granularity, 4 * RTTVAR), min_RTO, max_RTO)

The variation update must precede the smoothed RTT update. If a sample
equals zero (e.g. simultaneous simulator timestamps), it is skipped
rather than fabricating a positive measurement. Malformed, unmatched,
foreign, stale and negative feedback never contributes samples.

Only ACKs of original first-attempt packets contribute RTT samples; ACKs
after any retransmission are ambiguous and excluded. For a valid bitmap
with multiple freshly acknowledged original packets, select at most one
positive sample: the shortest release-to-ACK elapsed interval among those
eligible packets. This avoids overweighting correlated acknowledgements
and reduces earlier-packet coalescing delay bias. Re-acknowledged retired
bits are not samples. This policy does not subtract peer processing or
scheduling delays, and cannot measure pure RF propagation time.

## Retransmission behavior

Every newly released reliable packet starts with the current estimated base
RTO. Queued/prepared packets have no retransmission clock until initial
release. Preserve existing outstanding packet deadlines when another
packet's ACK changes the estimator. Updated values apply at future release
and retry events.

Track both the normal timeout deadline and the effective next deadline.
A missing-packet NACK may accelerate the effective deadline under the
existing retry spacing. If a retry happens before the normal deadline,
it is an accelerated gap repair, not a timeout, and it does not double
the packet's RTO. Capacity NACKs retain the normal deadline.

For each genuine timeout-driven retry, double that packet's previous RTO
and compare it to the current base estimator, clipping to the maximum.
For an accelerated retry, do not double, but use at least the current
base estimator and previous packet RTO. Then restart both deadlines for
the retry. This is per-packet backoff; multiple timeouts in one burst do
not globally multiply every other packet's RTO. New packets continue to
use the measured base estimator; during sustained loss with no eligible
ACKs, that base retains its last valid estimate.

The existing maximum attempt budget, terminal reassembly rejection,
selective-repeat behavior, slot limits, ACK batching, and cancellation
semantics remain in effect. ACKs are applied before expiry if the caller
delivers them before the corresponding poll resolves failure. The
bitmap flush timeout must be shorter than the configured minimum RTO;
application scheduling and transport should provide additional margin.
Existing receiver reassembly deadlines are independent of RTO and may
still cause terminal failures during prolonged loss or delayed delivery.

Local timestamps are packet release/generation to feedback processing,
not actual USRP transmission times. Call poll regularly with nondecreasing
monotonic timestamps and promptly transport all returned packets. No
synchronization of peer clocks is required. Neither this estimator nor
the heartbeat RTT measures instantaneous SNR/SINR or guarantees file
delivery. The PACKETS_ACKNOWLEDGED outcome remains packet-admission
evidence, not a final application-level receipt.

A snapshot exposes current SRTT, RTTVAR, latest sample, base RTO, sample
count, skipped ambiguous/zero/correlated samples, feedback group count,
normal-timeout and accelerated-retry counts, and the existing bitmap,
window and ARQ telemetry. Per-packet snapshot exposes current packet RTO
and natural/effective timeout deadlines. A new session starts with the
initial estimate and fresh counters. No new session is initiated by
timing adaptation.

## Verification

Focused tests check estimator arithmetic, min/max clipping, first-sample
application, unchanged existing deadlines, one-sample bitmap grouping,
per-packet exponential backoff, attempt exhaustion, ambiguity and zero
time rejection, NACK pacing versus genuine timeout, mixed bitmap samples,
invalid feedback, reset, and actual bidirectional QPSK/repetition OFDM
simulation. The OFDM test deliberately drops a bitmap ACK and recovers
using the learned timeout. Its timestamps are synthetic for deterministic
state-machine verification, not measured real-world latency.

Run `python -m pytest tests/test_mac_adaptive_timeout.py -v` with src on
PYTHONPATH, then the cumulative tests in both installed project environments.

Next approved milestone: Phase 9.12 — Bidirectional TDD scheduling.
