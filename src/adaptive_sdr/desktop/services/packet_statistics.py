"""Desktop packet/error telemetry adapter over existing MAC snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

from adaptive_sdr.mac.feedback import FeedbackSnapshot
from adaptive_sdr.mac.fragmentation import ReassemblySnapshot
from adaptive_sdr.mac.health import HealthSnapshot


@dataclass(frozen=True, slots=True)
class PacketStatisticsSnapshot:
    active: bool
    pending_reliable_packets: int
    generated_acks: int
    generated_nacks: int
    received_acks: int
    received_nacks: int
    unmatched_feedback: int
    invalid_feedback: int
    abandoned_packets: int
    cancelled_packets: int
    completed_messages: int
    expired_messages: int
    conflicting_messages: int
    checksum_failures: int
    duplicate_packets: int
    rejected_packets: int
    capacity_rejections: int
    cancelled_messages: int
    probes_sent: int
    replies_received: int
    probes_timed_out: int
    ignored_health_packets: int
    reliable_ack_success_rate: float | None
    heartbeat_reply_success_rate: float | None
    last_round_trip_ns: int | None
    mean_round_trip_ns: float | None


class PacketStatisticsService:
    """Publish immutable packet/error snapshots without owning packet transport.

    Counters are copied from existing feedback, reassembly and heartbeat
    snapshots. This service does not infer packet totals or delivery from
    generated fragments; missing sources remain zero/unavailable as applicable.
    """

    def __init__(self):
        self._feedback: FeedbackSnapshot | None = None
        self._reassembly: ReassemblySnapshot | None = None
        self._health: HealthSnapshot | None = None
        self._closed = False
        self._lock = RLock()

    def update(
        self,
        *,
        feedback: FeedbackSnapshot | None = None,
        reassembly: ReassemblySnapshot | None = None,
        health: HealthSnapshot | None = None,
    ) -> None:
        if feedback is not None and not isinstance(feedback, FeedbackSnapshot):
            raise ValueError("feedback must be FeedbackSnapshot")
        if reassembly is not None and not isinstance(reassembly, ReassemblySnapshot):
            raise ValueError("reassembly must be ReassemblySnapshot")
        if health is not None and not isinstance(health, HealthSnapshot):
            raise ValueError("health must be HealthSnapshot")
        if feedback is None and reassembly is None and health is None:
            raise ValueError("at least one packet telemetry snapshot is required")
        with self._lock:
            if self._closed:
                raise RuntimeError("packet statistics service is closed")
            if feedback is not None:
                self._feedback = feedback
            if reassembly is not None:
                self._reassembly = reassembly
            if health is not None:
                self._health = health

    def snapshot(self) -> PacketStatisticsSnapshot:
        with self._lock:
            f, r, h = self._feedback, self._reassembly, self._health
            return PacketStatisticsSnapshot(
                active=any((f is not None and f.active,
                            r is not None and r.active,
                            h is not None and h.state.value != "closed")),
                pending_reliable_packets=0 if f is None else len(f.pending),
                generated_acks=0 if f is None else f.generated_acks,
                generated_nacks=0 if f is None else f.generated_nacks,
                received_acks=0 if f is None else f.received_acks,
                received_nacks=0 if f is None else f.received_nacks,
                unmatched_feedback=0 if f is None else f.unmatched_feedback,
                invalid_feedback=0 if f is None else f.invalid_feedback,
                abandoned_packets=0 if f is None else f.abandoned_packets,
                cancelled_packets=0 if f is None else f.cancelled_packets,
                completed_messages=0 if r is None else r.completed_messages,
                expired_messages=0 if r is None else r.expired_messages,
                conflicting_messages=0 if r is None else r.conflicting_messages,
                checksum_failures=0 if r is None else r.checksum_failures,
                duplicate_packets=0 if r is None else r.duplicate_packets,
                rejected_packets=0 if r is None else r.rejected_packets,
                capacity_rejections=0 if r is None else r.capacity_rejections,
                cancelled_messages=0 if r is None else r.cancelled_messages,
                probes_sent=0 if h is None else h.probes_sent,
                replies_received=0 if h is None else h.replies_received,
                probes_timed_out=0 if h is None else h.probes_timed_out,
                ignored_health_packets=0 if h is None else h.ignored_packets,
                reliable_ack_success_rate=(
                    None if f is None or f.received_acks + f.received_nacks == 0
                    else f.received_acks / (f.received_acks + f.received_nacks)
                ),
                heartbeat_reply_success_rate=None if h is None else h.success_rate,
                last_round_trip_ns=None if h is None else h.last_rtt_ns,
                mean_round_trip_ns=None if h is None else h.mean_rtt_ns,
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed