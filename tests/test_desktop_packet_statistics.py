import pytest

from adaptive_sdr.desktop.services.packet_statistics import PacketStatisticsService
from adaptive_sdr.mac.feedback import FeedbackSnapshot
from adaptive_sdr.mac.fragmentation import ReassemblySnapshot
from adaptive_sdr.mac.health import HealthSnapshot, HealthState


def feedback(**overrides):
    values = dict(
        active=True, pending=(), generated_acks=10, generated_nacks=2,
        received_acks=8, received_nacks=1, unmatched_feedback=3,
        invalid_feedback=4, abandoned_packets=5, cancelled_packets=6,
        sequencing=None,
    )
    values.update(overrides)
    return FeedbackSnapshot(**values)


def reassembly(**overrides):
    values = dict(
        active=True, inflight_messages=1, reserved_bytes=100, buffered_bytes=80,
        recent_ids=2, completed_messages=20, expired_messages=2,
        conflicting_messages=3, checksum_failures=4, duplicate_packets=5,
        rejected_packets=6, capacity_rejections=7, cancelled_messages=8,
    )
    values.update(overrides)
    return ReassemblySnapshot(**values)


def health(**overrides):
    values = dict(
        session_id="session", state=HealthState.HEALTHY, observed_ns=1000,
        probes_sent=12, replies_received=10, probes_timed_out=2,
        probes_cancelled=0, consecutive_misses=0, peer_probes_received=9,
        ignored_packets=3, pending_sequence=None, last_reply_ns=900,
        last_rtt_ns=100, mean_rtt_ns=120.0,
    )
    values.update(overrides)
    return HealthSnapshot(**values)


def test_combines_feedback_reassembly_and_health_counters():
    service = PacketStatisticsService()
    service.update(feedback=feedback(), reassembly=reassembly(), health=health())
    snap = service.snapshot()
    assert snap.active
    assert snap.generated_acks == 10 and snap.generated_nacks == 2
    assert snap.unmatched_feedback == 3 and snap.invalid_feedback == 4
    assert snap.completed_messages == 20 and snap.checksum_failures == 4
    assert snap.duplicate_packets == 5 and snap.capacity_rejections == 7
    assert snap.probes_sent == 12 and snap.probes_timed_out == 2
    assert snap.heartbeat_reply_success_rate == pytest.approx(10 / 12)
    assert snap.last_round_trip_ns == 100


def test_empty_snapshot_is_zeroed_and_inactive():
    snap = PacketStatisticsService().snapshot()
    assert not snap.active
    assert snap.generated_acks == snap.checksum_failures == 0
    assert snap.reliable_ack_success_rate is None


def test_updates_sources_independently_and_retains_latest_values():
    service = PacketStatisticsService()
    service.update(feedback=feedback(generated_acks=1))
    service.update(reassembly=reassembly(completed_messages=7))
    service.update(feedback=feedback(generated_acks=2))
    snap = service.snapshot()
    assert snap.generated_acks == 2
    assert snap.completed_messages == 7


def test_pending_reliable_packet_count():
    service = PacketStatisticsService()
    service.update(feedback=feedback(pending=(object(), object())))
    assert service.snapshot().pending_reliable_packets == 2


def test_closed_health_does_not_make_service_active():
    service = PacketStatisticsService()
    service.update(health=health(state=HealthState.CLOSED))
    assert not service.snapshot().active


def test_rejects_wrong_snapshot_types_and_empty_update():
    service = PacketStatisticsService()
    with pytest.raises(ValueError):
        service.update()
    with pytest.raises(ValueError):
        service.update(feedback=object())
    with pytest.raises(ValueError):
        service.update(reassembly=object())
    with pytest.raises(ValueError):
        service.update(health=object())


def test_close_is_idempotent_and_blocks_updates():
    service = PacketStatisticsService()
    service.close()
    service.close()
    assert service.closed
    with pytest.raises(RuntimeError, match="closed"):
        service.update(feedback=feedback())


def test_snapshots_are_immutable():
    service = PacketStatisticsService()
    snap = service.snapshot()
    with pytest.raises((AttributeError, TypeError)):
        snap.generated_acks = 9
