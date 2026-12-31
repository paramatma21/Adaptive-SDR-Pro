import pytest

from adaptive_sdr.intelligence.advanced_controller import (
    AdvancedAIController, ChannelState,
)


def state(seq=1, time=1.0, snr=20.0, ber=0.001, loss=0.01, **kwargs):
    return ChannelState(seq, time, snr, ber, loss, **kwargs)


def test_missing_feedback_is_safe_and_explicit():
    decision = AdvancedAIController().decide(1.0)
    assert decision.modulation == "BPSK"
    assert decision.coding == "repetition"
    assert not decision.reliable
    assert decision.feedback_sequence is None


def test_feedback_drives_modulation_rate_and_media_budget():
    controller = AdvancedAIController()
    for i, snr in enumerate((24, 25, 26, 25, 27), 1):
        controller.update_feedback(state(i, float(i), float(snr), 0.0001, 0.001))
    decision = controller.decide(5.1)
    assert decision.feedback_sequence == 5
    assert decision.modulation in ("QPSK", "16QAM")
    assert decision.transmission_rate_factor >= 0.5
    assert sum(decision.multimedia_bps.values()) >= 0
    assert decision.reliable


def test_poor_channel_selects_robust_profile():
    controller = AdvancedAIController()
    controller.update_feedback(state(snr=3, ber=0.1, loss=0.3))
    decision = controller.decide(1.1)
    assert decision.modulation == "BPSK"
    assert decision.coding == "repetition"
    assert decision.channel_class in ("poor", "outage")


def test_feedback_rejects_replay_and_non_monotonic_time():
    controller = AdvancedAIController()
    controller.update_feedback(state(2, 2.0))
    with pytest.raises(ValueError, match="out-of-order"):
        controller.update_feedback(state(2, 3.0))
    with pytest.raises(ValueError, match="time must increase"):
        controller.update_feedback(state(3, 1.5))


def test_online_delivery_updates_are_receiver_outcomes():
    controller = AdvancedAIController()
    controller.record_delivery(modulation="QPSK", delivered=True, bit_errors=1, bits=1000)
    controller.record_delivery(modulation="QPSK", delivered=False, bit_errors=20, bits=1000)
    snapshot = controller.snapshot()
    assert snapshot["delivery_outcomes"] == 2
    assert snapshot["delivery_success_rate"] == 0.5


def test_stale_feedback_does_not_drive_adaptation():
    controller = AdvancedAIController(max_feedback_age_s=0.5)
    controller.update_feedback(state())
    decision = controller.decide(2.0)
    assert not decision.reliable
    assert decision.reason == "missing_or_stale_receiver_feedback"


def test_invalid_measurements_are_rejected():
    with pytest.raises(ValueError):
        state(snr=float("nan"))
    with pytest.raises(ValueError):
        state(ber=1.5)


def test_integrated_validation_passes():
    report = AdvancedAIController().validate()
    assert report["passed"]
    assert all(report["checks"].values())

def test_phase9_quality_report_adapter_requires_real_receiver_counters():
    from types import SimpleNamespace

    controller = AdvancedAIController()
    report = SimpleNamespace(
        sequence=7, measured_ns=2_000_000_000,
        quality=SimpleNamespace(sinr_db=22.5),
    )
    snapshot = controller.update_mac_quality_report(
        report, ber=0.001, packet_loss=0.01,
        rtt_ms=12.0, jitter_ms=2.0, queue_depth=3,
        throughput_bps=800_000.0,
    )
    assert snapshot["last_sequence"] == 7
    decision = controller.decide(2.1)
    assert decision.feedback_sequence == 7
    assert decision.predicted_snr_db > 0
    with pytest.raises(ValueError, match="receiver BER"):
        controller.update_mac_quality_report(report, ber=float("nan"), packet_loss=0.0)

def test_controller_benchmark_reports_latency_and_throughput():
    controller = AdvancedAIController()
    report = controller.benchmark(
        [state(1, 1.0, 18.0), state(2, 2.0, 20.0)],
        repetitions=3,
    )
    assert report["samples"] == 6
    assert report["median_ms"] >= 0
    assert report["p95_ms"] >= report["median_ms"]
    assert report["decisions_per_second"] > 0
    assert controller.snapshot()["decisions"] == 6
    assert controller.snapshot()["fallbacks"] == 0
