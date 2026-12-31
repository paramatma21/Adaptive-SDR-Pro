from types import SimpleNamespace

import pytest

from adaptive_sdr.intelligence.advanced_controller import AdvancedAIController
from adaptive_sdr.intelligence.controller_runtime import AdvancedAIMacRuntime
from adaptive_sdr.mac.channel_feedback import (
    ChannelQualityReport, QualityMeasurement, ReceivedQuality,
)
from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.connection import CONTROL_STREAM


class FakePort:
    def __init__(self):
        self.calls = []

    def prepare(self, packet, phy_sequence, modulation, coding, now_ns):
        result = SimpleNamespace(
            packet=packet, sequence=phy_sequence, modulation=modulation,
            coding=coding, now_ns=now_ns,
        )
        self.calls.append(result)
        return result


def received(sequence, measured_ns, snr_db=28.0):
    report = ChannelQualityReport(
        b"0123456789abcdef", sequence, measured_ns, 9, 1,
        QualityMeasurement(round(snr_db * 100), -200, 0, round(snr_db * 100)),
    )
    return ReceivedQuality(report, measured_ns)


def packet(kind=PacketKind.DATA):
    return MacPacket(11, 22, 123, CONTROL_STREAM if kind is PacketKind.CONTROL else 1,
                     kind, DeliveryPolicy.BEST_EFFORT, b"payload")


def test_accepted_receiver_feedback_drives_prepared_data_profile():
    port = FakePort()
    runtime = AdvancedAIMacRuntime(port)
    for seq, t in enumerate((1, 2, 3, 4, 5), 1):
        runtime.update_receiver_feedback(
            received(seq, t * 1_000_000_000),
            now_ns=t * 1_000_000_000,
            ber=0.0001, packet_loss=0.001, throughput_bps=2_000_000,
        )
    result = runtime.prepare(packet(), 8, 5_100_000_000)
    assert result.reason == "ai_receiver_feedback"
    assert result.modulation in ("QPSK", "16QAM")
    assert port.calls[-1].modulation == result.modulation


def test_control_and_retry_always_use_robust_profile():
    port = FakePort()
    runtime = AdvancedAIMacRuntime(port)
    runtime.update_receiver_feedback(
        received(1, 1_000_000_000), now_ns=1_000_000_000,
        ber=0.0001, packet_loss=0.001,
    )
    control = runtime.prepare(packet(PacketKind.CONTROL), 2, 1_100_000_000)
    retry = runtime.prepare(packet(), 3, 1_200_000_000, retry=True)
    assert (control.modulation, control.coding) == ("BPSK", "repetition")
    assert (retry.modulation, retry.coding) == ("BPSK", "repetition")


def test_missing_or_stale_feedback_uses_robust_profile():
    runtime = AdvancedAIMacRuntime(FakePort())
    result = runtime.prepare(packet(), 1, 5_000_000_000)
    assert result.reason == "stale_or_low_confidence_fallback"
    assert result.modulation == "BPSK"


def test_duplicate_feedback_is_rejected():
    runtime = AdvancedAIMacRuntime(FakePort())
    sample = received(1, 1_000_000_000)
    runtime.update_receiver_feedback(
        sample, now_ns=1_000_000_000, ber=0.001, packet_loss=0.01,
    )
    with pytest.raises(ValueError, match="duplicate"):
        runtime.update_receiver_feedback(
            sample, now_ns=1_100_000_000, ber=0.001, packet_loss=0.01,
        )


def test_delivery_learning_requires_receiver_outcome():
    runtime = AdvancedAIMacRuntime(FakePort())
    runtime.record_delivery(modulation="QPSK", delivered=True, bit_errors=0, bits=1000)
    assert runtime.snapshot()["controller"]["delivery_outcomes"] == 1

def test_stale_accepted_report_is_rejected_at_runtime_boundary():
    runtime = AdvancedAIMacRuntime(FakePort(), max_feedback_age_ns=10)
    with pytest.raises(ValueError, match="stale"):
        runtime.update_receiver_feedback(
            received(1, 1_000_000_000),
            now_ns=1_000_000_020,
            ber=0.001, packet_loss=0.01,
        )

def test_runtime_can_read_latest_from_bound_feedback_endpoint():
    port = FakePort()
    sample = received(1, 1_000_000_000)

    class FeedbackEndpoint:
        def _check_port(self, candidate):
            assert candidate is port

        def latest(self, now_ns):
            return sample if now_ns >= sample.report.measured_ns else None

    runtime = AdvancedAIMacRuntime(
        port, feedback_endpoint=FeedbackEndpoint(),
    )
    snapshot = runtime.update_latest_feedback(
        now_ns=1_010_000_000, ber=0.001, packet_loss=0.01,
    )
    assert snapshot["last_sequence"] == 1

def test_ai_multimedia_budget_reaches_existing_media_runtime():
    from adaptive_sdr.intelligence.advanced_controller import AIDecision
    from adaptive_sdr.intelligence.controller_runtime import AdvancedControllerMediaRuntime

    config = SimpleNamespace(
        goodput_safety_fraction=0.72,
        target_queue_delay_ns=100_000_000,
        target_jitter_ns=30_000_000,
        control_reserve_bps=8_000,
        maximum_feedback_age_s=0.5,
        minimum_confidence=0.5,
    )

    class FakeMediaRuntime:
        controller = SimpleNamespace(config=config)

        def __init__(self):
            self.calls = []

        def update_feedback(self, plan, **kwargs):
            self.calls.append((plan, kwargs))
            return "media-operating-point-applied"

    media = FakeMediaRuntime()
    adapter = AdvancedControllerMediaRuntime(media)
    decision = AIDecision(
        "good", 25.0, 0.001, 0.01, "QPSK", "half", 0.75, 2.0,
        {"voice": 64_000, "video": 200_000, "data": 100_000},
        0.9, True, "receiver_feedback_adaptation", 5, 5.0,
    )
    result = adapter.apply(decision, now_s=5.1)
    assert result == "media-operating-point-applied"
    plan, kwargs = media.calls[0]
    assert plan.feedback_sequence == 5
    assert plan.profile == ("QPSK", "half")
    assert kwargs["loss_rate"] == 0.01

def test_media_adapter_rejects_stale_ai_decision():
    from adaptive_sdr.intelligence.advanced_controller import AIDecision
    from adaptive_sdr.intelligence.controller_runtime import AdvancedControllerMediaRuntime

    config = SimpleNamespace(
        goodput_safety_fraction=0.72,
        target_queue_delay_ns=100_000_000,
        target_jitter_ns=30_000_000,
        control_reserve_bps=8_000,
        maximum_feedback_age_s=0.5,
        minimum_confidence=0.5,
    )

    class FakeMediaRuntime:
        controller = SimpleNamespace(config=config)

        def update_feedback(self, plan, **kwargs):
            raise AssertionError("stale decision must not reach media runtime")

    adapter = AdvancedControllerMediaRuntime(FakeMediaRuntime())
    stale = AIDecision(
        "good", 25.0, 0.001, 0.01, "QPSK", "half", 0.75, 2.0,
        {"voice": 64_000, "video": 200_000, "data": 100_000},
        0.9, True, "receiver_feedback_adaptation", 5, 1.0,
    )
    assert adapter.apply(stale, now_s=2.0) is None

def test_bound_runtime_rejects_report_not_latest_for_session():
    port = FakePort()
    accepted = received(1, 1_000_000_000)

    class FeedbackEndpoint:
        def _check_port(self, candidate):
            assert candidate is port

        def latest(self, now_ns):
            return accepted

    runtime = AdvancedAIMacRuntime(port, feedback_endpoint=FeedbackEndpoint())
    with pytest.raises(ValueError, match="latest accepted"):
        runtime.update_receiver_feedback(
            received(1, 1_000_000_000), now_ns=1_000_000_000,
            ber=0.001, packet_loss=0.01,
        )
