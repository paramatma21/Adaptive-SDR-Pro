import time

from adaptive_sdr.mac.channel_feedback import (
    ChannelQualityReport, QualityMeasurement, ReceivedQuality,
)
from adaptive_sdr.spectrum import MacReceiverFeedbackProvider


def _received_quality(now_ns):
    report = ChannelQualityReport(
        session_id=b"session-12345678",
        sequence=1,
        measured_ns=now_ns - 2_000_000,
        data_packet_id=10,
        phy_sequence=3,
        quality=QualityMeasurement(
            sinr_cdb=1400, training_evm_cdb=100, cfo_hz=25, snr_cdb=1500
        ),
    )
    return ReceivedQuality(report, now_ns - 1_000_000)


def test_mac_receiver_feedback_provider_uses_real_report_and_measured_per():
    from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint

    now_ns = time.monotonic_ns()
    endpoint = object.__new__(ChannelFeedbackEndpoint)
    received = _received_quality(now_ns)
    endpoint.latest = lambda observed_ns: received
    provider = MacReceiverFeedbackProvider(
        endpoint,
        lambda: {
            "ber": 0.001, "packet_error_rate": 0.02,
            "measured_ns": time.monotonic_ns(),
        },
    )

    result = provider()

    assert result is not None
    assert result.feedback.snr_db == 15.0
    assert result.feedback.packet_error_rate == 0.02


def test_mac_receiver_feedback_provider_fails_closed_on_stale_error_counters():
    from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint

    now_ns = time.monotonic_ns()
    endpoint = object.__new__(ChannelFeedbackEndpoint)
    endpoint.latest = lambda observed_ns: _received_quality(observed_ns)
    provider = MacReceiverFeedbackProvider(
        endpoint,
        lambda: {
            "ber": 0.001, "packet_error_rate": 0.02,
            "measured_ns": time.monotonic_ns() - 5_000_000_000,
        },
        maximum_age_ns=1_000_000_000,
    )

    assert provider() is None
