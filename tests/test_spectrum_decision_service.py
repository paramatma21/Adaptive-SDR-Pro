import numpy as np
import time

from adaptive_sdr.spectrum import (
    CognitiveDecisionService, PrimaryUserObservation, PrimaryUserProtectionPolicy,
    LiveReceiverFeedback, TransmissionFeedback, TransmissionLimits, SpectrumScanService,
    JsonPrimaryUserObservationProvider, MacArqMetricsProvider, MacReceiverFeedbackProvider,
)


def test_cognitive_decision_waits_for_genuine_receiver_feedback():
    rng = np.random.default_rng(19)
    scanner = SpectrumScanService(
        (915e6, 920e6), sample_rate_hz=1e6, noise_power=1.0,
        capture=lambda _: (rng.normal(size=4096) + 1j * rng.normal(size=4096)) / np.sqrt(2),
        fft_size=256,
    )
    scanner.scan_once()
    feedback = {"value": None}
    service = CognitiveDecisionService(
        scanner,
        observations=lambda: (
            PrimaryUserObservation(915e6, False, 0.99),
            PrimaryUserObservation(920e6, False, 0.99),
        ),
        receiver_feedback=lambda: feedback["value"],
        protection_policy=PrimaryUserProtectionPolicy(),
        requests=(),
        current_power_dbm=-10.0,
        transmission_limits=TransmissionLimits(-20.0, 0.0, 1000, 100000),
        maximum_measurement_age_s=60.0,
    )

    assert service.decide() is None
    feedback["value"] = LiveReceiverFeedback(TransmissionFeedback(snr_db=15.0, packet_error_rate=0.005), time.time())
    snapshot = service.decide()

    assert snapshot is not None
    assert snapshot.receiver_feedback_available
    assert snapshot.decision.selected_frequency_hz in (915e6, 920e6)


def test_cognitive_decision_blocks_missing_primary_user_observation():
    rng = np.random.default_rng(20)
    scanner = SpectrumScanService(
        (915e6,), sample_rate_hz=1e6, noise_power=1.0,
        capture=lambda _: (rng.normal(size=4096) + 1j * rng.normal(size=4096)) / np.sqrt(2),
        fft_size=256,
    )
    scanner.scan_once()
    service = CognitiveDecisionService(
        scanner,
        observations=lambda: (),
        receiver_feedback=lambda: LiveReceiverFeedback(TransmissionFeedback(15.0, 0.005), __import__("time").time()),
        protection_policy=PrimaryUserProtectionPolicy(),
        requests=(),
        current_power_dbm=-10.0,
        transmission_limits=TransmissionLimits(-20.0, 0.0, 1000, 100000),
        maximum_measurement_age_s=60.0,
    )
    snapshot = service.decide()

    assert snapshot is None



def test_mac_arq_metrics_provider_uses_hardware_clock_and_actual_peer_feedback():
    class Node:
        def __init__(self):
            self.observed_time = None

        def receiver_metrics(self, now_ns):
            self.observed_time = now_ns
            return {"packet_error_rate": 0.125, "measured_ns": now_ns - 10, "sample_count": 8}

    node = Node()
    provider = MacArqMetricsProvider(node, lambda: 900)
    metrics = provider()

    assert node.observed_time == 900
    assert metrics == {
        "packet_error_rate": 0.125,
        "measured_ns": 890,
        "sample_count": 8,
    }


def test_mac_receiver_feedback_provider_does_not_require_fabricated_ber():
    from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint
    from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole

    initiator = ConnectionEndpoint(11, 22, ConnectionRole.INITIATOR, nonce_factory=lambda: 11)
    responder = ConnectionEndpoint(22, 11, ConnectionRole.RESPONDER, nonce_factory=lambda: 22)
    request = initiator.start(0)
    response = responder.on_packet(request, 1)
    confirm = initiator.on_packet(response, 2)
    ready = responder.on_packet(confirm, 3)
    initiator.on_packet(ready, 4)

    endpoint = ChannelFeedbackEndpoint(initiator)
    provider = MacReceiverFeedbackProvider(
        endpoint,
        lambda: {"packet_error_rate": 0.02, "measured_ns": 1000},
        clock_ns=lambda: 1000,
    )

    # No accepted peer quality report means no decision, even with PER counters.
    assert provider() is None



def test_json_primary_user_provider_accepts_fresh_external_observations_and_fails_closed(tmp_path):
    import json

    path = tmp_path / "primary_users.json"
    path.write_text(json.dumps({
        "version": 1,
        "observed_ns": 900,
        "observations": [
            {"frequency_hz": 915000000.0, "detected": False, "confidence": 0.98},
            {"frequency_hz": 920000000.0, "detected": True, "confidence": 0.99},
        ],
    }), encoding="utf-8")
    provider = JsonPrimaryUserObservationProvider(
        path, clock_ns=lambda: 950, maximum_age_ns=100
    )

    observations = provider()
    assert len(observations) == 2
    assert observations[0].detected is False
    assert observations[1].detected is True
    assert observations[0].age_s == 0.00000005

    stale = JsonPrimaryUserObservationProvider(
        path, clock_ns=lambda: 2000, maximum_age_ns=100
    )
    assert stale() == ()

    path.write_text("{invalid", encoding="utf-8")
    assert provider() == ()

def test_cognitive_decision_requires_complete_fresh_observation_coverage():
    rng = np.random.default_rng(21)
    scanner = SpectrumScanService(
        (915e6, 920e6), sample_rate_hz=1e6, noise_power=1.0,
        capture=lambda _: (rng.normal(size=4096) + 1j * rng.normal(size=4096)) / np.sqrt(2),
        fft_size=256,
    )
    scanner.scan_once()
    feedback = LiveReceiverFeedback(TransmissionFeedback(15.0, 0.005), time.time())
    observations = [
        PrimaryUserObservation(915e6, False, 0.99),
    ]
    service = CognitiveDecisionService(
        scanner,
        observations=lambda: tuple(observations),
        receiver_feedback=lambda: feedback,
        protection_policy=PrimaryUserProtectionPolicy(),
        requests=(),
        current_power_dbm=-10.0,
        transmission_limits=TransmissionLimits(-20.0, 0.0, 1000, 100000),
        maximum_measurement_age_s=60.0,
    )

    assert service.decide() is None
    observations.append(PrimaryUserObservation(920e6, False, 0.5))
    assert service.decide() is None

