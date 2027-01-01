import numpy as np
import time

from adaptive_sdr.spectrum import (
    CognitiveDecisionService, PrimaryUserObservation, PrimaryUserProtectionPolicy,
    LiveReceiverFeedback, TransmissionFeedback, TransmissionLimits, SpectrumScanService,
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

    assert snapshot is not None
    assert snapshot.decision.selected_frequency_hz is None
    assert snapshot.decision.blocked_frequencies_hz == (915e6,)
