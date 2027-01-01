import numpy as np
import time

from adaptive_sdr.desktop.services.cognitive_radio import CognitiveRadioService
from adaptive_sdr.spectrum import (
    CognitiveDecisionService, PrimaryUserObservation, PrimaryUserProtectionPolicy,
    SpectrumScanService, LiveReceiverFeedback, TransmissionFeedback, TransmissionLimits,
)


def _services(feedback):
    rng = np.random.default_rng(101)
    scanner = SpectrumScanService(
        (915e6, 920e6), sample_rate_hz=1e6, noise_power=1.0,
        capture=lambda _: (rng.normal(size=4096) + 1j * rng.normal(size=4096)) / np.sqrt(2),
        fft_size=256,
    )
    decision = CognitiveDecisionService(
        scanner,
        observations=lambda: (
            PrimaryUserObservation(915e6, False, 0.99),
            PrimaryUserObservation(920e6, False, 0.99),
        ),
        receiver_feedback=lambda: feedback,
        protection_policy=PrimaryUserProtectionPolicy(),
        requests=(),
        current_power_dbm=-10.0,
        transmission_limits=TransmissionLimits(-20.0, 0.0, 1000, 100000),
        maximum_measurement_age_s=60.0,
    )
    return scanner, decision


def test_cognitive_desktop_service_does_not_retune_without_receiver_feedback():
    scanner, decision = _services(None)
    retunes = []
    service = CognitiveRadioService(scanner, decision, retune=retunes.append)

    result = service.scan_decide_and_switch()

    assert result.decision is None
    assert result.retuned_frequency_hz is None
    assert retunes == []


def test_cognitive_desktop_service_switches_only_to_policy_selected_allowlisted_channel():
    scanner, decision = _services(LiveReceiverFeedback(TransmissionFeedback(15.0, 0.001), __import__("time").time()))
    retunes = []
    service = CognitiveRadioService(scanner, decision, retune=retunes.append)

    result = service.scan_decide_and_switch()

    assert result.decision is not None
    assert result.retuned_frequency_hz in scanner.frequencies_hz
    assert retunes == [result.retuned_frequency_hz]
