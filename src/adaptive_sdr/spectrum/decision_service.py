"""Cognitive decision bridge for live spectrum and receiver-feedback providers.

Providers must supply actual observations from the active acquisition and
receiver-feedback pipelines. No synthetic feedback or RF tuning is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Sequence

from .available import AvailableChannel
from .policy import (
    AllocationRequest, CognitiveRadioDecision, PrimaryUserObservation,
    PrimaryUserProtectionPolicy, TransmissionFeedback, TransmissionLimits,
    make_cognitive_decision,
)
from .scanning import SpectrumScanService


@dataclass(frozen=True, slots=True)
class LiveReceiverFeedback:
    """Receiver-derived link metrics with the measurement wall-clock timestamp."""
    feedback: TransmissionFeedback
    measured_at_s: float

    def __post_init__(self):
        if not isinstance(self.feedback, TransmissionFeedback):
            raise ValueError("feedback must be a TransmissionFeedback")
        if not math.isfinite(self.measured_at_s) or self.measured_at_s < 0:
            raise ValueError("measured_at_s must be finite and non-negative")
        if not math.isfinite(self.feedback.snr_db) or not math.isfinite(self.feedback.packet_error_rate):
            raise ValueError("receiver feedback metrics must be finite")
        if not 0 <= self.feedback.packet_error_rate <= 1:
            raise ValueError("packet error rate must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class CognitiveDecisionSnapshot:
    decision: CognitiveRadioDecision
    scan_frequencies_hz: tuple[float, ...]
    receiver_feedback_available: bool


class CognitiveDecisionService:
    """Join a completed spectrum scan with genuine receiver feedback."""

    def __init__(
        self,
        scanner: SpectrumScanService,
        *,
        observations: Callable[[], Sequence[PrimaryUserObservation]],
        receiver_feedback: Callable[[], TransmissionFeedback | None],
        protection_policy: PrimaryUserProtectionPolicy,
        requests: Sequence[AllocationRequest],
        current_power_dbm: float,
        transmission_limits: TransmissionLimits,
        maximum_measurement_age_s: float = 1.0,
    ) -> None:
        if not isinstance(scanner, SpectrumScanService):
            raise ValueError("scanner must be a SpectrumScanService")
        if not callable(observations) or not callable(receiver_feedback):
            raise ValueError("observation and receiver-feedback providers are required")
        if not isinstance(protection_policy, PrimaryUserProtectionPolicy):
            raise ValueError("protection_policy must be a PrimaryUserProtectionPolicy")
        if not isinstance(transmission_limits, TransmissionLimits):
            raise ValueError("transmission_limits must be TransmissionLimits")
        self.scanner = scanner
        self.observations_provider = observations
        self.feedback_provider = receiver_feedback
        self.policy = protection_policy
        self.requests = tuple(requests)
        self.current_power_dbm = float(current_power_dbm)
        if not math.isfinite(maximum_measurement_age_s) or maximum_measurement_age_s <= 0:
            raise ValueError("maximum_measurement_age_s must be positive and finite")
        self.maximum_measurement_age_s = float(maximum_measurement_age_s)
        self.limits = transmission_limits

    def decide(self) -> CognitiveDecisionSnapshot | None:
        """Return None until a full scan and genuine receiver feedback exist."""
        candidates: tuple[AvailableChannel, ...] = self.scanner.available_channels()
        if not candidates:
            return None
        now = time.time()
        if any(now - row.timestamp_s > self.maximum_measurement_age_s for row in self.scanner.snapshot().rows[-len(self.scanner.frequencies_hz):]):
            return None
        feedback_observation = self.feedback_provider()
        if feedback_observation is None:
            return None
        if not isinstance(feedback_observation, LiveReceiverFeedback):
            raise TypeError("receiver-feedback provider must return timestamped LiveReceiverFeedback or None")
        feedback_age = now - feedback_observation.measured_at_s
        if feedback_age < 0 or feedback_age > self.maximum_measurement_age_s:
            return None
        feedback = feedback_observation.feedback
        observations = tuple(self.observations_provider())
        if any(not isinstance(item, PrimaryUserObservation) for item in observations):
            raise TypeError("observation provider returned an invalid primary-user observation")
        decision = make_cognitive_decision(
            candidates, observations, self.policy, self.requests, feedback,
            self.current_power_dbm, self.limits,
        )
        return CognitiveDecisionSnapshot(
            decision=decision,
            scan_frequencies_hz=self.scanner.frequencies_hz,
            receiver_feedback_available=True,
        )
