"""Cognitive decision bridge for live spectrum and receiver-feedback providers.

Providers must supply actual observations from the active acquisition and
receiver-feedback pipelines. No synthetic feedback or RF tuning is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .available import AvailableChannel
from .policy import (
    AllocationRequest, CognitiveRadioDecision, PrimaryUserObservation,
    PrimaryUserProtectionPolicy, TransmissionFeedback, TransmissionLimits,
    make_cognitive_decision,
)
from .scanning import SpectrumScanService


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
        self.limits = transmission_limits

    def decide(self) -> CognitiveDecisionSnapshot | None:
        """Return None until a full scan and genuine receiver feedback exist."""
        candidates: tuple[AvailableChannel, ...] = self.scanner.available_channels()
        if not candidates:
            return None
        feedback = self.feedback_provider()
        if feedback is None:
            return None
        if not isinstance(feedback, TransmissionFeedback):
            raise TypeError("receiver-feedback provider must return TransmissionFeedback or None")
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
