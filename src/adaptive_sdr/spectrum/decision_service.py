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


class MacReceiverFeedbackProvider:
    """Build fresh link feedback from a session-bound MAC report and RX counters.

    The metrics callback must return packet_error_rate and measured_ns from
    peer-reported MAC ARQ ACK/NACK counters. BER is not fabricated: the
    cognitive policy currently consumes measured SNR and packet error rate.
    If either source is missing or stale, this provider returns None.
    """

    def __init__(self, feedback_endpoint, metrics_provider: Callable[[], dict | None],
                 *, maximum_age_ns: int = 1_000_000_000,
                 clock_ns: Callable[[], int] = time.monotonic_ns) -> None:
        from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint, ReceivedQuality
        if not isinstance(feedback_endpoint, ChannelFeedbackEndpoint):
            raise ValueError("feedback_endpoint must be a session-bound ChannelFeedbackEndpoint")
        if not callable(metrics_provider):
            raise ValueError("metrics_provider must be callable")
        if not callable(clock_ns):
            raise ValueError("clock_ns must be callable")
        if type(maximum_age_ns) is not int or maximum_age_ns <= 0:
            raise ValueError("maximum_age_ns must be positive")
        self.endpoint = feedback_endpoint
        self.metrics_provider = metrics_provider
        self.maximum_age_ns = maximum_age_ns
        self.clock_ns = clock_ns

    def __call__(self) -> LiveReceiverFeedback | None:
        from adaptive_sdr.mac.channel_feedback import ReceivedQuality
        metrics = self.metrics_provider()
        if not isinstance(metrics, dict):
            return None
        now_ns = self.clock_ns()
        received = self.endpoint.latest(now_ns)
        if received is None:
            return None
        if not isinstance(received, ReceivedQuality):
            raise TypeError("feedback endpoint returned an invalid receiver report")
        report_age_ns = received.age_ns(now_ns)
        if report_age_ns < 0 or report_age_ns > self.maximum_age_ns:
            return None
        if not {"packet_error_rate", "measured_ns"}.issubset(metrics):
            return None
        measured_ns = metrics["measured_ns"]
        if type(measured_ns) is not int or measured_ns < 0 or measured_ns > now_ns:
            return None
        metrics_age_ns = now_ns - measured_ns
        if metrics_age_ns > self.maximum_age_ns:
            return None
        packet_error_rate = metrics["packet_error_rate"]
        if (isinstance(packet_error_rate, bool)
                or not isinstance(packet_error_rate, (int, float))
                or not math.isfinite(packet_error_rate)
                or not 0 <= packet_error_rate <= 1):
            return None
        quality = received.report.quality
        snr_db = quality.snr_db if quality.snr_db is not None else quality.sinr_db
        feedback = TransmissionFeedback(
            snr_db=float(snr_db),
            packet_error_rate=float(packet_error_rate),
        )
        measured_at_s = time.time() - max(report_age_ns, metrics_age_ns) / 1_000_000_000
        return LiveReceiverFeedback(feedback, measured_at_s)


class JsonPrimaryUserObservationProvider:
    """Read timestamped primary-user observations from an external detector.

    The JSON file is an explicit input from a real primary-user/beacon
    observation source. This provider does not infer primary users from energy
    occupancy and returns no observations when the source is missing or stale.
    """

    def __init__(self, path, *, clock_ns: Callable[[], int] = time.monotonic_ns,
                 maximum_age_ns: int = 1_000_000_000) -> None:
        from pathlib import Path

        if not callable(clock_ns):
            raise ValueError("clock_ns must be callable")
        if type(maximum_age_ns) is not int or maximum_age_ns < 1:
            raise ValueError("maximum_age_ns must be positive")
        self.path = Path(path).expanduser()
        self.clock_ns = clock_ns
        self.maximum_age_ns = maximum_age_ns

    def __call__(self) -> tuple[PrimaryUserObservation, ...]:
        import json

        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
            if set(document) != {"version", "observed_ns", "observations"} or document["version"] != 1:
                return ()
            observed_ns = document["observed_ns"]
            if type(observed_ns) is not int or observed_ns < 0:
                return ()
            now_ns = self.clock_ns()
            age_ns = now_ns - observed_ns
            if age_ns < 0 or age_ns > self.maximum_age_ns:
                return ()
            rows = document["observations"]
            if not isinstance(rows, list) or not rows:
                return ()
            observations = []
            seen = set()
            for row in rows:
                if set(row) != {"frequency_hz", "detected", "confidence"}:
                    return ()
                frequency = row["frequency_hz"]
                detected = row["detected"]
                confidence = row["confidence"]
                if (isinstance(frequency, bool) or not isinstance(frequency, (int, float))
                        or not math.isfinite(frequency) or frequency <= 0
                        or type(detected) is not bool
                        or isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                        or not math.isfinite(confidence) or not 0 <= confidence <= 1
                        or frequency in seen):
                    return ()
                seen.add(frequency)
                observations.append(PrimaryUserObservation(
                    float(frequency), detected, float(confidence), age_ns / 1e9
                ))
            return tuple(observations)
        except (OSError, ValueError, TypeError, KeyError):
            return ()


class MacArqMetricsProvider:
    """Read actual peer-reported ACK/NACK statistics from one live MAC node."""

    def __init__(self, mac_node, clock_ns: Callable[[], int]) -> None:
        if not callable(getattr(mac_node, "receiver_metrics", None)):
            raise ValueError("mac_node must expose receiver_metrics()")
        if not callable(clock_ns):
            raise ValueError("clock_ns must be callable")
        self.node = mac_node
        self.clock_ns = clock_ns

    def __call__(self) -> dict | None:
        return self.node.receiver_metrics(self.clock_ns())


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
        receiver_feedback: Callable[[], LiveReceiverFeedback | None],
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
        feedback_observation = self.feedback_provider()
        if feedback_observation is None:
            return None
        if not isinstance(feedback_observation, LiveReceiverFeedback):
            raise TypeError("receiver-feedback provider must return timestamped LiveReceiverFeedback or None")
        now = time.time()
        if any(now - row.timestamp_s > self.maximum_measurement_age_s for row in self.scanner.snapshot().rows[-len(self.scanner.frequencies_hz):]):
            return None
        feedback_age = now - feedback_observation.measured_at_s
        if feedback_age < 0 or feedback_age > self.maximum_measurement_age_s:
            return None
        feedback = feedback_observation.feedback
        observations = tuple(self.observations_provider())
        if not observations:
            # A missing external primary-user feed is not evidence of an idle band.
            return None
        if any(not isinstance(item, PrimaryUserObservation) for item in observations):
            raise TypeError("observation provider returned an invalid primary-user observation")
        observed_frequencies = {item.frequency_hz for item in observations}
        if observed_frequencies != set(self.scanner.frequencies_hz):
            # Require a fresh observation for every candidate; never infer that
            # an unobserved frequency is free of primary users.
            return None
        if any(
            item.age_s > self.policy.max_observation_age_s
            or item.confidence < self.policy.minimum_confidence
            for item in observations
        ):
            return None
        decision = make_cognitive_decision(
            candidates, observations, self.policy, self.requests, feedback,
            self.current_power_dbm, self.limits,
        )
        return CognitiveDecisionSnapshot(
            decision=decision,
            scan_frequencies_hz=self.scanner.frequencies_hz,
            receiver_feedback_available=True,
        )
