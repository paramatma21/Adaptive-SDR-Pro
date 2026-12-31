"""Conservative cognitive-radio channel and transmission policies.

These functions operate on caller-supplied measurements and allow-listed
frequencies. They do not perform RF scans, authorize spectrum use, or tune
hardware. Missing or stale primary-user observations fail closed.
"""
from dataclasses import dataclass
import math
from typing import Sequence

from .available import AvailableChannel


@dataclass(frozen=True)
class PrimaryUserObservation:
    frequency_hz: float
    detected: bool
    confidence: float
    age_s: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.frequency_hz) or self.frequency_hz <= 0:
            raise ValueError("primary-user frequency must be finite and positive")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("primary-user confidence must be finite and in [0, 1]")
        if not math.isfinite(self.age_s) or self.age_s < 0:
            raise ValueError("primary-user observation age must be finite and non-negative")


@dataclass(frozen=True)
class PrimaryUserProtectionPolicy:
    protected_ranges_hz: tuple[tuple[float, float], ...] = ()
    max_observation_age_s: float = 1.0
    minimum_confidence: float = 0.9

    def __post_init__(self):
        if not math.isfinite(self.max_observation_age_s) or self.max_observation_age_s < 0:
            raise ValueError("max_observation_age_s must be finite and non-negative")
        if not math.isfinite(self.minimum_confidence) or not 0 <= self.minimum_confidence <= 1:
            raise ValueError("minimum_confidence must be finite and in [0, 1]")
        for low, high in self.protected_ranges_hz:
            if not math.isfinite(low) or not math.isfinite(high) or low <= 0 or high < low:
                raise ValueError("protected ranges must be finite, positive and ordered")


@dataclass(frozen=True)
class AllocationRequest:
    request_id: str
    minimum_snr_db: float = float("-inf")
    priority: int = 0

    def __post_init__(self):
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if math.isnan(self.minimum_snr_db) or self.minimum_snr_db == float("inf"):
            raise ValueError("minimum_snr_db must be finite or negative infinity")


@dataclass(frozen=True)
class SpectrumAllocation:
    request_id: str
    frequency_hz: float


@dataclass(frozen=True)
class TransmissionFeedback:
    snr_db: float
    packet_error_rate: float


@dataclass(frozen=True)
class TransmissionLimits:
    min_power_dbm: float
    max_power_dbm: float
    min_data_rate_bps: int
    max_data_rate_bps: int
    allowed_modulations: tuple[str, ...] = ("BPSK", "QPSK", "16QAM")

    def __post_init__(self):
        if not math.isfinite(self.min_power_dbm) or not math.isfinite(self.max_power_dbm):
            raise ValueError("power limits must be finite")
        if self.min_power_dbm > self.max_power_dbm:
            raise ValueError("minimum power cannot exceed maximum power")
        if self.min_data_rate_bps <= 0 or self.min_data_rate_bps > self.max_data_rate_bps:
            raise ValueError("invalid data-rate limits")
        if not self.allowed_modulations or any(
            item not in ("BPSK", "QPSK", "16QAM") for item in self.allowed_modulations
        ):
            raise ValueError("allowed_modulations must contain supported modulation names")


@dataclass(frozen=True)
class TransmissionParameters:
    power_dbm: float
    modulation: str
    data_rate_bps: int
    advisory_only: bool = True


@dataclass(frozen=True)
class CognitiveRadioDecision:
    selected_frequency_hz: float | None
    allocations: tuple[SpectrumAllocation, ...]
    transmission: TransmissionParameters | None
    blocked_frequencies_hz: tuple[float, ...]
    reason: str


def select_channel(
    candidates: Sequence[AvailableChannel],
    *,
    excluded_frequencies_hz: Sequence[float] = (),
    minimum_snr_db: float | None = None,
) -> AvailableChannel | None:
    """Select the lowest-power available candidate satisfying policy filters."""
    excluded = {float(value) for value in excluded_frequencies_hz}
    if minimum_snr_db is not None and (math.isnan(minimum_snr_db) or minimum_snr_db == float("inf")):
        raise ValueError("minimum_snr_db must be finite or negative infinity")
    eligible = [
        item for item in candidates
        if item.frequency_hz not in excluded
        and (minimum_snr_db is None or item.estimated_snr_db >= minimum_snr_db)
    ]
    return min(
        eligible,
        key=lambda item: (item.measured_power, item.estimated_snr_db, item.frequency_hz),
        default=None,
    )


def allocate_spectrum(
    candidates: Sequence[AvailableChannel],
    requests: Sequence[AllocationRequest],
) -> tuple[SpectrumAllocation, ...]:
    """Assign distinct candidate channels to requests in priority order."""
    if len({request.request_id for request in requests}) != len(requests):
        raise ValueError("request_id values must be unique")
    if any(not request.request_id for request in requests):
        raise ValueError("request_id values must be non-empty")
    ordered_requests = sorted(requests, key=lambda item: (-item.priority, item.request_id))
    remaining = list(candidates)
    allocations = []
    for request in ordered_requests:
        channel = select_channel(remaining, minimum_snr_db=request.minimum_snr_db)
        if channel is None:
            continue
        allocations.append(SpectrumAllocation(request.request_id, channel.frequency_hz))
        remaining = [item for item in remaining if item.frequency_hz != channel.frequency_hz]
    return tuple(allocations)


def primary_user_blocked(
    frequency_hz: float,
    observations: Sequence[PrimaryUserObservation],
    policy: PrimaryUserProtectionPolicy,
) -> bool:
    """Fail closed for protected bands, missing, stale, uncertain, or detected users."""
    frequency = float(frequency_hz)
    if frequency <= 0:
        raise ValueError("frequency_hz must be positive")
    if any(low <= frequency <= high for low, high in policy.protected_ranges_hz):
        return True
    matching = [item for item in observations if item.frequency_hz == frequency]
    if len(matching) != 1:
        return True
    item = matching[0]
    return bool(
        item.detected
        or item.age_s > policy.max_observation_age_s
        or item.confidence < policy.minimum_confidence
    )


def adapt_transmission_parameters(
    feedback: TransmissionFeedback,
    current_power_dbm: float,
    limits: TransmissionLimits,
    *,
    target_packet_error_rate: float = 0.01,
) -> TransmissionParameters:
    """Return bounded advisory settings from link feedback; never actuates a radio."""
    if not math.isfinite(feedback.snr_db) or not math.isfinite(feedback.packet_error_rate):
        raise ValueError("feedback metrics must be finite")
    if not 0 <= feedback.packet_error_rate <= 1:
        raise ValueError("packet_error_rate must be in [0, 1]")
    if not math.isfinite(target_packet_error_rate) or not 0 < target_packet_error_rate < 1:
        raise ValueError("target_packet_error_rate must be finite and in (0, 1)")
    if not math.isfinite(current_power_dbm):
        raise ValueError("current_power_dbm must be finite")
    power = min(max(float(current_power_dbm), limits.min_power_dbm), limits.max_power_dbm)
    if feedback.packet_error_rate > target_packet_error_rate:
        power = min(power + 1.0, limits.max_power_dbm)
    elif feedback.packet_error_rate < target_packet_error_rate / 4:
        power = max(power - 0.5, limits.min_power_dbm)

    thresholds = (("BPSK", 6.0), ("QPSK", 12.0), ("16QAM", 20.0))
    modulation = "BPSK"
    for name, required_snr in thresholds:
        if name in limits.allowed_modulations and feedback.snr_db >= required_snr:
            modulation = name
    if modulation not in limits.allowed_modulations:
        modulation = limits.allowed_modulations[0]
    rate_fraction = min(max((feedback.snr_db + 5.0) / 30.0, 0.0), 1.0)
    rate = int(round(
        limits.min_data_rate_bps
        + rate_fraction * (limits.max_data_rate_bps - limits.min_data_rate_bps)
    ))
    return TransmissionParameters(power, modulation, rate)


def make_cognitive_decision(
    candidates: Sequence[AvailableChannel],
    observations: Sequence[PrimaryUserObservation],
    policy: PrimaryUserProtectionPolicy,
    requests: Sequence[AllocationRequest],
    feedback: TransmissionFeedback,
    current_power_dbm: float,
    limits: TransmissionLimits,
) -> CognitiveRadioDecision:
    """Combine channel selection, protection, allocation and bounded link adaptation."""
    blocked = tuple(sorted(
        item.frequency_hz for item in candidates
        if primary_user_blocked(item.frequency_hz, observations, policy)
    ))
    safe = tuple(item for item in candidates if item.frequency_hz not in set(blocked))
    selected = select_channel(safe)
    allocations = allocate_spectrum(safe, requests)
    transmission = adapt_transmission_parameters(feedback, current_power_dbm, limits)
    if selected is None:
        return CognitiveRadioDecision(
            None, allocations, transmission, blocked,
            "No candidate has a fresh, confident primary-user-clear observation.",
        )
    return CognitiveRadioDecision(
        selected.frequency_hz, allocations, transmission, blocked,
        "Selected the lowest-measured-power candidate passing sensing and protection policy.",
    )
