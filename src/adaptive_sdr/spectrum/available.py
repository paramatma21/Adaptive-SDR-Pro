"""Available-channel identification from existing spectrum observations.

This module ranks only caller-supplied candidate frequencies. It does not
scan RF spectrum, infer regulatory permissions, or retune radio hardware.
"""
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .interference import InterferenceDetectionResult
from .sensing import EnergyDetectionResult


@dataclass(frozen=True)
class AvailableChannel:
    """A candidate frequency classified as available by supplied observations."""

    frequency_hz: float
    measured_power: float
    estimated_snr_db: float
    interference_type: str


def identify_available_channels(
    frequencies_hz: Sequence[float],
    occupancy: Sequence[EnergyDetectionResult],
    interference: Sequence[InterferenceDetectionResult],
) -> tuple[AvailableChannel, ...]:
    """Filter occupied/interfered candidates and rank survivors by low power.

    All three inputs must have equal, non-zero lengths. A candidate is
    available only when the energy detector says idle and the interference
    detector says no interference. Results are ordered by measured power,
    then estimated SNR, then frequency for deterministic tie-breaking.
    """
    frequencies = np.asarray(frequencies_hz, dtype=float)
    if frequencies.ndim != 1 or frequencies.size == 0 or not np.isfinite(frequencies).all():
        raise ValueError("frequencies_hz must be a non-empty finite 1-D sequence")
    if np.any(frequencies <= 0) or np.unique(frequencies).size != frequencies.size:
        raise ValueError("candidate frequencies must be positive and unique")
    if len(occupancy) != frequencies.size or len(interference) != frequencies.size:
        raise ValueError("frequency, occupancy, and interference counts must match")
    if not all(isinstance(item, EnergyDetectionResult) for item in occupancy):
        raise ValueError("occupancy entries must be EnergyDetectionResult values")
    if not all(isinstance(item, InterferenceDetectionResult) for item in interference):
        raise ValueError("interference entries must be InterferenceDetectionResult values")

    candidates = [
        AvailableChannel(
            frequency_hz=float(frequency),
            measured_power=float(energy.measured_power),
            estimated_snr_db=float(energy.snr_db),
            interference_type=interference_result.interference_type,
        )
        for frequency, energy, interference_result in zip(frequencies, occupancy, interference)
        if not energy.occupied and not interference_result.detected
    ]
    return tuple(sorted(
        candidates,
        key=lambda item: (item.measured_power, item.estimated_snr_db, item.frequency_hz),
    ))
