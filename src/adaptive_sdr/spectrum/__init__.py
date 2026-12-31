"""Cognitive-radio spectrum sensing and decision primitives."""

from .interference import InterferenceDetectionResult, detect_interference
from .sensing import EnergyDetectionResult, energy_detect, spectrum_occupancy

__all__ = [
    "EnergyDetectionResult",
    "InterferenceDetectionResult",
    "detect_interference",
    "energy_detect",
    "spectrum_occupancy",
]
