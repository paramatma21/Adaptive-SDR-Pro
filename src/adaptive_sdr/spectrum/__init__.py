"""Cognitive-radio spectrum sensing and decision primitives."""

from .sensing import EnergyDetectionResult, energy_detect, spectrum_occupancy

__all__ = ["EnergyDetectionResult", "energy_detect", "spectrum_occupancy"]
