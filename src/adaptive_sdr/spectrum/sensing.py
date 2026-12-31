"""Energy-based spectrum sensing primitives for cognitive-radio software tests.

Input is complex baseband IQ. These functions do not tune a radio or claim
regulatory-grade primary-user detection; the noise-power reference must be
provided by the caller and validated for the operating environment.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EnergyDetectionResult:
    """Energy-detector output for one observed channel."""

    measured_power: float
    threshold_power: float
    occupied: bool
    snr_db: float


def _iq_samples(samples):
    x = np.asarray(samples, dtype=np.complex128)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("samples must be a non-empty finite 1-D IQ vector")
    return x


def _positive_power(value, name):
    power = float(value)
    if not np.isfinite(power) or power <= 0:
        raise ValueError(f"{name} must be finite and > 0")
    return power


def energy_detect(samples, noise_power, *, threshold_db=6.0):
    """Classify one channel using mean IQ energy against a noise reference.

    The threshold is noise_power multiplied by 10**(threshold_db / 10).
    noise_power is the calibrated or estimated mean complex-sample power
    for an idle channel, in the same units as the input IQ samples.
    """
    x = _iq_samples(samples)
    noise = _positive_power(noise_power, "noise_power")
    margin = float(threshold_db)
    if not np.isfinite(margin):
        raise ValueError("threshold_db must be finite")
    measured = float(np.mean(np.abs(x) ** 2))
    threshold = noise * (10.0 ** (margin / 10.0))
    ratio = measured / noise
    snr_db = float(10.0 * np.log10(max(ratio, np.finfo(float).tiny)))
    return EnergyDetectionResult(
        measured_power=measured,
        threshold_power=threshold,
        occupied=bool(measured >= threshold),
        snr_db=snr_db,
    )


def spectrum_occupancy(samples, noise_power, *, threshold_db=6.0):
    """Return one energy-detection result per row of a channel-major IQ array.

    noise_power may be one positive scalar shared by all channels or a
    one-dimensional vector with one positive noise reference per row.
    """
    x = np.asarray(samples, dtype=np.complex128)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("samples must be a finite non-empty channel-major 2-D IQ array")
    noise = np.asarray(noise_power, dtype=float)
    if noise.ndim == 0:
        references = np.full(x.shape[0], float(noise))
    elif noise.shape == (x.shape[0],):
        references = noise
    else:
        raise ValueError("noise_power must be scalar or have one value per channel")
    return tuple(
        energy_detect(row, references[index], threshold_db=threshold_db)
        for index, row in enumerate(x)
    )
