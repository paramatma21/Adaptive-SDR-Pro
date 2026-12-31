"""Interference indicators derived from complex baseband IQ observations.

The detector flags elevated broadband energy and narrowband spectral peaks.
It does not identify a transmitter, classify a primary user, or authorize
frequency changes. Noise power must be calibrated for the receiver chain.
"""
from dataclasses import dataclass

import numpy as np

from .sensing import _iq_samples, _positive_power


@dataclass(frozen=True)
class InterferenceDetectionResult:
    """Measured interference indicators for one IQ observation window."""

    detected: bool
    interference_type: str
    measured_power: float
    broadband_threshold_power: float
    peak_bin: int
    peak_to_median_db: float
    spectral_flatness: float


def detect_interference(
    samples,
    noise_power,
    *,
    broadband_threshold_db=6.0,
    narrowband_peak_threshold_db=10.0,
):
    """Detect broadband energy rise or a narrowband peak above the PSD median.

    A Hann-windowed periodogram is used for the spectral-peak test. The
    returned peak_bin is the fftshifted, normalized-frequency bin index;
    convert it to Hz using the caller's sample rate and FFT length.
    """
    x = _iq_samples(samples)
    noise = _positive_power(noise_power, "noise_power")
    broadband_margin = float(broadband_threshold_db)
    peak_margin = float(narrowband_peak_threshold_db)
    if not np.isfinite([broadband_margin, peak_margin]).all():
        raise ValueError("detection thresholds must be finite")
    if x.size < 8:
        raise ValueError("at least 8 IQ samples are required for spectral analysis")

    measured = float(np.mean(np.abs(x) ** 2))
    broadband_threshold = noise * 10.0 ** (broadband_margin / 10.0)
    broadband = measured >= broadband_threshold

    window = np.hanning(x.size)
    spectrum = np.fft.fftshift(np.fft.fft(x * window))
    psd = np.abs(spectrum) ** 2 / max(float(np.sum(window ** 2)), np.finfo(float).tiny)
    floor = max(float(np.median(psd)), np.finfo(float).tiny)
    peak_bin = int(np.argmax(psd))
    peak_ratio_db = float(10.0 * np.log10(max(float(psd[peak_bin]) / floor, np.finfo(float).tiny)))
    positive = psd[psd > 0]
    flatness = float(np.exp(np.mean(np.log(positive))) / np.mean(psd)) if positive.size else 0.0
    # A single high FFT bin is expected in finite noise-only windows. Require
    # both peak prominence and low spectral flatness to classify a narrowband
    # interferer, avoiding false positives from the maximum noise bin.
    narrowband = peak_ratio_db >= peak_margin and flatness <= 0.2

    if narrowband:
        kind = "narrowband"
    elif broadband:
        kind = "broadband"
    else:
        kind = "none"
    return InterferenceDetectionResult(
        detected=bool(broadband or narrowband),
        interference_type=kind,
        measured_power=measured,
        broadband_threshold_power=float(broadband_threshold),
        peak_bin=peak_bin,
        peak_to_median_db=peak_ratio_db,
        spectral_flatness=flatness,
    )
