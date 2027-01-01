"""Buffered OFDM timing and CFO search using repeated-half training correlation."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .frame_detection import FrameDetector
from .ofdm_sync import correct_cfo


@dataclass(frozen=True)
class Synchronization:
    index: int
    cfo_hz: float
    score: float


class AutomaticSync:
    def __init__(self, fft_size=64, cp_length=16, sample_rate=4e6, threshold=0.8):
        self.detector = FrameDetector(fft_size, cp_length, threshold)
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("invalid sample rate")
        self.fft_size = fft_size
        self.cp_length = cp_length
        self.sample_rate = sample_rate

    def _training_candidates(self, samples):
        """Find repeated-half training symbols and estimate CFO in one pass."""
        half = self.fft_size // 2
        if half < 1 or len(samples) < self.fft_size:
            return ()
        # The first training symbol uses even FFT bins, so its two halves
        # repeat. Sliding sums produce a normalized CFO-insensitive metric.
        left = samples[:-half]
        right = samples[half:]
        products = np.conjugate(left) * right
        energy_left = np.abs(left) ** 2
        energy_right = np.abs(right) ** 2

        def sliding_sum(values):
            cumulative = np.empty(len(values) + 1, dtype=np.result_type(values.dtype, np.float64))
            cumulative[0] = 0
            np.cumsum(values, out=cumulative[1:])
            return cumulative[half:] - cumulative[:-half]

        correlation = sliding_sum(products)
        power_left = sliding_sum(energy_left)
        power_right = sliding_sum(energy_right)
        denominator = np.sqrt(np.maximum(power_left, 0) * np.maximum(power_right, 0))
        metric = np.divide(
            np.abs(correlation), denominator,
            out=np.zeros_like(denominator, dtype=float), where=denominator > 0,
        )
        metric = np.clip(metric, 0, 1)
        peaks, _ = find_peaks(
            np.r_[-1.0, metric, -1.0],
            height=self.detector.threshold,
            distance=len(self.detector.reference),
        )
        scale = self.sample_rate / (2 * np.pi * half)
        candidates = []
        for peak in peaks:
            position = int(peak - 1)
            frame_index = position - self.cp_length
            if frame_index < 0:
                continue
            cfo = float(np.angle(correlation[position]) * scale)
            candidates.append((frame_index, cfo))
        return tuple(candidates)

    def detect(self, samples):
        x = np.asarray(samples, dtype=complex)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("invalid IQ buffer")
        ref = self.detector.reference
        if len(x) < len(ref):
            return []

        selected = []
        for index, cfo in self._training_candidates(x):
            segment = correct_cfo(x[index:index + len(ref)], cfo, self.sample_rate)
            denominator = np.linalg.norm(segment) * np.linalg.norm(ref)
            score = float(abs(np.vdot(ref, segment)) / denominator) if denominator else 0.0
            if score >= self.detector.threshold:
                selected.append(Synchronization(index, cfo, min(score, 1.0)))
        return sorted(selected, key=lambda item: item.index)

    def correct(self, samples, detection):
        x = np.asarray(samples, dtype=complex)
        if x.ndim != 1 or not np.isfinite(x).all() or not 0 <= detection.index < len(x):
            raise ValueError("invalid samples or detection")
        return correct_cfo(x[detection.index:], detection.cfo_hz, self.sample_rate)
