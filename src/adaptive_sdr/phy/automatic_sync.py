"""Buffered OFDM timing and CFO search using repeated-half training correlation."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .frame_detection import FrameDetector
from .ofdm_sync import correct_cfo, estimate_cfo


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
        """Find CFO-insensitive repeated-half peaks without full-buffer CFO sweeps."""
        half = self.fft_size // 2
        if half < 1 or len(samples) < self.fft_size:
            return ()
        left = samples[:-half]
        right = samples[half:]
        products = np.conjugate(left) * right
        energy_left = np.abs(left) ** 2
        energy_right = np.abs(right) ** 2

        def sliding_sum(values):
            cumulative = np.empty(
                len(values) + 1,
                dtype=np.result_type(values.dtype, np.float64),
            )
            cumulative[0] = 0
            np.cumsum(values, out=cumulative[1:])
            return cumulative[half:] - cumulative[:-half]

        correlation = sliding_sum(products)
        power_left = sliding_sum(energy_left)
        power_right = sliding_sum(energy_right)
        denominator = np.sqrt(np.maximum(power_left, 0) * np.maximum(power_right, 0))
        metric = np.divide(
            np.abs(correlation),
            denominator,
            out=np.zeros_like(denominator, dtype=float),
            where=denominator > 0,
        )
        metric = np.clip(metric, 0, 1)
        peaks, _ = find_peaks(
            np.r_[-1.0, metric, -1.0],
            height=self.detector.threshold,
            distance=len(self.detector.reference),
        )
        return tuple(int(peak - 1) for peak in peaks)

    def detect(self, samples):
        x = np.asarray(samples, dtype=complex)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("invalid IQ buffer")
        ref = self.detector.reference
        if len(x) < len(ref):
            return []

        selected = []
        half = self.fft_size // 2
        for peak_position in self._training_candidates(x):
            # The repeated-half metric can form a short plateau. Refine timing
            # locally against the actual training reference instead of assuming
            # the plateau midpoint is the frame boundary.
            approximate_index = peak_position - self.cp_length
            first = max(0, approximate_index - half)
            last = min(len(x) - len(ref), approximate_index + half)
            best = None
            for index in range(first, last + 1):
                training_start = index + self.cp_length
                repeated = x[training_start:training_start + self.fft_size]
                if len(repeated) != self.fft_size:
                    continue
                try:
                    cfo = estimate_cfo(repeated, half, self.sample_rate)
                except ValueError:
                    continue
                segment = correct_cfo(x[index:index + len(ref)], cfo, self.sample_rate)
                denominator = np.linalg.norm(segment) * np.linalg.norm(ref)
                score = float(abs(np.vdot(ref, segment)) / denominator) if denominator else 0.0
                if best is None or score > best[0]:
                    best = (score, index, cfo)
            if best is not None and best[0] >= self.detector.threshold:
                score, index, cfo = best
                selected.append(Synchronization(index, float(cfo), min(float(score), 1.0)))

        # Repeated-half acquisition is the fast path. Some repeated training
        # probes produce a plateau whose strongest peak is not retained by
        # peak-distance suppression; use the exact matched-filter detector as
        # a bounded fallback when the fast path cannot produce a valid frame.
        if not selected:
            for frame in self.detector.detect(x):
                index = frame.index
                start = index + self.cp_length
                repeated = x[start:start + self.fft_size]
                if len(repeated) != self.fft_size:
                    continue
                try:
                    cfo = estimate_cfo(repeated, half, self.sample_rate)
                except ValueError:
                    continue
                segment = correct_cfo(x[index:index + len(ref)], cfo, self.sample_rate)
                denominator = np.linalg.norm(segment) * np.linalg.norm(ref)
                score = float(abs(np.vdot(ref, segment)) / denominator) if denominator else 0.0
                if score >= self.detector.threshold:
                    selected.append(Synchronization(index, float(cfo), min(float(score), 1.0)))

        # Keep one strongest result per frame when nearby correlation peaks
        # describe the same training sequence.
        unique = []
        for detection in sorted(selected, key=lambda item: (-item.score, item.index)):
            if all(abs(detection.index - prior.index) >= len(ref) for prior in unique):
                unique.append(detection)
        return sorted(unique, key=lambda item: item.index)

    def correct(self, samples, detection):
        x = np.asarray(samples, dtype=complex)
        if x.ndim != 1 or not np.isfinite(x).all() or not 0 <= detection.index < len(x):
            raise ValueError("invalid samples or detection")
        return correct_cfo(x[detection.index:], detection.cfo_hz, self.sample_rate)
