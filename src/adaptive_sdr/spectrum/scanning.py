"""Multi-frequency spectrum scan and bounded waterfall history.

The scanner is acquisition-backend agnostic: callers provide a capture callback
that tunes/reads one allowed frequency. It never opens a radio or changes RF
settings by itself. Automatic selection is advisory until a caller supplies a
separate, validated retune callback.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from threading import RLock
import time
from typing import Callable, Sequence

import numpy as np

from .available import AvailableChannel, identify_available_channels
from .dashboard import SpectrumMonitor
from .interference import detect_interference
from .sensing import energy_detect


@dataclass(frozen=True, slots=True)
class SpectrumScanRow:
    frequency_hz: float
    timestamp_s: float
    occupied: bool
    interference_type: str
    snr_db: float
    measured_power: float
    power_db: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SpectrumScanSnapshot:
    rows: tuple[SpectrumScanRow, ...]
    waterfall_frequencies_hz: tuple[float, ...]
    waterfall_rows: tuple[tuple[float, ...], ...]
    selected_frequency_hz: float | None


class SpectrumScanService:
    """Scan a validated allow-list and retain a bounded per-frequency waterfall."""

    def __init__(
        self,
        frequencies_hz: Sequence[float],
        *,
        sample_rate_hz: float,
        noise_power: float,
        capture: Callable[[float], np.ndarray],
        monitor: SpectrumMonitor | None = None,
        waterfall_depth: int = 120,
        fft_size: int = 256,
    ) -> None:
        frequencies = tuple(float(value) for value in frequencies_hz)
        if not frequencies or any(not math.isfinite(v) or v <= 0 for v in frequencies):
            raise ValueError("frequencies_hz must contain positive finite frequencies")
        if len(set(frequencies)) != len(frequencies):
            raise ValueError("scan frequencies must be unique")
        if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive and finite")
        if not math.isfinite(noise_power) or noise_power <= 0:
            raise ValueError("noise_power must be positive and finite")
        if not callable(capture):
            raise ValueError("capture must be callable")
        if type(waterfall_depth) is not int or waterfall_depth < 1:
            raise ValueError("waterfall_depth must be a positive integer")
        if type(fft_size) is not int or fft_size < 8:
            raise ValueError("fft_size must be an integer >= 8")
        self.frequencies_hz = frequencies
        self.sample_rate_hz = float(sample_rate_hz)
        self.noise_power = float(noise_power)
        self.capture = capture
        self.monitor = monitor or SpectrumMonitor()
        self.fft_size = fft_size
        self._waterfall_depth = waterfall_depth
        self._rows: deque[SpectrumScanRow] = deque(maxlen=waterfall_depth * len(frequencies))
        self._latest_scan: tuple[SpectrumScanRow, ...] = ()
        self._selected: float | None = None
        self._lock = RLock()

    def scan_once(self) -> SpectrumScanSnapshot:
        """Capture and analyze one window at each configured frequency."""
        completed = []
        for frequency in self.frequencies_hz:
            samples = np.asarray(self.capture(frequency), dtype=np.complex128)
            if samples.ndim != 1 or samples.size < self.fft_size or not np.isfinite(samples).all():
                raise ValueError("capture must return a finite IQ vector at least fft_size long")
            occupancy = energy_detect(samples, self.noise_power)
            interference = detect_interference(samples, self.noise_power)
            window = np.hanning(self.fft_size)
            spectrum = np.fft.fftshift(np.fft.fft(samples[:self.fft_size] * window))
            power = np.abs(spectrum) ** 2 / max(float(np.sum(window ** 2)), np.finfo(float).tiny)
            power_db = 10.0 * np.log10(np.maximum(power, np.finfo(float).tiny))
            timestamp = time.time()
            row = SpectrumScanRow(
                frequency_hz=frequency,
                timestamp_s=timestamp,
                occupied=occupancy.occupied,
                interference_type=interference.interference_type,
                snr_db=occupancy.snr_db,
                measured_power=occupancy.measured_power,
                power_db=tuple(float(v) for v in power_db),
            )
            self.monitor.update(
                frequency,
                occupied=row.occupied,
                interference_type=row.interference_type,
                snr_db=row.snr_db,
                timestamp_s=timestamp,
            )
            completed.append(row)
        with self._lock:
            self._rows.extend(completed)
            self._latest_scan = tuple(completed)
            return self.snapshot()

    def available_channels(self) -> tuple[AvailableChannel, ...]:
        """Return candidates from the latest complete scan, never stale rows."""
        with self._lock:
            latest = {row.frequency_hz: row for row in self._latest_scan}
        if set(latest) != set(self.frequencies_hz):
            return ()
        rows = [latest[f] for f in self.frequencies_hz]
        # Recreate detector result objects from the recorded measurement data.
        from .sensing import EnergyDetectionResult
        from .interference import InterferenceDetectionResult
        occupancy = tuple(
            EnergyDetectionResult(r.measured_power,
                                  self.noise_power * 10.0 ** (6.0 / 10.0),
                                  r.occupied, r.snr_db)
            for r in rows
        )
        interference = tuple(
            InterferenceDetectionResult(
                r.interference_type != "none", r.interference_type, r.measured_power,
                self.noise_power * 10.0 ** (6.0 / 10.0), 0, 0.0, 1.0
            )
            for r in rows
        )
        return identify_available_channels(self.frequencies_hz, occupancy, interference)

    def select_channel(self, *, minimum_snr_db: float | None = None) -> float | None:
        """Choose an available frequency; this does not retune the radio."""
        from .policy import select_channel
        candidate = select_channel(self.available_channels(), minimum_snr_db=minimum_snr_db)
        with self._lock:
            self._selected = None if candidate is None else candidate.frequency_hz
            return self._selected

    def snapshot(self) -> SpectrumScanSnapshot:
        with self._lock:
            rows = tuple(self._rows)
            return SpectrumScanSnapshot(
                rows=rows,
                waterfall_frequencies_hz=self.frequencies_hz,
                waterfall_rows=tuple(row.power_db for row in rows),
                selected_frequency_hz=self._selected,
            )
