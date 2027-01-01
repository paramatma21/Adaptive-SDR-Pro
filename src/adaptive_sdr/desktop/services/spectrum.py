"""Desktop adapter for the cognitive-radio spectrum dashboard telemetry."""

from __future__ import annotations

from threading import RLock

from adaptive_sdr.spectrum import SpectrumDashboardSnapshot, SpectrumMonitor


class SpectrumDashboardService:
    """Expose the existing thread-safe spectrum monitor to desktop orchestration.

    RF acquisition and IQ analysis remain owned by the radio/spectrum pipeline.
    This service accepts completed channel observations and provides immutable
    snapshots for presentation code; it does not tune hardware or start streams.
    """

    def __init__(self, monitor: SpectrumMonitor | None = None) -> None:
        if monitor is not None and not isinstance(monitor, SpectrumMonitor):
            raise ValueError("monitor must be a SpectrumMonitor")
        self.monitor = monitor if monitor is not None else SpectrumMonitor()
        self._closed = False
        self._lock = RLock()

    def update_channel(
        self,
        frequency_hz: float,
        *,
        occupied: bool,
        interference_type: str,
        snr_db: float,
        timestamp_s: float,
    ) -> SpectrumDashboardSnapshot:
        """Publish one analyzed channel observation and return the new snapshot."""
        with self._lock:
            if self._closed:
                raise RuntimeError("spectrum dashboard service is closed")
            return self.monitor.update(
                frequency_hz,
                occupied=occupied,
                interference_type=interference_type,
                snr_db=snr_db,
                timestamp_s=timestamp_s,
            )

    def snapshot(self) -> SpectrumDashboardSnapshot:
        """Return the latest immutable dashboard view."""
        return self.monitor.snapshot()

    def close(self) -> None:
        """Stop accepting observations; existing telemetry remains readable."""
        with self._lock:
            self._closed = True

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed
