"""Thread-safe telemetry model for a live spectrum-monitoring dashboard.

The monitor consumes observations from an external acquisition loop. It does
not create a scanner, tune an SDR, or claim that a GUI is included.
"""
from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class SpectrumChannelState:
    frequency_hz: float
    occupied: bool
    interference_type: str
    snr_db: float
    timestamp_s: float


@dataclass(frozen=True)
class SpectrumDashboardSnapshot:
    channels: tuple[SpectrumChannelState, ...]
    updated_at_s: float | None
    occupied_count: int
    available_count: int
    interference_count: int


class SpectrumMonitor:
    """Accepts timestamped channel updates and returns immutable dashboard data."""

    def __init__(self):
        self._lock = RLock()
        self._channels: dict[float, SpectrumChannelState] = {}

    def update(
        self,
        frequency_hz: float,
        *,
        occupied: bool,
        interference_type: str,
        snr_db: float,
        timestamp_s: float,
    ) -> SpectrumDashboardSnapshot:
        frequency = float(frequency_hz)
        snr = float(snr_db)
        timestamp = float(timestamp_s)
        if frequency <= 0:
            raise ValueError("frequency_hz must be positive")
        if interference_type not in ("none", "broadband", "narrowband"):
            raise ValueError("unsupported interference_type")
        if not all(value == value and abs(value) != float("inf") for value in (snr, timestamp)):
            raise ValueError("snr_db and timestamp_s must be finite")
        state = SpectrumChannelState(
            frequency, bool(occupied), interference_type, snr, timestamp
        )
        with self._lock:
            previous = self._channels.get(frequency)
            if previous is not None and timestamp < previous.timestamp_s:
                raise ValueError("stale channel update")
            self._channels[frequency] = state
            return self._snapshot_locked()

    def snapshot(self) -> SpectrumDashboardSnapshot:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> SpectrumDashboardSnapshot:
        channels = tuple(self._channels[key] for key in sorted(self._channels))
        if not channels:
            return SpectrumDashboardSnapshot((), None, 0, 0, 0)
        return SpectrumDashboardSnapshot(
            channels=channels,
            updated_at_s=max(item.timestamp_s for item in channels),
            occupied_count=sum(item.occupied for item in channels),
            available_count=sum(
                not item.occupied and item.interference_type == "none"
                for item in channels
            ),
            interference_count=sum(item.interference_type != "none" for item in channels),
        )
