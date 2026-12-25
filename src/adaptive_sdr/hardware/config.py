"""Explicit radio settings; no implicit RF activation."""
from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class RadioConfig:
    frequency_hz: float
    sample_rate: float = 4e6
    gain_db: float = 0.0
    bandwidth_hz: float | None = None
    channels: tuple[int, ...] = (0,)
    antenna: str | None = None
    serial: str | None = None

    def __post_init__(self):
        for value in (self.frequency_hz, self.sample_rate):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("frequency and rate must be positive and finite")
        if not math.isfinite(self.gain_db):
            raise ValueError("invalid gain")
        if self.bandwidth_hz is not None and (not math.isfinite(self.bandwidth_hz) or self.bandwidth_hz <= 0):
            raise ValueError("invalid bandwidth")
        if not self.channels or len(set(self.channels)) != len(self.channels) or any(c not in (0, 1) for c in self.channels):
            raise ValueError("B210 channels must be unique and in {0, 1}")
