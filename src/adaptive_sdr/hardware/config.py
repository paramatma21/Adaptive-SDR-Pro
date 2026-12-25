"""Explicit radio settings; no implicit RF activation."""
from dataclasses import dataclass, replace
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

    tx_frequency_hz: float | None = None
    tx_sample_rate: float | None = None
    tx_gain_db: float | None = None
    tx_bandwidth_hz: float | None = None
    tx_antenna: str | None = None

    def tx_settings(self):
        return replace(self, frequency_hz=self.tx_frequency_hz if self.tx_frequency_hz is not None else self.frequency_hz,
                       sample_rate=self.tx_sample_rate if self.tx_sample_rate is not None else self.sample_rate,
                       gain_db=self.tx_gain_db if self.tx_gain_db is not None else self.gain_db,
                       bandwidth_hz=self.tx_bandwidth_hz if self.tx_bandwidth_hz is not None else self.bandwidth_hz,
                       antenna=self.tx_antenna,
                       tx_frequency_hz=None, tx_sample_rate=None, tx_gain_db=None,
                       tx_bandwidth_hz=None, tx_antenna=None)

    def __post_init__(self):
        for value in (self.tx_frequency_hz, self.tx_sample_rate, self.tx_bandwidth_hz):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("invalid TX frequency, rate or bandwidth")
        if self.tx_gain_db is not None and not math.isfinite(self.tx_gain_db):
            raise ValueError("invalid TX gain")
        for value in (self.frequency_hz, self.sample_rate):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("frequency and rate must be positive and finite")
        if not math.isfinite(self.gain_db):
            raise ValueError("invalid gain")
        if self.bandwidth_hz is not None and (not math.isfinite(self.bandwidth_hz) or self.bandwidth_hz <= 0):
            raise ValueError("invalid bandwidth")
        if not self.channels or len(set(self.channels)) != len(self.channels) or any(c not in (0, 1) for c in self.channels):
            raise ValueError("B210 channels must be unique and in {0, 1}")
