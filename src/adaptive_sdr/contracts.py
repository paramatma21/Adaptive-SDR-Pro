"""Hardware-independent architectural data contracts."""
from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class LinkTelemetry:
    monotonic_ns: int
    snr_db: float
    packet_error_rate: float
    payload_goodput_bps: float

    def __post_init__(self):
        if self.monotonic_ns < 0:
            raise ValueError('negative timestamp')
        if not all(math.isfinite(x) for x in (self.snr_db, self.packet_error_rate, self.payload_goodput_bps)):
            raise ValueError('non-finite telemetry')
        if not 0 <= self.packet_error_rate <= 1 or self.payload_goodput_bps < 0:
            raise ValueError('invalid link metrics')


@dataclass(frozen=True, slots=True)
class StreamStatus:
    running: bool = False
    underflows: int = 0
    overflows: int = 0

    def __post_init__(self):
        if min(self.underflows, self.overflows) < 0:
            raise ValueError('negative counter')
