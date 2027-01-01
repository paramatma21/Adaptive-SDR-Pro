"""Desktop channel-quality dashboard over accepted MAC receiver feedback."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import RLock

from adaptive_sdr.mac.channel_feedback import ChannelFeedbackSnapshot


@dataclass(frozen=True, slots=True)
class ChannelQualitySample:
    session_id: bytes
    sequence: int
    measured_ns: int
    received_ns: int
    sinr_db: float
    snr_db: float | None
    training_evm_db: float
    training_evm_rms: float
    cfo_hz: int


@dataclass(frozen=True, slots=True)
class ChannelQualityDashboardSnapshot:
    connected_feedback: bool
    fresh: bool
    latest: ChannelQualitySample | None
    sample_count: int
    mean_sinr_db: float | None
    minimum_sinr_db: float | None
    mean_snr_db: float | None
    mean_training_evm_db: float | None
    mean_cfo_hz: float | None
    age_ns: int | None
    accepted_reports: int
    rejected_stale: int


class ChannelQualityDashboardService:
    """Aggregate only accepted receiver measurements; never synthesize metrics.

    Input is the existing ChannelFeedbackSnapshot. BER, PER, throughput, and
    RSSI are deliberately absent because they are not carried by that report.
    """

    def __init__(self, *, max_age_ns: int = 66_000_000, window_size: int = 64):
        if type(max_age_ns) is not int or max_age_ns <= 0:
            raise ValueError("max_age_ns must be a positive integer")
        if type(window_size) is not int or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        self.max_age_ns = max_age_ns
        self._samples = deque(maxlen=window_size)
        self._last_key: tuple[bytes, int] | None = None
        self._accepted = 0
        self._stale = 0
        self._closed = False
        self._lock = RLock()

    def update(self, feedback: ChannelFeedbackSnapshot, now_ns: int) -> bool:
        """Add a new fresh accepted peer report; duplicate snapshots are ignored."""
        if not isinstance(feedback, ChannelFeedbackSnapshot):
            raise ValueError("expected ChannelFeedbackSnapshot")
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("now_ns must be a nonnegative integer")
        with self._lock:
            if self._closed:
                raise RuntimeError("channel-quality dashboard service is closed")
            if not feedback.active or feedback.latest is None:
                return False
            received = feedback.latest
            report = received.report
            age = now_ns - report.measured_ns
            if age < 0:
                raise ValueError("quality report measurement is in the future")
            if age > self.max_age_ns:
                self._stale += 1
                return False
            key = (report.session_id, report.sequence)
            if self._last_key is not None:
                if key[0] == self._last_key[0] and key[1] <= self._last_key[1]:
                    return False
                if key[0] != self._last_key[0]:
                    self._samples.clear()
            q = report.quality
            sample = ChannelQualitySample(
                session_id=report.session_id,
                sequence=report.sequence,
                measured_ns=report.measured_ns,
                received_ns=received.received_ns,
                sinr_db=q.sinr_db,
                snr_db=q.snr_db,
                training_evm_db=q.training_evm_db,
                training_evm_rms=q.training_evm_rms,
                cfo_hz=q.cfo_hz,
            )
            self._samples.append(sample)
            self._last_key = key
            self._accepted += 1
            return True

    def snapshot(self, now_ns: int) -> ChannelQualityDashboardSnapshot:
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("now_ns must be a nonnegative integer")
        with self._lock:
            samples = tuple(self._samples)
            latest = samples[-1] if samples else None
            age = None if latest is None else now_ns - latest.measured_ns
            if age is not None and age < 0:
                raise ValueError("snapshot time precedes latest measurement")
            fresh = age is not None and age <= self.max_age_ns
            def mean(values):
                return sum(values) / len(values) if values else None
            snrs = [s.snr_db for s in samples if s.snr_db is not None]
            return ChannelQualityDashboardSnapshot(
                connected_feedback=latest is not None,
                fresh=fresh,
                latest=latest if fresh else None,
                sample_count=len(samples),
                mean_sinr_db=mean([s.sinr_db for s in samples]),
                minimum_sinr_db=min((s.sinr_db for s in samples), default=None),
                mean_snr_db=mean(snrs),
                mean_training_evm_db=mean([s.training_evm_db for s in samples]),
                mean_cfo_hz=mean([s.cfo_hz for s in samples]),
                age_ns=age,
                accepted_reports=self._accepted,
                rejected_stale=self._stale,
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed
