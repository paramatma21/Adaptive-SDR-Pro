"""Phase 9.11 — RTT/variation-based retransmission timeout and per-packet backoff.

All timing is local monotonic nanoseconds from packet release to validated
feedback observation, including application scheduling and ACK coalescing.
"""
from dataclasses import dataclass

from adaptive_sdr.mac.arq import ArqConfig
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig, BitmapAckEndpoint, BitmapSnapshot
from adaptive_sdr.mac.connection import ConnectionEndpoint
from adaptive_sdr.mac.feedback import FeedbackConfig, FeedbackDisposition
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.sequencing import SequencingConfig
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig


@dataclass(frozen=True, slots=True)
class AdaptiveRtoConfig:
    min_rto_ns: int = 50_000_000
    max_rto_ns: int = 2_000_000_000
    clock_granularity_ns: int = 1_000_000

    def __post_init__(self):
        if (type(self.min_rto_ns) is not int or type(self.max_rto_ns) is not int
                or type(self.clock_granularity_ns) is not int
                or not 1 <= self.clock_granularity_ns <= self.min_rto_ns <= self.max_rto_ns):
            raise ValueError("require 0 < granularity <= minimum RTO <= maximum RTO")


@dataclass(frozen=True, slots=True)
class RtoSnapshot:
    srtt_ns: int | None
    rttvar_ns: int | None
    last_rtt_ns: int | None
    rto_ns: int
    samples: int


class RtoEstimator:
    """Integer nanosecond smoothed RTT and RTT variation; bounded base RTO.

    On the first sample SRTT = RTT, RTTVAR = RTT/2. Later samples use
    1/8 and 1/4 smoothing, based on the previous SRTT. RTO is SRTT plus
    max(clock granularity, four times RTTVAR), clipped to configured bounds.
    """

    def __init__(self,initial_rto_ns: int = 250_000_000,
                 config: AdaptiveRtoConfig | None = None):
        if config is not None and not isinstance(config,AdaptiveRtoConfig):
            raise ValueError("expected RTO estimator configuration")
        self.config = config if config is not None else AdaptiveRtoConfig()
        if (type(initial_rto_ns) is not int
                or not self.config.min_rto_ns <= initial_rto_ns <= self.config.max_rto_ns):
            raise ValueError("initial RTO outside configured bounds")
        self._srtt = self._rttvar = self._last_rtt = None
        self._rto = initial_rto_ns
        self._samples = 0

    @property
    def rto_ns(self):
        return self._rto

    def observe(self,rtt_ns: int) -> int:
        if type(rtt_ns) is not int or rtt_ns < 1:
            raise ValueError("RTT sample must be positive integral nanoseconds")
        if self._srtt is None:
            self._srtt = rtt_ns
            self._rttvar = rtt_ns//2
        else:
            # Deviation must use the previous smoothed RTT.
            error = abs(self._srtt-rtt_ns)
            self._rttvar = (3*self._rttvar+error+2)//4
            self._srtt = (7*self._srtt+rtt_ns+4)//8
        self._last_rtt = rtt_ns
        raw = self._srtt+max(self.config.clock_granularity_ns,4*self._rttvar)
        self._rto = min(self.config.max_rto_ns,max(self.config.min_rto_ns,raw))
        self._samples += 1
        return self._rto

    def retry_timeout(self,previous_rto_ns: int,timeout_driven: bool) -> int:
        """Back off an individual packet; do not alter existing other deadlines."""
        if (type(previous_rto_ns) is not int or previous_rto_ns < 1
                or type(timeout_driven) is not bool):
            raise ValueError("invalid retry timing")
        previous = previous_rto_ns*2 if timeout_driven else previous_rto_ns
        return min(self.config.max_rto_ns,max(self._rto,previous))

    def snapshot(self) -> RtoSnapshot:
        return RtoSnapshot(self._srtt,self._rttvar,self._last_rtt,self._rto,self._samples)


@dataclass(frozen=True, slots=True)
class AdaptiveTimeoutSnapshot:
    active: bool
    timing: RtoSnapshot
    ambiguous_acks_skipped: int
    zero_duration_acks_skipped: int
    additional_bitmap_samples_skipped: int
    feedback_groups_observed: int
    timeout_retransmissions: int
    nack_accelerated_retransmissions: int
    bitmap: BitmapSnapshot


class AdaptiveTimeoutEndpoint(BitmapAckEndpoint):
    """Bitmap/window ARQ with adaptive release-time RTO and per-packet backoff.

    A first-transmission ACK provides an unambiguous release-to-ACK sample.
    For a bitmap, use at most one eligible positive sample (shortest elapsed
    time) to avoid overweighting correlated ACKs or early coalescing delays.
    ACKs for retransmitted packets are never RTT samples.
    """

    def __init__(self,endpoint: ConnectionEndpoint,
                 timing_config: AdaptiveRtoConfig | None = None,
                 bitmap_config: BitmapAckConfig | None = None,
                 window_config: SlidingWindowConfig | None = None,
                 arq_config: ArqConfig | None = None,
                 feedback_config: FeedbackConfig | None = None,
                 sequencing_config: SequencingConfig | None = None,
                 fragmentation_config: FragmentationConfig | None = None):
        if arq_config is not None and not isinstance(arq_config,ArqConfig):
            raise ValueError("expected ARQ configuration")
        if bitmap_config is not None and not isinstance(bitmap_config,BitmapAckConfig):
            raise ValueError("expected bitmap configuration")
        ac = arq_config if arq_config is not None else ArqConfig()
        bc = bitmap_config if bitmap_config is not None else BitmapAckConfig()
        self._timing = RtoEstimator(ac.retry_timeout_ns,timing_config)
        if bc.flush_timeout_ns >= self._timing.config.min_rto_ns:
            raise ValueError("bitmap flush timeout must be shorter than minimum adaptive RTO")
        super().__init__(endpoint,bc,window_config,ac,feedback_config,
                         sequencing_config,fragmentation_config)
        self._ambiguous = self._zero = self._correlated = self._groups = 0
        self._timeout_retries = self._nack_retries = 0

    def _initial_rto(self):
        return self._timing.rto_ns

    def _retry_rto(self,pending,timeout_driven):
        if timeout_driven:
            self._timeout_retries += 1
        else:
            self._nack_retries += 1
        return self._timing.retry_timeout(pending.rto_ns,timeout_driven)

    def _observe_feedback_group(self,sequences,now_ns):
        self._groups += 1
        candidates = []
        for sequence in sequences:
            pending = self._pending[sequence]
            if pending.attempts != 1:
                self._ambiguous += 1
                continue
            elapsed = now_ns-pending.last_generated_ns
            if elapsed <= 0:
                self._zero += 1
                continue
            candidates.append(elapsed)
        if candidates:
            self._correlated += len(candidates)-1
            self._timing.observe(min(candidates))

    def _before_bitmap_ack(self,matched,now_ns):
        self._observe_feedback_group(matched,now_ns)

    def _apply_feedback_event(self,event,now_ns,outcomes=()):
        # The bitmap path invokes the group hook once, then applies
        # logical ACKs without standalone FeedbackMessage objects.
        if event.disposition == FeedbackDisposition.ACKNOWLEDGED and event.message is not None:
            self._observe_feedback_group((event.pending.sequence,),now_ns)
        return super()._apply_feedback_event(event,now_ns,outcomes)

    def snapshot(self,now_ns: int) -> AdaptiveTimeoutSnapshot:
        bitmap = super().snapshot(now_ns)
        return AdaptiveTimeoutSnapshot(
            bitmap.active,self._timing.snapshot(),self._ambiguous,self._zero,
            self._correlated,self._groups,self._timeout_retries,self._nack_retries,bitmap)
