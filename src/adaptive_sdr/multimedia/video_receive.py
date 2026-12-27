"""Phase 10.14 — integrated H.264 receive, recovery and video playout.

The pipeline consumes video-stream MAC ServiceIndications, reassembles complete
H.264 access units, applies IDR recovery, and schedules decoded RGB24 frames.
Calls must be serialized by the owning application. KeyframeRequest objects are
returned to the caller as local control intent; this module does not transmit
control messages or open media devices/radio hardware.
"""
from dataclasses import dataclass

from adaptive_sdr.mac.architecture import ServiceIndication
from adaptive_sdr.multimedia.architecture import VideoConfig
from adaptive_sdr.multimedia.h264_codec import H264Options
from adaptive_sdr.multimedia.video_playout import (
    VideoFrameScheduler,
    VideoPlayoutConfig,
    VideoPlayoutResult,
    VideoPlayoutSnapshot,
    VideoPlayoutStatus,
)
from adaptive_sdr.multimedia.video_recovery import (
    KeyframeRequest,
    VideoRecoveryReceiver,
    RecoveryResult,
    RecoverySnapshot,
    RecoveryState,
)
from adaptive_sdr.multimedia.video_transport import (
    VideoReassembler,
    VideoReassemblyConfig,
    VideoReassemblyResult,
)


@dataclass(frozen=True, slots=True)
class VideoReceiveResult:
    reassembly: VideoReassemblyResult
    recovery: RecoveryResult | None = None
    playout_statuses: tuple[VideoPlayoutStatus, ...] = ()

    @property
    def keyframe_request(self):
        return None if self.recovery is None else self.recovery.request

    @property
    def queued_frames(self):
        return sum(status == VideoPlayoutStatus.ACCEPTED for status in self.playout_statuses)


@dataclass(frozen=True, slots=True)
class VideoReceiveSnapshot:
    reassembly: dict
    recovery: RecoverySnapshot
    playout: VideoPlayoutSnapshot


class VideoReceivePipeline:
    """Single-session receive path from MAC indications to scheduled RGB24.

    The caller forwards VIDEO stream ServiceIndications from the MAC. When
    the transport/MAC layer knows that one or more complete video frames were
    lost, it must call notify_loss() before forwarding later access units.
    A sequence gap alone is not treated as loss.

    All public methods share one receiver-local monotonic clock and must be
    serialized. The caller polls poll() on its display/playout cadence and
    writes returned frames to its chosen display sink.
    """

    def __init__(
        self,
        session_id,
        config=None,
        *,
        options=None,
        reassembly_config=None,
        playout_config=None,
        decoder_factory=None,
        request_interval_ns=500_000_000,
    ):
        self.config = VideoConfig() if config is None else config
        self.options = H264Options() if options is None else options
        if not isinstance(self.config, VideoConfig):
            raise ValueError("expected VideoConfig")
        if not isinstance(self.options, H264Options):
            raise ValueError("expected H264Options")
        if reassembly_config is not None and not isinstance(reassembly_config, VideoReassemblyConfig):
            raise ValueError("expected VideoReassemblyConfig")
        if playout_config is not None and not isinstance(playout_config, VideoPlayoutConfig):
            raise ValueError("expected VideoPlayoutConfig")

        self._reassembler = VideoReassembler(session_id, reassembly_config)
        self._recovery = VideoRecoveryReceiver(
            self.config,
            self.options,
            decoder_factory=decoder_factory,
            request_interval_ns=request_interval_ns,
        )
        self._scheduler = VideoFrameScheduler(playout_config, video_config=self.config)
        self._clock = None
        self._closed = False

    @property
    def session_id(self):
        """Established MAC session identifier bound to video reassembly."""
        return self._reassembler.session_id

    def _advance(self, now_ns):
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("invalid video receive clock")
        if self._clock is not None and now_ns < self._clock:
            raise ValueError("video receive clock moved backwards")
        self._clock = now_ns

    def receive(self, indication, now_ns):
        """Process one MAC indication; complete decoded frames enter playout."""
        self._advance(now_ns)
        if self._closed:
            raise RuntimeError("video receive pipeline is closed")
        if not isinstance(indication, ServiceIndication):
            raise ValueError("expected MAC ServiceIndication")

        assembled = self._reassembler.receive(indication, now_ns)
        if assembled.frame is None:
            return VideoReceiveResult(assembled)

        recovered = self._recovery.decode(assembled.frame, now_ns)
        if recovered.state == RecoveryState.WAITING_FOR_IDR:
            self._scheduler.reset(now_ns)
        statuses = tuple(
            self._scheduler.push(frame, now_ns).status
            for frame in recovered.frames
        )
        return VideoReceiveResult(assembled, recovered, statuses)

    def notify_loss(self, first_missing_sequence, last_missing_sequence, now_ns):
        """Propagate known transport loss, clear stale playout, and request IDR."""
        self._advance(now_ns)
        if self._closed:
            raise RuntimeError("video receive pipeline is closed")
        request = self._recovery.notify_loss(
            first_missing_sequence, last_missing_sequence, now_ns
        )
        self._scheduler.reset(now_ns)
        return request

    def request_keyframe(self, now_ns):
        """Request a clean IDR refresh without declaring transport loss."""
        self._advance(now_ns)
        if self._closed:
            raise RuntimeError("video receive pipeline is closed")
        return self._recovery.request_keyframe(now_ns)

    def poll(self, now_ns) -> VideoPlayoutResult | None:
        """Return the next due RGB24 frame, or None when no frame is due."""
        self._advance(now_ns)
        if self._closed:
            return None
        return self._scheduler.poll(now_ns)

    def snapshot(self, now_ns) -> VideoReceiveSnapshot:
        self._advance(now_ns)
        return VideoReceiveSnapshot(
            self._reassembler.snapshot(),
            self._recovery.snapshot(),
            self._scheduler.snapshot(now_ns),
        )

    def close(self, now_ns):
        self._advance(now_ns)
        if self._closed:
            return
        self._recovery.close()
        self._scheduler.close(now_ns)
        self._closed = True

