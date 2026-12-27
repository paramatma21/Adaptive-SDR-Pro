"""Phase 10.24 — unified multimedia MAC receive demultiplexer.

Validated MAC ServiceIndications are routed to the existing PTT/audio,
H.264 video, and PTT control receive paths. This layer does not own MAC
reassembly, codecs, playout devices, or PHY/RF resources.
"""
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from adaptive_sdr.mac.architecture import ServiceIndication, UINT64_MAX, _uint
from adaptive_sdr.multimedia.architecture import MediaRoute


class MediaMacReceiveDisposition(str, Enum):
    AUDIO = "audio"
    VIDEO = "video"
    CONTROL = "control"
    UNKNOWN_STREAM = "unknown_stream"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class MediaMacReceiveResult:
    disposition: MediaMacReceiveDisposition
    indication: ServiceIndication | None
    output: object | None = None

    @property
    def routed(self):
        return self.disposition in (
            MediaMacReceiveDisposition.AUDIO,
            MediaMacReceiveDisposition.VIDEO,
            MediaMacReceiveDisposition.CONTROL,
        )


@dataclass(frozen=True, slots=True)
class MediaMacReceiveSnapshot:
    received: int
    audio: int
    video: int
    control: int
    unknown_stream: int
    invalid: int
    closed: bool


class MediaMacReceiveCoordinator:
    """Route one established session's inbound MAC SDUs to media consumers.

    Calls must be serialized with the PTT/audio/video owners. Audio playout
    receives the original MAC indication so VoiceReceiver performs token,
    peer, sequence, and receiver-age checks before jitter admission. Video
    indications enter the existing bounded H.264 reassembly/recovery pipeline.
    PTT control indications are decoded by the existing PttController.
    """

    def __init__(self, audio_playout, video_receiver, ptt_controller):
        for value, names, label in (
            (audio_playout, ("receive", "controller", "serialized"), "audio playout receiver"),
            (video_receiver, ("receive", "notify_loss", "poll", "close", "session_id"),
             "video receive pipeline"),
            (ptt_controller, ("on_indication", "session_id"), "PTT controller"),
        ):
            if value is None or any(not hasattr(value, name) for name in names):
                raise ValueError("invalid " + label)
        controller = audio_playout.controller
        if controller is not ptt_controller:
            raise ValueError("audio playout and coordinator must share the same PTT controller")
        if video_receiver.session_id != ptt_controller.session_id:
            raise ValueError("video receiver and PTT controller must share the same MAC session")
        self.audio_playout = audio_playout
        self.video_receiver = video_receiver
        self.ptt_controller = ptt_controller
        self._clock = None
        self._counts = Counter()
        self._received = 0
        self._closed = False

    @property
    def session_id(self):
        return self.ptt_controller.session_id

    def _advance(self, now_ns):
        _uint(now_ns, UINT64_MAX, "multimedia MAC receive clock")
        if self._clock is not None and now_ns < self._clock:
            raise ValueError("multimedia MAC receive clock moved backwards")
        self._clock = now_ns

    def receive(self, indication, now_ns):
        """Dispatch one CRC-checked, reassembled MAC ServiceIndication."""
        self._advance(now_ns)
        if self._closed:
            raise RuntimeError("multimedia MAC receive coordinator is closed")
        if (not isinstance(indication, ServiceIndication)
                or indication.received_ns > now_ns):
            self._counts[MediaMacReceiveDisposition.INVALID] += 1
            return MediaMacReceiveResult(MediaMacReceiveDisposition.INVALID, None)
        if indication.stream_id == MediaRoute.AUDIO.stream_id:
            disposition = MediaMacReceiveDisposition.AUDIO
            output = self.audio_playout.receive(indication)
        elif indication.stream_id == MediaRoute.VIDEO.stream_id:
            disposition = MediaMacReceiveDisposition.VIDEO
            output = self.video_receiver.receive(indication, now_ns)
        elif indication.stream_id == MediaRoute.CONTROL.stream_id:
            disposition = MediaMacReceiveDisposition.CONTROL
            # AudioPlayoutScheduler owns the shared PTT lock and clock.
            with self.audio_playout.serialized() as audio_now:
                if indication.received_ns > audio_now:
                    self._counts[MediaMacReceiveDisposition.INVALID] += 1
                    return MediaMacReceiveResult(MediaMacReceiveDisposition.INVALID, None)
                output = self.ptt_controller.on_indication(indication, audio_now)
        else:
            disposition = MediaMacReceiveDisposition.UNKNOWN_STREAM
            output = None
        self._received += 1
        self._counts[disposition] += 1
        return MediaMacReceiveResult(disposition, indication, output)

    def notify_video_loss(self, first_missing_sequence, last_missing_sequence, now_ns):
        """Forward known full-frame transport loss to H.264 recovery."""
        self._advance(now_ns)
        if self._closed:
            raise RuntimeError("multimedia MAC receive coordinator is closed")
        return self.video_receiver.notify_loss(
            first_missing_sequence, last_missing_sequence, now_ns
        )

    def poll_video(self, now_ns):
        """Poll the existing video receive pipeline for its next due RGB frame."""
        self._advance(now_ns)
        if self._closed:
            return None
        return self.video_receiver.poll(now_ns)

    def snapshot(self):
        return MediaMacReceiveSnapshot(
            self._received,
            self._counts[MediaMacReceiveDisposition.AUDIO],
            self._counts[MediaMacReceiveDisposition.VIDEO],
            self._counts[MediaMacReceiveDisposition.CONTROL],
            self._counts[MediaMacReceiveDisposition.UNKNOWN_STREAM],
            self._counts[MediaMacReceiveDisposition.INVALID],
            self._closed,
        )

    def close(self, now_ns):
        self._advance(now_ns)
        if self._closed:
            return
        self.video_receiver.close(now_ns)
        self._closed = True
