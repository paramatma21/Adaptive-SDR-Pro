"""Phase 10.21 — packetize encoded media into bounded MAC application SDUs.

This layer preserves the existing PTT voice wire contract and video chunk
format. It creates ServiceRequest objects only; FlowController/MAC admission,
queue leasing and PHY transmission remain caller-owned.
"""
from dataclasses import dataclass

from adaptive_sdr.mac.architecture import ServiceRequest, UINT64_MAX
from adaptive_sdr.multimedia.architecture import (
    EncodedFrame, MediaKind, MediaMacBudget, MediaRoute,
)
from adaptive_sdr.multimedia.media_encoding import EncodedMediaBatch
from adaptive_sdr.multimedia.ptt import PttAudioUnit, PttController
from adaptive_sdr.multimedia.voice_transport import VoicePacket
from adaptive_sdr.multimedia.video_transport import (
    VideoPacketizer, VideoPacketizerConfig,
)


@dataclass(frozen=True, slots=True)
class MediaSduBatch:
    audio: ServiceRequest | None
    video: tuple[ServiceRequest, ...]
    audio_admitted: bool
    captured_at_ns: int | None
    audio_unit: PttAudioUnit | None = None

    @property
    def request_count(self):
        return int(self.audio is not None) + len(self.video)


class MediaSduPacketizer:
    """Create token-bound audio and bounded H.264 SDU requests.

    Audio admission is delegated to the existing PttController, so an audio
    request is created only while the local endpoint owns a valid talk floor.
    Video is split into the existing AVVD chunks, each wrapped as one VIDEO
    stream ServiceRequest. No request is submitted to the MAC here.
    """

    def __init__(self, controller, budget, *, first_request_id=1,
                 max_video_chunks=4096, max_video_age_ns=250_000_000):
        if not isinstance(controller, PttController):
            raise ValueError("expected PTT controller")
        if not isinstance(budget, MediaMacBudget):
            raise ValueError("expected negotiated MAC media budget")
        if type(first_request_id) is not int or not 0 <= first_request_id <= UINT64_MAX:
            raise ValueError("invalid first request ID")
        if type(max_video_chunks) is not int or not 1 <= max_video_chunks <= 4096:
            raise ValueError("invalid video chunk limit")
        if type(max_video_age_ns) is not int or not 1 <= max_video_age_ns <= 10_000_000_000:
            raise ValueError("invalid maximum video age")
        if budget.max_payload_bytes <= 1:
            raise ValueError("negotiated MAC budget cannot carry media")
        self.controller = controller
        self.budget = budget
        self._next_request_id = first_request_id
        self.max_video_age_ns = max_video_age_ns
        self.video_packetizer = VideoPacketizer(
            controller.session_id,
            VideoPacketizerConfig(
                budget.max_payload_bytes,
                max_chunks=max_video_chunks,
            ),
        )

    def _request(self, route, payload, now_ns):
        if self._next_request_id > UINT64_MAX:
            raise OverflowError("local MAC request ID exhausted")
        request = self.budget.request(route, self._next_request_id, payload, now_ns)
        self._next_request_id += 1
        return request

    def packetize(self, batch, now_ns):
        if not isinstance(batch, EncodedMediaBatch):
            raise ValueError("expected encoded multimedia batch")
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("invalid packetization clock")
        if batch.captured_at_ns is not None and (
                type(batch.captured_at_ns) is not int or batch.captured_at_ns < 0):
            raise ValueError("invalid capture batch timestamp")
        if batch.captured_at_ns is None and (batch.audio or batch.video):
            raise ValueError("codec-drain output has no live capture timestamp")
        if batch.captured_at_ns is not None and batch.captured_at_ns > now_ns:
            raise ValueError("capture batch timestamp is in the future")

        audio_request = None
        audio_admitted = False
        audio_unit = None
        if batch.audio:
            if len(batch.audio) != 1:
                raise ValueError("one audio capture batch may contain at most one Opus frame")
            frame = batch.audio[0]
            if not isinstance(frame, EncodedFrame) or frame.kind is not MediaKind.AUDIO:
                raise ValueError("invalid Opus audio access unit")
            if frame.stamp.captured_ns > batch.captured_at_ns:
                raise ValueError("audio frame is newer than its capture batch")
            unit = self.controller.admit(frame, now_ns)
            audio_admitted = unit is not None
            audio_unit = unit
            if unit is not None:
                payload = VoicePacket(
                    self.controller.session_id, unit.token,
                    self.controller.peer_address, frame,
                ).encode()
                audio_request = self._request(MediaRoute.AUDIO, payload, now_ns)

        video_requests = []
        for frame in batch.video:
            if not isinstance(frame, EncodedFrame) or frame.kind is not MediaKind.VIDEO:
                raise ValueError("invalid H.264 video access unit")
            if frame.stamp.captured_ns > batch.captured_at_ns:
                raise ValueError("video frame is newer than its capture batch")
            if now_ns - frame.stamp.captured_ns > self.max_video_age_ns:
                raise ValueError("video frame exceeded its MAC admission age")
            payloads = self.video_packetizer.packetize(frame)
            # Preflight request-ID exhaustion before allocating any part of
            # this frame's chunk batch.
            if self._next_request_id + len(payloads) - 1 > UINT64_MAX:
                raise OverflowError("local MAC request ID exhausted")
            video_requests.extend(
                self._request(MediaRoute.VIDEO, payload, now_ns)
                for payload in payloads
            )

        return MediaSduBatch(
            audio_request, tuple(video_requests), audio_admitted,
            batch.captured_at_ns, audio_unit,
        )
