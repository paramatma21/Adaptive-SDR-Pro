"""H.264 access-unit packetization over the shared live MAC service."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from threading import RLock

from adaptive_sdr.desktop.services.mac import MacCommunicationService
from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.multimedia.architecture import MediaRoute
from adaptive_sdr.multimedia.video_recovery import KeyframeRequest
from adaptive_sdr.multimedia.video_transport import (
    VideoPacketizer, VideoPacketizerConfig,
)


@dataclass(frozen=True, slots=True)
class MacVideoSnapshot:
    transmitted_frames: int
    transmitted_sdus: int
    rejected_frames: int
    received_indications: int
    dropped_indications: int
    keyframe_requests_sent: int
    keyframe_requests_received: int
    last_error: str | None


class MacVideoTransport:
    """Bridge H.264 access units and reassembled MAC video SDUs.

    The VideoPacketizer creates bounded VIDEO-stream SDUs. The MAC owns its
    own PDU fragmentation, sequencing and selected delivery policy. Incoming
    ServiceIndications are handed to the existing VideoPlaybackWorker, which
    owns video reassembly, recovery, decode and playout.
    """

    def __init__(
        self,
        mac: MacCommunicationService,
        *,
        playback_worker=None,
        max_sdu_bytes: int = 4096,
        max_chunks_per_frame: int = 128,
        receive_queue_limit: int = 64,
        on_keyframe_request=None,
    ) -> None:
        if not isinstance(mac, MacCommunicationService):
            raise ValueError("expected a MacCommunicationService")
        if playback_worker is not None and not callable(
            getattr(playback_worker, "receive", None)
        ):
            raise ValueError("playback_worker must provide receive()")
        if type(receive_queue_limit) is not int or receive_queue_limit < 1:
            raise ValueError("receive_queue_limit must be positive")
        if on_keyframe_request is not None and not callable(on_keyframe_request):
            raise ValueError("on_keyframe_request must be callable")
        self.mac = mac
        session_id = bytes.fromhex(mac.runtime.node.connection.session.session_id)
        self.packetizer = VideoPacketizer(
            session_id,
            VideoPacketizerConfig(
                max_sdu_bytes=max_sdu_bytes,
                max_chunks=max_chunks_per_frame,
            ),
        )
        self.playback_worker = playback_worker
        self._on_keyframe_request = on_keyframe_request
        self._received = deque()
        self._limit = receive_queue_limit
        self._lock = RLock()
        self._tx_frames = self._tx_sdus = self._rejected = 0
        self._rx = self._dropped = 0
        self._keyframe_requests_sent = self._keyframe_requests_received = 0
        self._last_error = None
        self._closed = False
        self.mac.add_delivery_handler(self._on_delivery)

    def set_keyframe_request_handler(self, callback) -> None:
        if callback is not None and not callable(callback):
            raise ValueError("keyframe request handler must be callable")
        with self._lock:
            if self._closed:
                raise RuntimeError("MAC video transport is closed")
            self._on_keyframe_request = callback

    def transmit_access_unit(self, frame) -> bool:
        """Packetize one H.264 access unit and submit its SDUs as best effort."""
        with self._lock:
            if self._closed:
                raise RuntimeError("MAC video transport is closed")
            try:
                packets = self.packetizer.packetize(frame)
                if not packets:
                    raise ValueError("video packetizer returned an empty access unit")
                accepted = 0
                for payload in packets:
                    result = self.mac.submit(
                        payload,
                        stream_id=MediaRoute.VIDEO.stream_id,
                        policy=DeliveryPolicy.BEST_EFFORT,
                    )
                    if not result.accepted:
                        raise BufferError("MAC flow controller rejected a video SDU")
                    accepted += 1
                self._tx_frames += 1
                self._tx_sdus += accepted
                return True
            except Exception as exc:
                self._rejected += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                return False

    def _send_keyframe_request(self, request):
        if not isinstance(request, KeyframeRequest):
            raise ValueError("expected a KeyframeRequest")
        payload = b"AVKR\x01" + json.dumps(
            request.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        result = self.mac.submit(
            payload,
            stream_id=MediaRoute.CONTROL.stream_id,
            policy=DeliveryPolicy.RELIABLE,
        )
        if not result.accepted:
            raise BufferError("MAC rejected H.264 keyframe request")
        with self._lock:
            self._keyframe_requests_sent += 1

    def _on_delivery(self, indication):
        stream_id = getattr(indication, "stream_id", None)
        if stream_id == MediaRoute.CONTROL.stream_id:
            payload = getattr(indication, "payload", b"")
            if not isinstance(payload, bytes) or not payload.startswith(b"AVKR\x01"):
                return
            try:
                request = KeyframeRequest.from_dict(json.loads(payload[5:].decode("utf-8")))
                callback = self._on_keyframe_request
                if callback is not None:
                    callback(request)
                with self._lock:
                    self._keyframe_requests_received += 1
            except Exception as exc:
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
            return
        if stream_id != MediaRoute.VIDEO.stream_id:
            return
        with self._lock:
            if self._closed:
                return
            self._rx += 1
            worker = self.playback_worker
            if worker is None:
                if len(self._received) >= self._limit:
                    self._received.popleft()
                    self._dropped += 1
                self._received.append(indication)
                return
        try:
            now_ns = self.mac.runtime.radio_endpoint.session.hardware_time_ns()
            result = worker.receive(indication, now_ns)
            request = getattr(result, "keyframe_request", None)
            if request is not None:
                self._send_keyframe_request(request)
        except Exception as exc:
            with self._lock:
                self._dropped += 1
                self._last_error = f"{type(exc).__name__}: {exc}"

    def receive_indications(self, maximum: int | None = None) -> tuple:
        if maximum is not None and (type(maximum) is not int or maximum < 1):
            raise ValueError("maximum must be positive or None")
        with self._lock:
            count = len(self._received) if maximum is None else min(
                maximum, len(self._received)
            )
            return tuple(self._received.popleft() for _ in range(count))

    def snapshot(self) -> MacVideoSnapshot:
        with self._lock:
            return MacVideoSnapshot(
                self._tx_frames, self._tx_sdus, self._rejected,
                self._rx, self._dropped, self._keyframe_requests_sent,
                self._keyframe_requests_received, self._last_error,
            )

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._received.clear()
        self.mac.remove_delivery_handler(self._on_delivery)
