"""Desktop live-video service over the established H.264 and MAC pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event, RLock, Thread
import time
from typing import Callable

from adaptive_sdr.multimedia.architecture import EncodedFrame, MediaCodec, MediaKind, RGB24Frame


@dataclass(frozen=True, slots=True)
class VideoCommunicationSnapshot:
    active: bool
    captured_frames: int
    encoded_frames: int
    transmitted_access_units: int
    received_indications: int
    displayed_frames: int
    empty_capture_polls: int
    errors: int
    last_error: str | None


class VideoCommunicationService:
    """Coordinate a video source, H.264 encoder, MAC callback and playout worker.

    The transmit callback must submit the complete H.264 access unit through
    the existing video packetization/MAC admission path. Incoming MAC
    ServiceIndications are delegated to the existing VideoPlaybackWorker,
    which owns reassembly, recovery, decode and scheduled playout. This
    service never sends IQ, invents MAC admission, or creates a GUI.
    """

    def __init__(
        self,
        source,
        encoder,
        transmit_access_unit: Callable,
        playback_worker,
    ):
        for obj, methods, label in (
            (source, ("start", "service", "read", "close"), "video source"),
            (encoder, ("encode", "flush", "close"), "H.264 encoder"),
            (playback_worker, ("start", "receive", "service", "close"), "video playback worker"),
        ):
            if obj is None or any(not callable(getattr(obj, name, None)) for name in methods):
                raise ValueError(f"invalid {label} adapter")
        if not callable(transmit_access_unit):
            raise ValueError("video transmit callback must be callable")
        source_config = getattr(source, "config", None)
        encoder_config = getattr(encoder, "config", None)
        if source_config is None or source_config != encoder_config:
            raise ValueError("video source and H.264 encoder configurations must match")
        sink = getattr(playback_worker, "sink", None)
        if sink is None or not callable(getattr(sink, "read", None)):
            raise ValueError("playback worker must expose a readable video sink")
        self.source = source
        self.encoder = encoder
        self._transmit = transmit_access_unit
        self.playback = playback_worker
        self._source_background = True
        self._active = False
        self._closed = False
        self._captured = self._encoded = self._transmitted = 0
        self._received = self._displayed = self._empty = self._errors = 0
        self._last_error = None
        self._lock = RLock()
        self._tx_stop = Event()
        self._tx_worker: Thread | None = None

    def _record_error(self, exc):
        self._errors += 1
        self._last_error = f"{type(exc).__name__}: {exc}"

    @property
    def background_transmit_active(self) -> bool:
        worker = self._tx_worker
        return worker is not None and worker.is_alive()

    def start(self, *, source_background=True, playback_background=True,
              transmit_background=False):
        """Explicitly start capture and receive playout; roll back on failure."""
        if (type(source_background) is not bool or type(playback_background) is not bool
                or type(transmit_background) is not bool):
            raise ValueError("background options must be boolean")
        with self._lock:
            if self._closed or self._active:
                raise RuntimeError("video communication service cannot be started")
            playback_started = False
            try:
                self.playback.start(background=playback_background)
                playback_started = True
                self.source.start(background=source_background)
                self._source_background = source_background
                self._active = True
                self._tx_stop.clear()
                if transmit_background:
                    self._tx_worker = Thread(
                        target=self._run_transmit_background,
                        name="asdr-video-tx",
                        daemon=True,
                    )
                    self._tx_worker.start()
                return self.snapshot()
            except Exception as exc:
                self._record_error(exc)
                try:
                    self.playback.close()
                except Exception:
                    pass
                try:
                    self.source.close()
                except Exception:
                    pass
                try:
                    self.encoder.close()
                except Exception:
                    pass
                self._closed = True
                raise

    def _run_transmit_background(self):
        period_ns = getattr(self.encoder.config, "duration_ns", 66_666_667)
        period_s = max(0.001, min(0.2, period_ns / 1_000_000_000))
        while not self._tx_stop.is_set():
            started = time.monotonic()
            try:
                self.transmit_once()
            except Exception:
                self._tx_stop.set()
                break
            remaining = period_s - (time.monotonic() - started)
            if remaining > 0:
                self._tx_stop.wait(remaining)
        with self._lock:
            if not self._closed:
                self._active = False

    def request_keyframe(self):
        """Serialize peer IDR requests with the H.264 encoder."""
        with self._lock:
            self._require_active()
            request = getattr(self.encoder, "request_keyframe", None)
            if not callable(request):
                raise RuntimeError("H.264 encoder does not support keyframe requests")
            return request()

    def _require_active(self):
        if not self._active or self._closed:
            raise RuntimeError("video communication service is not active")

    def transmit_once(self):
        """Capture one fresh RGB24 frame, encode it and submit H.264 units."""
        with self._lock:
            self._require_active()
            try:
                if not self._source_background:
                    self.source.service()
                frame = self.source.read()
                if frame is None:
                    self._empty += 1
                    return 0
                if not isinstance(frame, RGB24Frame) or frame.config != self.encoder.config:
                    raise RuntimeError("video source returned an invalid or mismatched RGB24 frame")
                self._captured += 1
                units = self.encoder.encode(frame)
                if not isinstance(units, tuple) or any(
                    not isinstance(unit, EncodedFrame)
                    or unit.kind is not MediaKind.VIDEO
                    or unit.codec is not MediaCodec.H264
                    or unit.config != self.encoder.config
                    for unit in units
                ):
                    raise RuntimeError("H.264 encoder returned invalid access units")
                self._encoded += len(units)
                for unit in units:
                    accepted = self._transmit(unit)
                    if accepted is False:
                        raise BufferError("H.264 access unit was rejected by the MAC video transport")
                    self._transmitted += 1
                return len(units)
            except Exception as exc:
                self._record_error(exc)
                raise

    def receive_indication(self, indication, now_ns=None):
        """Pass an existing MAC video indication to the receive/playout pipeline."""
        with self._lock:
            self._require_active()
            try:
                result = self.playback.receive(indication, now_ns)
                self._received += 1
                return result
            except Exception as exc:
                self._record_error(exc)
                raise

    def service_playout(self):
        """Poll scheduled receive playout; decoded frames go to the latest-frame sink."""
        with self._lock:
            self._require_active()
            try:
                return self.playback.service()
            except Exception as exc:
                self._record_error(exc)
                raise

    def read_display_frame(self):
        """Consume the newest decoded RGB24 frame on the presentation/UI thread."""
        with self._lock:
            self._require_active()
            frame = self.playback.sink.read()
            if frame is not None:
                self._displayed += 1
            return frame

    def snapshot(self):
        with self._lock:
            return VideoCommunicationSnapshot(
                self._active and not self._closed,
                self._captured, self._encoded, self._transmitted,
                self._received, self._displayed, self._empty,
                self._errors, self._last_error,
            )

    def close(self):
        """Stop the transmit worker, capture, codec and receive/playout resources."""
        with self._lock:
            if self._closed:
                return
            self._tx_stop.set()
            worker = self._tx_worker
        if worker is not None:
            worker.join(timeout=3.0)
            if worker.is_alive():
                raise RuntimeError("video transmit worker did not stop")
        with self._lock:
            if self._closed:
                return
            self._active = False
            errors = []
            for label, resource in (
                ("video source", self.source),
                ("H.264 encoder", self.encoder),
                ("video playback", self.playback),
            ):
                try:
                    resource.close()
                except Exception as exc:
                    self._record_error(exc)
                    errors.append(f"{label}: {type(exc).__name__}: {exc}")
            self._closed = True
            if errors:
                raise RuntimeError("; ".join(errors))
