"""Desktop audio lifecycle and media-pipeline coordinator."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event, RLock, Thread
import time
from typing import Callable


@dataclass(frozen=True, slots=True)
class AudioCommunicationSnapshot:
    active: bool
    captured_frames: int
    transmitted_frames: int
    received_frames: int
    played_frames: int
    empty_capture_polls: int
    errors: int
    last_error: str | None


class AudioCommunicationService:
    """Coordinate existing audio devices and voice pipeline callbacks.

    The injected transmit callback must perform the established PTT/Opus/voice
    MAC admission path. The receive callback must return decoded PCM frames
    from the established voice receive path. This class owns audio-device
    lifecycle and bounded polling only; it never invents PTT authorization,
    sends IQ, or bypasses MAC/PHY lease checks.
    """

    def __init__(self, capture, playback, transmit_frame: Callable,
                 receive_frames: Callable):
        for obj, methods, label in (
            (capture, ("start", "read", "close"), "audio capture"),
            (playback, ("start", "write", "close"), "audio playback"),
        ):
            if obj is None or any(not callable(getattr(obj, name, None)) for name in methods):
                raise ValueError(f"invalid {label} adapter")
        if not callable(transmit_frame) or not callable(receive_frames):
            raise ValueError("voice transmit and receive callbacks must be callable")
        self.capture = capture
        self.playback = playback
        self._transmit = transmit_frame
        self._receive = receive_frames
        self._active = False
        self._closed = False
        self._captured = self._transmitted = 0
        self._received = self._played = self._empty = self._errors = 0
        self._last_error = None
        self._lock = RLock()
        self._stop_event = Event()
        self._worker: Thread | None = None

    @property
    def background_active(self) -> bool:
        worker = self._worker
        return worker is not None and worker.is_alive()

    def start(self, *, background: bool = False):
        """Open audio devices and optionally run the 20 ms voice poll worker."""
        if type(background) is not bool:
            raise ValueError("background must be boolean")
        with self._lock:
            if self._closed or self._active:
                raise RuntimeError("audio communication service cannot be started")
            capture_started = False
            try:
                self.capture.start()
                capture_started = True
                self.playback.start()
                self._active = True
                self._stop_event.clear()
                if background:
                    self._worker = Thread(
                        target=self._run_background,
                        name="asdr-audio-io",
                        daemon=True,
                    )
                    self._worker.start()
                return self.snapshot()
            except Exception as exc:
                self._record_error(exc)
                if capture_started:
                    try:
                        self.capture.close()
                    except Exception:
                        pass
                try:
                    self.playback.close()
                except Exception:
                    pass
                raise

    def _run_background(self):
        duration_ns = getattr(getattr(self.capture, "config", None),
                              "duration_ns", 20_000_000)
        period_s = max(0.001, min(0.1, duration_ns / 1_000_000_000))
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self.capture_once()
                self.receive_once()
            except Exception:
                self._stop_event.set()
                break
            remaining = period_s - (time.monotonic() - started)
            if remaining > 0:
                self._stop_event.wait(remaining)
        with self._lock:
            if not self._closed:
                self._active = False

    def _require_active(self):
        if not self._active or self._closed:
            raise RuntimeError("audio communication service is not active")

    def _record_error(self, exc):
        self._errors += 1
        self._last_error = f"{type(exc).__name__}: {exc}"

    def capture_once(self):
        """Poll one captured PCM frame and hand it to the existing voice TX path."""
        with self._lock:
            self._require_active()
            try:
                frame = self.capture.read()
                if frame is None:
                    self._empty += 1
                    return None
                self._captured += 1
                result = self._transmit(frame)
                self._transmitted += 1
                return result
            except Exception as exc:
                self._record_error(exc)
                raise

    def receive_once(self):
        """Poll decoded PCM frames and enqueue them to the audio output device."""
        with self._lock:
            self._require_active()
            try:
                frames = self._receive()
                if frames is None:
                    return 0
                count = 0
                for frame in frames:
                    self._received += 1
                    if self.playback.write(frame) is not False:
                        self._played += 1
                    count += 1
                return count
            except Exception as exc:
                self._record_error(exc)
                raise

    def snapshot(self):
        with self._lock:
            return AudioCommunicationSnapshot(
                self._active and not self._closed, self._captured, self._transmitted,
                self._received, self._played, self._empty, self._errors, self._last_error,
            )

    def close(self):
        """Stop the poll worker and both audio devices; safe to call more than once."""
        with self._lock:
            if self._closed:
                return
            self._stop_event.set()
            worker = self._worker
        if worker is not None and worker is not Thread.current_thread if False else False:
            pass
        if worker is not None:
            worker.join(timeout=2.0)
            if worker.is_alive():
                raise RuntimeError("audio polling worker did not stop")
        with self._lock:
            if self._closed:
                return
            self._active = False
            errors = []
            for device in (self.capture, self.playback):
                try:
                    device.close()
                except Exception as exc:
                    self._record_error(exc)
                    errors.append(exc)
            self._closed = True
            if errors:
                raise RuntimeError(self._last_error) from errors[0]
