"""Coordinated sender-side audio/video capture session.

Owns one MediaSessionTimeline and starts/stops two already-constructed
capture sources that share that exact timeline instance. No devices are
opened until start() is explicitly called.
"""
from dataclasses import dataclass
from enum import Enum
import threading
import time

from adaptive_sdr.mac.architecture import UINT64_MAX
from adaptive_sdr.multimedia.architecture import PCM16Frame, RGB24Frame
from adaptive_sdr.multimedia.media_timeline import (
    MediaSessionTimeline, MediaTimelineState,
)


class MediaCaptureSessionState(str, Enum):
    NEW = "new"
    RUNNING = "running"
    FAILED = "failed"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class MediaCaptureBatch:
    audio: PCM16Frame | None
    video: RGB24Frame | None
    captured_at_ns: int


@dataclass(frozen=True, slots=True)
class MediaCaptureSessionSnapshot:
    state: MediaCaptureSessionState
    audio_batches: int
    video_batches: int
    empty_polls: int
    error: str | None
    timeline: object


class MediaCaptureSession:
    """Own a paired capture lifecycle and shared sender-side PTS origin.

    Construct AudioCapture and a ScheduledVideoSource with the same timeline
    and same sender monotonic clock, then pass them here. The origin lead
    defaults to the audio source's bounded capture-age window so ADC
    backdating on the first callback cannot precede the session origin.
    Video may run in its source worker or deterministic manual service mode.
    """

    def __init__(self, audio_source, video_source, timeline, *,
                 clock=time.monotonic_ns, origin_lead_ns=None,
                 background_video=True):
        if not isinstance(timeline, MediaSessionTimeline):
            raise ValueError("expected MediaSessionTimeline")
        if getattr(audio_source, "timeline", None) is not timeline:
            raise ValueError("audio source must use this shared timeline")
        if getattr(video_source, "timeline", None) is not timeline:
            raise ValueError("video source must use this shared timeline")
        if not callable(clock) or type(background_video) is not bool:
            raise ValueError("invalid clock or video execution mode")
        if origin_lead_ns is None:
            origin_lead_ns = getattr(audio_source, "max_age_ns", 100_000_000)
        if type(origin_lead_ns) is not int or not 0 <= origin_lead_ns <= UINT64_MAX:
            raise ValueError("invalid media-session origin lead")
        self.audio = audio_source
        self.video = video_source
        self.timeline = timeline
        self._clock = clock
        self.origin_lead_ns = origin_lead_ns
        self.background_video = background_video
        self._lock = threading.RLock()
        self._state = MediaCaptureSessionState.NEW
        self._audio_batches = self._video_batches = self._empty_polls = 0
        self._error = None

    def _now(self):
        value = self._clock()
        if type(value) is not int or not 0 <= value <= UINT64_MAX:
            raise ValueError("invalid sender monotonic clock")
        return value

    def start(self):
        with self._lock:
            if self._state is not MediaCaptureSessionState.NEW:
                raise RuntimeError("media capture session is single-use")
            started_audio = started_video = False
            try:
                now = self._now()
                origin = max(0, now - self.origin_lead_ns)
                self.timeline.start(origin)
                self.audio.start()
                started_audio = True
                self.video.start(background=self.background_video)
                started_video = True
                self._state = MediaCaptureSessionState.RUNNING
                return self.snapshot()
            except Exception as exc:
                self._state = MediaCaptureSessionState.FAILED
                self._error = f"{type(exc).__name__}: {exc}"
                if started_video:
                    try:
                        self.video.close()
                    except Exception:
                        pass
                if started_audio:
                    try:
                        self.audio.close()
                    except Exception:
                        pass
                self.timeline.close()
                raise RuntimeError(self._error) from exc

    def service(self):
        """Poll one latest audio frame and service/read video in manual mode."""
        with self._lock:
            if self._state is not MediaCaptureSessionState.RUNNING:
                raise RuntimeError("media capture session is not running")
            try:
                if not self.background_video:
                    self.video.service()
                audio = self.audio.read()
                video = self.video.read()
                if audio is not None and not isinstance(audio, PCM16Frame):
                    raise ValueError("audio source returned an invalid PCM16 frame")
                if video is not None and not isinstance(video, RGB24Frame):
                    raise ValueError("video source returned an invalid RGB24 frame")
                if audio is not None:
                    self._audio_batches += 1
                if video is not None:
                    self._video_batches += 1
                if audio is None and video is None:
                    self._empty_polls += 1
                return MediaCaptureBatch(audio, video, self._now())
            except Exception as exc:
                self._state = MediaCaptureSessionState.FAILED
                self._error = f"{type(exc).__name__}: {exc}"
                raise

    def snapshot(self):
        with self._lock:
            return MediaCaptureSessionSnapshot(
                self._state, self._audio_batches, self._video_batches,
                self._empty_polls, self._error, self.timeline.snapshot(),
            )

    def close(self):
        with self._lock:
            if self._state is MediaCaptureSessionState.CLOSED:
                return
            errors = []
            for label, source in (("video", self.video), ("audio", self.audio)):
                try:
                    source.close()
                except Exception as exc:
                    errors.append(f"{label} close: {type(exc).__name__}: {exc}")
            self.timeline.close()
            self._state = MediaCaptureSessionState.CLOSED
            if errors:
                self._error = "; ".join(errors)
                raise RuntimeError(self._error)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
