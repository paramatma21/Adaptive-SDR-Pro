"""Phase 10.17 — coordinated audio/video playback worker.

Both receive workers run in deterministic manual mode under one coordinator.
Decoded frames enter AVSyncScheduler and are released to the speaker/display
only when their common media PTS is due on the receiver-local monotonic clock.
The application must stamp both tracks against the same media-session origin.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum
import time

from adaptive_sdr.multimedia.av_sync import AVSyncConfig, AVSyncScheduler, AVSyncOutput
from adaptive_sdr.multimedia.architecture import RGB24Frame
from adaptive_sdr.multimedia.audio_jitter import PlayoutFrame


class AVPlaybackState(str, Enum):
    NEW = "new"
    RUNNING = "running"
    FAILED = "failed"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class AVPlaybackSnapshot:
    state: AVPlaybackState
    serviced_ticks: int
    audio_frames_presented: int
    video_frames_presented: int
    audio_frames_rejected: int
    video_frames_rejected: int
    pending_audio_frames: int
    error: str | None
    synchronization: object


@dataclass(frozen=True, slots=True)
class AVPlaybackServiceResult:
    synchronization: AVSyncOutput
    audio_presented: bool
    video_presented: bool


class AVPlaybackCoordinator:
    """Coordinate deferred audio and video workers on one presentation clock.

    Construct AudioPlayoutScheduler with defer_playback=True and
    VideoPlaybackWorker with defer_sink=True. Both workers must use the same
    receiver-local monotonic clock domain as this coordinator. Call start()
    once, route incoming AUDIO/VIDEO MAC indications to receive_audio() and
    receive_video(), and call service() periodically from one application
    worker. PTT/control access must continue to use audio_playout.serialized().

    The audio and video FrameStamp.pts_ns values must share a media-session
    origin and remain increasing per track. Sender captured_ns is not used.
    """
    def __init__(self, audio_playout, video_playback, config=None, *,
                 clock=time.monotonic_ns):
        if not callable(clock):
            raise ValueError("invalid A/V coordinator clock")
        if not getattr(audio_playout, "defer_playback", False):
            raise ValueError("audio playout must enable defer_playback")
        if not getattr(video_playback, "defer_sink", False):
            raise ValueError("video playback must enable defer_sink")
        self.audio = audio_playout
        self.video = video_playback
        self.sync = AVSyncScheduler(config)
        self._clock = clock
        self._state = AVPlaybackState.NEW
        self._pending_audio = {}
        self._pending_order = deque()
        self._ticks = self._audio_presented = self._video_presented = 0
        self._audio_rejected = self._video_rejected = 0
        self._error = None

    def _check_running(self):
        if self._state != AVPlaybackState.RUNNING:
            raise RuntimeError("A/V playback coordinator is not running")

    def start(self):
        if self._state != AVPlaybackState.NEW:
            raise RuntimeError("A/V playback coordinator cannot restart")
        try:
            self.audio.start(background=False)
            self.video.start(background=False)
            self._state = AVPlaybackState.RUNNING
        except Exception as exc:
            self._state = AVPlaybackState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            try:
                self.audio.close()
            except Exception:
                pass
            try:
                self.video.close(self._clock())
            except Exception:
                pass
            raise RuntimeError(self._error) from exc

    def receive_audio(self, indication):
        self._check_running()
        return self.audio.receive(indication)

    def receive_video(self, indication, now_ns=None):
        self._check_running()
        return self.video.receive(indication, now_ns)

    def notify_video_loss(self, first_missing_sequence, last_missing_sequence,
                          now_ns=None):
        self._check_running()
        return self.video.notify_loss(first_missing_sequence,
                                      last_missing_sequence, now_ns)

    def _remember_audio(self, output, now_ns):
        frame = output.frame
        capacity = self.sync.config.audio_capacity
        while len(self._pending_order) >= capacity:
            expired_key = self._pending_order.popleft()
            self._pending_audio.pop(expired_key, None)
        if not self.sync.push_audio(frame, now_ns):
            self._audio_rejected += 1
            return
        key = id(frame)
        self._pending_audio[key] = output
        self._pending_order.append(key)

    def _take_audio(self, frame):
        key = id(frame)
        output = self._pending_audio.pop(key, None)
        if output is not None:
            try:
                self._pending_order.remove(key)
            except ValueError:
                pass
        return output

    def service(self, now_ns=None):
        """Poll both receive workers and release only timeline-due frames."""
        self._check_running()
        try:
            audio_output = self.audio.service()
            audio_now = self._clock() if now_ns is None else now_ns
            if audio_output is not None:
                if not isinstance(audio_output, PlayoutFrame):
                    raise ValueError("audio worker returned an invalid playout frame")
                self._remember_audio(audio_output, audio_now)

            video_frame = self.video.service()
            now = self._clock() if now_ns is None else now_ns
            if video_frame is not None:
                if not isinstance(video_frame, RGB24Frame):
                    raise ValueError("video worker returned an invalid RGB24 frame")
                if not self.sync.push_video(video_frame, now):
                    self._video_rejected += 1

            synchronized = self.sync.poll(now)
            audio_presented = False
            video_presented = False
            if synchronized.audio is not None:
                output = self._take_audio(synchronized.audio)
                if output is None or not self.audio.present(output, now):
                    self._audio_rejected += 1
                else:
                    self._audio_presented += 1
                    audio_presented = True
            if synchronized.video is not None:
                if self.video.present(synchronized.video):
                    self._video_presented += 1
                    video_presented = True
                else:
                    self._video_rejected += 1
            self._ticks += 1
            return AVPlaybackServiceResult(
                synchronized, audio_presented, video_presented
            )
        except Exception as exc:
            self._state = AVPlaybackState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            raise

    def snapshot(self):
        return AVPlaybackSnapshot(
            self._state, self._ticks, self._audio_presented,
            self._video_presented, self._audio_rejected,
            self._video_rejected, len(self._pending_audio), self._error,
            self.sync.snapshot(),
        )

    def close(self):
        if self._state == AVPlaybackState.CLOSED:
            return
        self._state = AVPlaybackState.CLOSED
        self.sync.close()
        errors = []
        self._pending_audio.clear()
        self._pending_order.clear()
        try:
            self.audio.close()
        except Exception as exc:
            errors.append(f"audio close: {type(exc).__name__}: {exc}")
        try:
            self.video.close(self._clock())
        except Exception as exc:
            errors.append(f"video close: {type(exc).__name__}: {exc}")
        if errors:
            self._error = "; ".join(errors)
            raise RuntimeError(self._error)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
