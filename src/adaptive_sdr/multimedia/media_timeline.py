"""Shared sender-side monotonic media-session PTS alignment.

Create one timeline per media session, start it once using the sender's
monotonic clock, and pass the same instance to audio and video sources.
A new session uses a new timeline instance; closed timelines cannot restart.
"""
from dataclasses import dataclass
from enum import Enum
import threading

from adaptive_sdr.mac.architecture import UINT64_MAX
from adaptive_sdr.multimedia.architecture import AudioConfig, FrameStamp, VideoConfig


class MediaTimelineState(str, Enum):
    NEW = "new"
    ACTIVE = "active"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class MediaTimelineSnapshot:
    state: MediaTimelineState
    origin_ns: int | None
    audio_frames: int
    video_frames: int
    last_audio_pts_ns: int | None
    last_video_pts_ns: int | None


class MediaSessionTimeline:
    """Map both capture tracks into one session-relative PTS domain.

    captured_ns must come from the same sender-local monotonic clock for
    both sources. Track sequence numbers remain source-owned. PTS must increase
    strictly within each track; capture jitter may produce overlapping frame
    intervals. Sender time is never compared
    with a receiver clock; clock-rate drift is not estimated here.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._state = MediaTimelineState.NEW
        self._origin_ns = None
        self._last = {"audio": None, "video": None}
        self._counts = {"audio": 0, "video": 0}

    @staticmethod
    def _time(value, label):
        if type(value) is not int or not 0 <= value <= UINT64_MAX:
            raise ValueError(f"invalid {label}")

    def start(self, origin_ns):
        self._time(origin_ns, "media-session monotonic origin")
        with self._lock:
            if self._state is not MediaTimelineState.NEW:
                raise RuntimeError("media timeline is single-use; create a new session")
            self._origin_ns = origin_ns
            self._state = MediaTimelineState.ACTIVE
        return self.snapshot()

    def _stamp(self, track, sequence, captured_ns, duration_ns):
        self._time(sequence, "frame sequence")
        self._time(captured_ns, "capture timestamp")
        self._time(duration_ns, "frame duration")
        if duration_ns == 0:
            raise ValueError("frame duration must be positive")
        with self._lock:
            if self._state is not MediaTimelineState.ACTIVE:
                raise RuntimeError("media timeline is not active")
            if captured_ns < self._origin_ns:
                raise ValueError("frame was captured before the media session")
            pts_ns = captured_ns - self._origin_ns
            previous = self._last[track]
            if previous is not None:
                previous_sequence, previous_pts, _previous_end = previous
                if sequence <= previous_sequence or pts_ns <= previous_pts:
                    raise ValueError(f"{track} frame sequence or PTS is not increasing")
            stamp = FrameStamp(sequence, pts_ns, duration_ns, captured_ns)
            self._last[track] = (sequence, pts_ns, stamp.end_pts_ns)
            self._counts[track] += 1
            return stamp

    def stamp_audio(self, sequence, captured_ns, config):
        if not isinstance(config, AudioConfig):
            raise ValueError("expected AudioConfig")
        return self._stamp("audio", sequence, captured_ns, config.duration_ns)

    def stamp_video(self, sequence, captured_ns, config):
        if not isinstance(config, VideoConfig):
            raise ValueError("expected VideoConfig")
        duration = config.pts_ns(sequence + 1) - config.pts_ns(sequence)
        return self._stamp("video", sequence, captured_ns, duration)

    def close(self):
        with self._lock:
            if self._state is MediaTimelineState.CLOSED:
                return
            self._state = MediaTimelineState.CLOSED

    def snapshot(self):
        with self._lock:
            audio = self._last["audio"]
            video = self._last["video"]
            return MediaTimelineSnapshot(
                self._state, self._origin_ns, self._counts["audio"],
                self._counts["video"], audio[1] if audio else None,
                video[1] if video else None,
            )
