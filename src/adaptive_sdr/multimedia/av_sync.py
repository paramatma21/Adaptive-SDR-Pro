"""Phase 10.16 — shared audio/video presentation timeline.

The scheduler aligns decoded PCM16 and RGB24 frames whose PTS values belong
to the same media-session timeline. It maps that media timeline to one
receiver-local monotonic clock, keeps bounded per-track queues, and drops
stale backlog instead of bursting old media. It does not open devices.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum

from adaptive_sdr.mac.architecture import UINT64_MAX
from adaptive_sdr.multimedia.architecture import PCM16Frame, RGB24Frame


class AVSyncState(str, Enum):
    RUNNING = "running"
    CLOSED = "closed"


class AVTrack(str, Enum):
    AUDIO = "audio"
    VIDEO = "video"


@dataclass(frozen=True, slots=True)
class AVSyncConfig:
    media_origin_pts_ns: int = 0
    startup_delay_ns: int = 120_000_000
    audio_offset_ns: int = 0
    video_offset_ns: int = 0
    audio_capacity: int = 16
    video_capacity: int = 8
    max_frame_age_ns: int = 500_000_000
    max_lateness_ns: int = 100_000_000

    def __post_init__(self):
        for name in ("media_origin_pts_ns", "startup_delay_ns",
                     "audio_offset_ns", "video_offset_ns",
                     "max_frame_age_ns", "max_lateness_ns"):
            value = getattr(self, name)
            if type(value) is not int or not -UINT64_MAX <= value <= UINT64_MAX:
                raise ValueError(f"invalid {name}")
        if self.media_origin_pts_ns < 0 or self.startup_delay_ns < 0:
            raise ValueError("media origin and startup delay must be nonnegative")
        if not 1 <= self.audio_capacity <= 256 or not 1 <= self.video_capacity <= 240:
            raise ValueError("invalid A/V queue capacity")
        if self.max_frame_age_ns <= 0 or self.max_lateness_ns < 0:
            raise ValueError("invalid A/V age or lateness limit")


@dataclass(frozen=True, slots=True)
class AVSyncOutput:
    audio: PCM16Frame | None
    video: RGB24Frame | None
    audio_due_ns: int | None
    video_due_ns: int | None
    dropped_audio: int = 0
    dropped_video: int = 0


@dataclass(frozen=True, slots=True)
class AVSyncSnapshot:
    state: AVSyncState
    anchored: bool
    local_anchor_ns: int | None
    queued_audio: int
    queued_video: int
    accepted_audio: int
    accepted_video: int
    played_audio: int
    played_video: int
    expired_audio: int
    expired_video: int
    overflow_audio: int
    overflow_video: int
    late_audio: int
    late_video: int
    last_audio_pts_ns: int | None
    last_video_pts_ns: int | None


@dataclass(slots=True)
class _Queued:
    frame: PCM16Frame | RGB24Frame
    arrival_ns: int
    due_ns: int


class AVSyncScheduler:
    """Schedule audio and video against a common media PTS and local clock.

    Audio and video FrameStamp.pts_ns MUST use the same media-session origin.
    Sender captured_ns values are intentionally ignored because they belong
    to the sender's clock. The first accepted frame anchors that common PTS
    timeline to receiver-local monotonic time plus startup_delay_ns.

    Track offsets are explicit configuration in nanoseconds. The scheduler
    does not guess capture offsets or run a clock-rate servo from network
    arrival jitter. poll() returns at most the newest due frame per track.
    """

    def __init__(self, config=None):
        self.config = AVSyncConfig() if config is None else config
        if not isinstance(self.config, AVSyncConfig):
            raise ValueError("expected AVSyncConfig")
        self._state = AVSyncState.RUNNING
        self._clock = None
        self._anchor = None
        self._audio = deque()
        self._video = deque()
        self._accepted = {AVTrack.AUDIO: 0, AVTrack.VIDEO: 0}
        self._played = {AVTrack.AUDIO: 0, AVTrack.VIDEO: 0}
        self._expired = {AVTrack.AUDIO: 0, AVTrack.VIDEO: 0}
        self._overflow = {AVTrack.AUDIO: 0, AVTrack.VIDEO: 0}
        self._late = {AVTrack.AUDIO: 0, AVTrack.VIDEO: 0}
        self._last_pts = {AVTrack.AUDIO: None, AVTrack.VIDEO: None}

    def _advance(self, now_ns):
        if type(now_ns) is not int or not 0 <= now_ns <= UINT64_MAX:
            raise ValueError("invalid receiver monotonic time")
        if self._clock is not None and now_ns < self._clock:
            raise ValueError("receiver monotonic clock moved backwards")
        self._clock = now_ns

    def _due(self, pts_ns, track):
        offset = self.config.audio_offset_ns if track == AVTrack.AUDIO else self.config.video_offset_ns
        due = self._anchor + (pts_ns - self.config.media_origin_pts_ns) + offset
        if not 0 <= due <= UINT64_MAX:
            raise ValueError("mapped A/V presentation time is outside clock range")
        return due

    def _push(self, frame, now_ns, track):
        self._advance(now_ns)
        if self._state == AVSyncState.CLOSED:
            return False
        expected = PCM16Frame if track == AVTrack.AUDIO else RGB24Frame
        if not isinstance(frame, expected):
            raise ValueError(f"{track.value} track received the wrong frame type")
        pts = frame.stamp.pts_ns
        previous = self._last_pts[track]
        if previous is not None and pts <= previous:
            self._late[track] += 1
            return False
        if self._anchor is None:
            self._anchor = now_ns + self.config.startup_delay_ns
            if self._anchor > UINT64_MAX:
                raise ValueError("local A/V anchor overflow")
        due = self._due(pts, track)
        queue = self._audio if track == AVTrack.AUDIO else self._video
        capacity = self.config.audio_capacity if track == AVTrack.AUDIO else self.config.video_capacity
        queue.append(_Queued(frame, now_ns, due))
        self._last_pts[track] = pts
        self._accepted[track] += 1
        if len(queue) > capacity:
            queue.popleft()
            self._overflow[track] += 1
        return True

    def push_audio(self, frame, now_ns):
        return self._push(frame, now_ns, AVTrack.AUDIO)

    def push_video(self, frame, now_ns):
        return self._push(frame, now_ns, AVTrack.VIDEO)

    def _collect_due(self, queue, now_ns, track):
        expired = 0
        retained = deque()
        for item in queue:
            if now_ns - item.arrival_ns > self.config.max_frame_age_ns:
                expired += 1
            else:
                retained.append(item)
        queue.clear()
        queue.extend(retained)
        self._expired[track] += expired

        due_items = []
        while queue and queue[0].due_ns <= now_ns:
            due_items.append(queue.popleft())
        if not due_items:
            return None, None, 0

        selected = due_items[-1]
        dropped = len(due_items) - 1
        lateness = now_ns - selected.due_ns
        if lateness > self.config.max_lateness_ns:
            self._late[track] += len(due_items)
            return None, selected.due_ns, dropped + 1
        self._played[track] += 1
        return selected.frame, selected.due_ns, dropped

    def poll(self, now_ns):
        """Return newest due audio/video frames; never burst old queued frames."""
        self._advance(now_ns)
        if self._state == AVSyncState.CLOSED:
            return AVSyncOutput(None, None, None, None)
        audio, audio_due, dropped_audio = self._collect_due(
            self._audio, now_ns, AVTrack.AUDIO
        )
        video, video_due, dropped_video = self._collect_due(
            self._video, now_ns, AVTrack.VIDEO
        )
        return AVSyncOutput(audio, video, audio_due, video_due,
                            dropped_audio, dropped_video)

    def snapshot(self):
        return AVSyncSnapshot(
            self._state, self._anchor is not None, self._anchor,
            len(self._audio), len(self._video),
            self._accepted[AVTrack.AUDIO], self._accepted[AVTrack.VIDEO],
            self._played[AVTrack.AUDIO], self._played[AVTrack.VIDEO],
            self._expired[AVTrack.AUDIO], self._expired[AVTrack.VIDEO],
            self._overflow[AVTrack.AUDIO], self._overflow[AVTrack.VIDEO],
            self._late[AVTrack.AUDIO], self._late[AVTrack.VIDEO],
            self._last_pts[AVTrack.AUDIO], self._last_pts[AVTrack.VIDEO],
        )

    def close(self):
        self._audio.clear()
        self._video.clear()
        self._state = AVSyncState.CLOSED
