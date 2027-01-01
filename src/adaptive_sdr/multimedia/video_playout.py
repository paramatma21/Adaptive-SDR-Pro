"""Phase 10.13: bounded decoded-video buffering and PTS-based playout.

This is a device-independent scheduler. It accepts decoded RGB24 frames and
returns at most one frame per poll; it never opens a display or media device.
All calls must be serialized and use one local monotonic clock.
"""
from dataclasses import dataclass
from enum import Enum

from adaptive_sdr.multimedia.architecture import RGB24Frame, VideoConfig


class VideoPlayoutState(str, Enum):
    RUNNING = "running"
    CLOSED = "closed"


class VideoPlayoutStatus(str, Enum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    LATE = "late"
    OVERFLOW = "overflow"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class VideoPlayoutConfig:
    capacity_frames: int = 8
    target_delay_ns: int = 100_000_000
    max_frame_age_ns: int = 500_000_000
    max_lateness_ns: int = 100_000_000

    def __post_init__(self):
        if type(self.capacity_frames) is not int or not 1 <= self.capacity_frames <= 240:
            raise ValueError("video playout capacity must be 1..240 frames")
        if type(self.target_delay_ns) is not int or not 0 <= self.target_delay_ns <= 2_000_000_000:
            raise ValueError("invalid video playout target delay")
        if type(self.max_frame_age_ns) is not int or not 1 <= self.max_frame_age_ns <= 10_000_000_000:
            raise ValueError("invalid maximum video frame age")
        if type(self.max_lateness_ns) is not int or not 0 <= self.max_lateness_ns <= 2_000_000_000:
            raise ValueError("invalid maximum video frame lateness")


@dataclass(frozen=True, slots=True)
class VideoPlayoutResult:
    status: VideoPlayoutStatus
    frame: RGB24Frame | None = None
    dropped_before_frame: int = 0


@dataclass(frozen=True, slots=True)
class VideoPlayoutSnapshot:
    state: VideoPlayoutState
    queued_frames: int
    accepted_frames: int
    played_frames: int
    duplicate_frames: int
    late_frames: int
    expired_frames: int
    overflow_frames: int
    catchup_drops: int
    last_played_sequence: int | None
    next_due_ns: int | None


@dataclass(slots=True)
class _QueuedFrame:
    frame: RGB24Frame
    arrival_ns: int


class VideoFrameScheduler:
    """Bounded PTS scheduler for decoded frames.

    The first media PTS establishes a local playout anchor. Before playback
    starts, an earlier out-of-order frame may move that anchor backwards so
    startup reordering is preserved. Once a frame is emitted, the anchor is
    fixed. Remote capture timestamps are never compared with this receiver's
    local clock.

    If polling falls behind, older due frames are discarded and only the
    newest due frame is returned. This avoids burst catch-up and bounds
    display latency. A caller must serialize push(), poll(), snapshot() and
    close().
    """

    def __init__(self, config=None, *, video_config=None):
        self.config = VideoPlayoutConfig() if config is None else config
        if not isinstance(self.config, VideoPlayoutConfig):
            raise ValueError("invalid video playout configuration")
        if video_config is not None and not isinstance(video_config, VideoConfig):
            raise ValueError("invalid video format")
        self.video_config = video_config
        self._state = VideoPlayoutState.RUNNING
        self._clock = None
        self._anchor_pts = None
        self._anchor_arrival = None
        self._started = False
        self._queue = {}
        # Cache PTS ordering between mutations. The receive/playout loop often
        # polls and snapshots the same bounded queue several times per frame.
        self._ordered_cache = None
        self._accepted = self._played = self._duplicates = 0
        self._late = self._expired = self._overflow = self._catchup = 0
        self._last_sequence = None
        self._last_end_pts = None

    def _advance(self, now_ns):
        if type(now_ns) is not int or now_ns < 0 or (self._clock is not None and now_ns < self._clock):
            raise ValueError("invalid or backwards video playout clock")
        self._clock = now_ns

    def _due(self, frame):
        return self._anchor_arrival + self.config.target_delay_ns + (frame.stamp.pts_ns - self._anchor_pts)

    def _invalidate_ordered(self):
        self._ordered_cache = None

    def _ordered(self):
        if self._ordered_cache is None:
            self._ordered_cache = tuple(sorted(
                self._queue.values(),
                key=lambda item: (item.frame.stamp.pts_ns, item.frame.stamp.sequence),
            ))
        return self._ordered_cache

    def push(self, frame, now_ns):
        self._advance(now_ns)
        if self._state == VideoPlayoutState.CLOSED:
            return VideoPlayoutResult(VideoPlayoutStatus.CLOSED)
        if not isinstance(frame, RGB24Frame):
            raise ValueError("expected a decoded RGB24 video frame")
        if self.video_config is None:
            self.video_config = frame.config
        elif frame.config != self.video_config:
            raise ValueError("video frame format changed within the playout session")

        stamp = frame.stamp
        if (self._last_sequence is not None
                and (stamp.sequence <= self._last_sequence or stamp.pts_ns < self._last_end_pts)):
            self._late += 1
            return VideoPlayoutResult(VideoPlayoutStatus.LATE)
        if any(item.frame.stamp.sequence == stamp.sequence
               or item.frame.stamp.pts_ns == stamp.pts_ns for item in self._queue.values()):
            self._duplicates += 1
            return VideoPlayoutResult(VideoPlayoutStatus.DUPLICATE)
        if self._started and stamp.pts_ns < self._anchor_pts:
            self._late += 1
            return VideoPlayoutResult(VideoPlayoutStatus.LATE)

        if not self._started and (self._anchor_pts is None or stamp.pts_ns < self._anchor_pts):
            self._anchor_pts = stamp.pts_ns
            self._anchor_arrival = now_ns

        self._queue[stamp.sequence] = _QueuedFrame(frame, now_ns)
        self._invalidate_ordered()
        self._accepted += 1
        if len(self._queue) > self.config.capacity_frames:
            oldest = min(self._queue.values(),
                         key=lambda item: (item.frame.stamp.pts_ns, item.frame.stamp.sequence))
            del self._queue[oldest.frame.stamp.sequence]
            self._invalidate_ordered()
            self._overflow += 1
            if oldest.frame.stamp.sequence == stamp.sequence:
                return VideoPlayoutResult(VideoPlayoutStatus.OVERFLOW)
        return VideoPlayoutResult(VideoPlayoutStatus.ACCEPTED)

    def _expire(self, now_ns):
        expired = [
            seq for seq, item in self._queue.items()
            if now_ns - item.arrival_ns > self.config.max_frame_age_ns
        ]
        for seq in expired:
            del self._queue[seq]
        if expired:
            self._invalidate_ordered()
        self._expired += len(expired)
        return len(expired)

    def poll(self, now_ns):
        self._advance(now_ns)
        if self._state == VideoPlayoutState.CLOSED:
            return None
        self._expire(now_ns)
        # PTS order is also due-time order, so stop at the first future frame
        # instead of allocating and scanning a second list of all due frames.
        ordered = self._ordered()
        selected = None
        due_count = 0
        for item in ordered:
            if self._due(item.frame) > now_ns:
                break
            selected = item
            due_count += 1
        if selected is None:
            return None

        dropped = due_count - 1
        for index in range(due_count):
            del self._queue[ordered[index].frame.stamp.sequence]
        self._invalidate_ordered()
        self._catchup += dropped
        lateness = now_ns - self._due(selected.frame)
        if lateness > self.config.max_lateness_ns:
            self._late += due_count
            return None

        frame = selected.frame
        self._started = True
        self._last_sequence = frame.stamp.sequence
        self._last_end_pts = frame.stamp.end_pts_ns
        self._played += 1
        return VideoPlayoutResult(VideoPlayoutStatus.ACCEPTED, frame, dropped)

    def snapshot(self, now_ns):
        self._advance(now_ns)
        if self._state == VideoPlayoutState.RUNNING:
            self._expire(now_ns)
        ordered = self._ordered()
        next_due = self._due(ordered[0].frame) if ordered else None
        return VideoPlayoutSnapshot(
            self._state, len(self._queue), self._accepted, self._played,
            self._duplicates, self._late, self._expired, self._overflow,
            self._catchup, self._last_sequence, next_due,
        )

    def reset(self, now_ns):
        """Discard queued frames and restart PTS anchoring after a decoder reset."""
        self._advance(now_ns)
        if self._state == VideoPlayoutState.CLOSED:
            return
        self._queue.clear()
        self._invalidate_ordered()
        self._anchor_pts = None
        self._anchor_arrival = None
        self._started = False
        self._last_sequence = None
        self._last_end_pts = None

    def close(self, now_ns):
        self._advance(now_ns)
        self._queue.clear()
        self._invalidate_ordered()
        self._state = VideoPlayoutState.CLOSED
