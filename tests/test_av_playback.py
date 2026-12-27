import pytest

from adaptive_sdr.multimedia.architecture import (
    AudioConfig, FrameStamp, PCM16Frame, RGB24Frame, VideoConfig,
)
from adaptive_sdr.multimedia.audio_jitter import PlayoutFrame, PlayoutKind
from adaptive_sdr.multimedia.av_sync import AVSyncConfig
from adaptive_sdr.multimedia.av_playback import (
    AVPlaybackCoordinator, AVPlaybackState,
)
from adaptive_sdr.multimedia.ptt import FloorToken


class Clock:
    def __init__(self, value=1_000):
        self.value = value

    def __call__(self):
        return self.value


def audio_frame(seq, pts):
    cfg = AudioConfig()
    return PCM16Frame(cfg, FrameStamp(seq, pts, cfg.duration_ns, 10),
                      bytes(cfg.pcm_bytes))


def video_frame(seq, pts):
    cfg = VideoConfig(16, 16, 25, 1)
    return RGB24Frame(cfg, FrameStamp(seq, pts, 40_000_000, 10),
                      bytes(cfg.rgb_bytes))


class FakeAudio:
    defer_playback = True

    def __init__(self, frame):
        self.frame = frame
        self.started = False
        self.closed = False
        self.presented = []

    def start(self, *, background=True):
        assert background is False
        self.started = True

    def service(self):
        frame, self.frame = self.frame, None
        if frame is None:
            return None
        return PlayoutFrame(
            b"0123456789abcdef", FloorToken(1, 1), frame,
            PlayoutKind.DECODED, 1_000, 1_000,
        )

    def present(self, output, now_ns=None):
        self.presented.append(output.frame)
        return True

    def receive(self, indication):
        return indication

    def close(self):
        self.closed = True


class FakeVideo:
    defer_sink = True

    def __init__(self, frame):
        self.frame = frame
        self.started = False
        self.closed = False
        self.presented = []

    def start(self, *, background=True):
        assert background is False
        self.started = True

    def service(self):
        frame, self.frame = self.frame, None
        return frame

    def present(self, frame):
        self.presented.append(frame)
        return True

    def receive(self, indication, now_ns=None):
        return indication

    def notify_loss(self, first, last, now_ns=None):
        return first, last

    def close(self, now_ns):
        self.closed = True


def test_coordinator_releases_audio_and_video_on_one_shared_timeline():
    clock = Clock()
    audio_frame_in = audio_frame(0, 0)
    video_frame_in = video_frame(0, 0)
    audio, video = FakeAudio(audio_frame_in), FakeVideo(video_frame_in)
    coordinator = AVPlaybackCoordinator(
        audio, video, AVSyncConfig(startup_delay_ns=100), clock=clock,
    )
    coordinator.start()

    first = coordinator.service()
    assert not first.audio_presented and not first.video_presented
    assert coordinator.snapshot().synchronization.queued_audio == 1
    assert coordinator.snapshot().synchronization.queued_video == 1

    clock.value = 1_100
    second = coordinator.service()
    assert second.audio_presented and second.video_presented
    assert audio.presented == [audio_frame_in]
    assert video.presented == [video_frame_in]
    snap = coordinator.snapshot()
    assert snap.audio_frames_presented == 1
    assert snap.video_frames_presented == 1
    assert snap.synchronization.played_audio == 1
    assert snap.synchronization.played_video == 1
    coordinator.close()
    assert audio.closed and video.closed
    assert coordinator.snapshot().state == AVPlaybackState.CLOSED


def test_coordinator_rejects_workers_without_deferred_output():
    class NotDeferred:
        defer_playback = False

    class DeferredVideo:
        defer_sink = True

    with pytest.raises(ValueError, match="defer_playback"):
        AVPlaybackCoordinator(NotDeferred(), DeferredVideo())


def test_audio_pending_frames_remain_bounded_by_sync_capacity():
    clock = Clock()
    audio = FakeAudio(audio_frame(0, 0))
    video = FakeVideo(None)
    coordinator = AVPlaybackCoordinator(
        audio, video,
        AVSyncConfig(startup_delay_ns=1_000_000, audio_capacity=1),
        clock=clock,
    )
    coordinator.start()
    coordinator.service()
    assert coordinator.snapshot().pending_audio_frames == 1
    # A second monotonically increasing frame replaces the oldest pending item.
    audio.frame = audio_frame(1, 20_000_000)
    clock.value += 1
    coordinator.service()
    assert coordinator.snapshot().pending_audio_frames <= 1
    coordinator.close()
