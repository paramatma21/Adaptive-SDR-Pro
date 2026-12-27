import pytest

from adaptive_sdr.multimedia.architecture import AudioConfig, PCM16Frame, RGB24Frame, VideoConfig
from adaptive_sdr.multimedia.media_capture import (
    MediaCaptureSession, MediaCaptureSessionState,
)
from adaptive_sdr.multimedia.media_timeline import MediaSessionTimeline


class Clock:
    def __init__(self, value=1_000_000_000):
        self.value = value

    def __call__(self):
        return self.value


class FakeAudio:
    def __init__(self, timeline, clock):
        self.timeline = timeline
        self.clock = clock
        self.max_age_ns = 100_000_000
        self.frame = None
        self.started = False
        self.closed = False

    def start(self):
        self.started = True
        stamp = self.timeline.stamp_audio(0, self.clock(), AudioConfig())
        self.frame = PCM16Frame(AudioConfig(), stamp, bytes(AudioConfig().pcm_bytes))

    def read(self):
        frame, self.frame = self.frame, None
        return frame

    def close(self):
        self.closed = True


class FakeVideo:
    def __init__(self, timeline, clock, *, fail_start=False):
        self.timeline = timeline
        self.clock = clock
        self.fail_start = fail_start
        self.started = False
        self.closed = False
        self.frame = None
        self.background = None

    def start(self, *, background=True):
        if self.fail_start:
            raise RuntimeError("video start failed")
        self.started = True
        self.background = background
        stamp = self.timeline.stamp_video(0, self.clock(), VideoConfig(16, 16))
        self.frame = RGB24Frame(VideoConfig(16, 16), stamp, bytes(VideoConfig(16, 16).rgb_bytes))

    def service(self):
        return None

    def read(self):
        frame, self.frame = self.frame, None
        return frame

    def close(self):
        self.closed = True


def build(*, fail_video=False, background=False):
    clock = Clock()
    timeline = MediaSessionTimeline()
    audio = FakeAudio(timeline, clock)
    video = FakeVideo(timeline, clock, fail_start=fail_video)
    session = MediaCaptureSession(
        audio, video, timeline, clock=clock,
        background_video=background,
    )
    return session, audio, video, timeline, clock


def test_session_starts_both_sources_on_one_origin_and_returns_paired_frames():
    session, audio, video, timeline, clock = build()
    snap = session.start()
    assert snap.state is MediaCaptureSessionState.RUNNING
    assert audio.started and video.started
    assert video.background is False
    batch = session.service()
    assert batch.audio.stamp.pts_ns == batch.video.stamp.pts_ns
    assert batch.audio.stamp.pts_ns == 100_000_000
    assert batch.captured_at_ns == clock.value
    assert session.snapshot().audio_batches == 1
    assert session.snapshot().video_batches == 1
    session.close()
    assert audio.closed and video.closed
    assert timeline.snapshot().state.value == "closed"


def test_session_requires_exact_shared_timeline_instance():
    timeline = MediaSessionTimeline()
    other = MediaSessionTimeline()
    clock = Clock()
    with pytest.raises(ValueError, match="audio source"):
        MediaCaptureSession(FakeAudio(other, clock), FakeVideo(timeline, clock),
                            timeline, clock=clock)


def test_failed_second_source_start_rolls_back_first_source_and_closes_timeline():
    session, audio, video, timeline, _ = build(fail_video=True)
    with pytest.raises(RuntimeError, match="video start failed"):
        session.start()
    assert audio.started and audio.closed
    assert video.closed is False
    assert session.snapshot().state is MediaCaptureSessionState.FAILED
    assert timeline.snapshot().state.value == "closed"


def test_manual_video_service_is_not_called_in_background_mode():
    session, _, video, _, _ = build(background=True)
    session.start()
    batch = session.service()
    assert video.background is True
    assert batch.audio is not None and batch.video is not None
    session.close()


def test_session_is_single_use_and_close_is_idempotent():
    session, _, _, _, _ = build()
    session.start()
    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="single-use"):
        session.start()
