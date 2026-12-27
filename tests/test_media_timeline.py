import pytest

from adaptive_sdr.multimedia.architecture import AudioConfig, VideoConfig
from adaptive_sdr.multimedia.media_timeline import (
    MediaSessionTimeline, MediaTimelineState,
)


def test_audio_and_video_use_one_session_monotonic_origin():
    timeline = MediaSessionTimeline()
    timeline.start(1_000_000_000)
    audio = timeline.stamp_audio(0, 1_020_000_000, AudioConfig())
    video = timeline.stamp_video(0, 1_020_000_000, VideoConfig(16, 16))
    assert audio.pts_ns == video.pts_ns == 20_000_000
    assert audio.captured_ns == video.captured_ns == 1_020_000_000
    snap = timeline.snapshot()
    assert (snap.audio_frames, snap.video_frames) == (1, 1)
    assert snap.last_audio_pts_ns == snap.last_video_pts_ns == 20_000_000


def test_track_sequences_and_strictly_increasing_pts_are_enforced_independently():
    timeline = MediaSessionTimeline()
    timeline.start(100)
    cfg = AudioConfig()
    timeline.stamp_audio(0, 100, cfg)
    # A small capture-time jitter may make frame intervals overlap, but PTS
    # must still increase and duplicate/backward PTS must be rejected.
    assert timeline.stamp_audio(1, 110, cfg).pts_ns == 10
    with pytest.raises(ValueError, match="not increasing"):
        timeline.stamp_audio(2, 110, cfg)
    with pytest.raises(ValueError, match="not increasing"):
        timeline.stamp_audio(1, 120, cfg)
    video = timeline.stamp_video(0, 100 + 50_000_000, VideoConfig(16, 16))
    assert video.pts_ns == 50_000_000


def test_rejects_capture_before_session_and_invalid_clock_values():
    timeline = MediaSessionTimeline()
    timeline.start(500)
    with pytest.raises(ValueError, match="before"):
        timeline.stamp_audio(0, 499, AudioConfig())
    with pytest.raises(ValueError, match="origin"):
        MediaSessionTimeline().start(-1)


def test_closed_timeline_cannot_be_restarted_and_new_session_reanchors():
    first = MediaSessionTimeline()
    first.start(1_000)
    assert first.stamp_audio(0, 1_025, AudioConfig()).pts_ns == 25
    first.close()
    assert first.snapshot().state is MediaTimelineState.CLOSED
    with pytest.raises(RuntimeError, match="single-use"):
        first.start(2_000)

    second = MediaSessionTimeline()
    second.start(2_000)
    assert second.stamp_audio(0, 2_010, AudioConfig()).pts_ns == 10
    assert second.snapshot().origin_ns == 2_000


def test_invalid_track_format_is_rejected():
    timeline = MediaSessionTimeline()
    timeline.start(0)
    with pytest.raises(ValueError, match="AudioConfig"):
        timeline.stamp_audio(0, 0, VideoConfig(16, 16))
    with pytest.raises(ValueError, match="VideoConfig"):
        timeline.stamp_video(0, 0, AudioConfig())
