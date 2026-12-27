import pytest

from adaptive_sdr.multimedia.architecture import (
    AudioConfig, FrameStamp, PCM16Frame, RGB24Frame, VideoConfig,
)
from adaptive_sdr.multimedia.av_sync import (
    AVSyncConfig, AVSyncScheduler, AVSyncState,
)


def audio_frame(sequence, pts_ns):
    config = AudioConfig()
    return PCM16Frame(
        config, FrameStamp(sequence, pts_ns, config.duration_ns, 1),
        bytes(config.pcm_bytes),
    )


def video_frame(sequence, pts_ns):
    config = VideoConfig(width=16, height=16, fps_num=25, fps_den=1)
    stamp = FrameStamp(sequence, pts_ns, 40_000_000, 1)
    return RGB24Frame(config, stamp, bytes(config.rgb_bytes))


def test_audio_and_video_share_one_receiver_clock_timeline():
    sync = AVSyncScheduler(AVSyncConfig(startup_delay_ns=100))
    assert sync.push_audio(audio_frame(0, 0), 1_000)
    assert sync.push_video(video_frame(0, 0), 1_050)
    assert sync.poll(1_099).audio is None
    result = sync.poll(1_100)
    assert result.audio.stamp.pts_ns == 0
    assert result.video.stamp.pts_ns == 0
    assert result.audio_due_ns == result.video_due_ns == 1_100


def test_pts_offsets_apply_explicit_audio_video_alignment():
    sync = AVSyncScheduler(AVSyncConfig(
        startup_delay_ns=0, audio_offset_ns=20, video_offset_ns=0,
    ))
    sync.push_audio(audio_frame(0, 0), 100)
    sync.push_video(video_frame(0, 0), 100)
    result = sync.poll(100)
    assert result.video is not None
    assert result.audio is None
    result = sync.poll(120)
    assert result.audio is not None


def test_out_of_order_and_duplicate_pts_are_rejected_per_track():
    sync = AVSyncScheduler(AVSyncConfig(startup_delay_ns=0))
    assert sync.push_audio(audio_frame(0, 10), 10)
    assert not sync.push_audio(audio_frame(1, 10), 11)
    assert not sync.push_audio(audio_frame(2, 9), 12)
    assert sync.push_video(video_frame(0, 0), 12)
    snap = sync.snapshot()
    assert snap.late_audio == 2
    assert snap.accepted_video == 1


def test_bounded_queues_drop_oldest_when_capacity_is_reached():
    sync = AVSyncScheduler(AVSyncConfig(
        startup_delay_ns=1_000, audio_capacity=2, video_capacity=1,
    ))
    for seq in range(3):
        assert sync.push_audio(audio_frame(seq, seq * 20_000_000), 100 + seq)
        assert sync.push_video(video_frame(seq, seq * 40_000_000), 100 + seq)
    snap = sync.snapshot()
    assert snap.queued_audio == 2
    assert snap.queued_video == 1
    assert snap.overflow_audio == 1
    assert snap.overflow_video == 2


def test_expired_frames_are_discarded_without_playout():
    sync = AVSyncScheduler(AVSyncConfig(
        startup_delay_ns=0, max_frame_age_ns=10, max_lateness_ns=1_000,
    ))
    sync.push_audio(audio_frame(0, 0), 100)
    sync.push_video(video_frame(0, 0), 100)
    result = sync.poll(111)
    assert result.audio is None and result.video is None
    assert sync.snapshot().expired_audio == 1
    assert sync.snapshot().expired_video == 1


def test_late_backlog_does_not_burst_old_frames():
    sync = AVSyncScheduler(AVSyncConfig(
        startup_delay_ns=0, max_frame_age_ns=1_000_000_000,
        max_lateness_ns=10,
    ))
    for seq in range(3):
        sync.push_audio(audio_frame(seq, seq * 20_000_000), 100 + seq)
    result = sync.poll(100_000_000)
    assert result.audio is None
    assert sync.snapshot().late_audio == 3


def test_poll_returns_only_latest_due_frame_per_track():
    sync = AVSyncScheduler(AVSyncConfig(
        startup_delay_ns=0, max_frame_age_ns=1_000_000_000,
        max_lateness_ns=1_000_000_000,
    ))
    for seq in range(3):
        sync.push_audio(audio_frame(seq, seq * 20_000_000), 100 + seq)
    result = sync.poll(41_000_000)
    assert result.audio.stamp.sequence == 2
    assert result.dropped_audio == 2


def test_clock_must_be_monotonic_and_close_discards_queues():
    sync = AVSyncScheduler()
    sync.push_audio(audio_frame(0, 0), 100)
    with pytest.raises(ValueError, match="moved backwards"):
        sync.poll(99)
    sync.close()
    assert sync.snapshot().state == AVSyncState.CLOSED
    assert sync.snapshot().queued_audio == 0
