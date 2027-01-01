from dataclasses import replace

from adaptive_sdr.multimedia.architecture import RGB24Frame, VideoConfig
from adaptive_sdr.multimedia.video_playout import (
    VideoFrameScheduler,
    VideoPlayoutConfig,
    VideoPlayoutStatus,
)


BASE = 1_000_000_000


def frame(sequence, pts_ns):
    config = VideoConfig(16, 16, 30, 1, 10_000)
    stamp = replace(config.stamp(sequence, pts_ns), pts_ns=pts_ns)
    return RGB24Frame(config, stamp, bytes(config.rgb_bytes))


def test_ordered_queue_cache_is_reused_until_queue_mutates():
    scheduler = VideoFrameScheduler(VideoPlayoutConfig(target_delay_ns=0))
    scheduler.push(frame(2, 20), BASE)
    scheduler.push(frame(0, 0), BASE + 1)
    first = scheduler._ordered()
    assert [item.frame.stamp.sequence for item in first] == [0, 2]
    assert scheduler._ordered() is first
    scheduler.snapshot(BASE + 1)
    assert scheduler._ordered() is first

    scheduler.push(frame(1, 10), BASE + 2)
    second = scheduler._ordered()
    assert second is not first
    assert [item.frame.stamp.sequence for item in second] == [0, 1, 2]


def test_poll_scans_due_prefix_and_preserves_future_frames():
    scheduler = VideoFrameScheduler(VideoPlayoutConfig(
        target_delay_ns=0,
        max_lateness_ns=1_000_000_000,
    ))
    scheduler.push(frame(0, 0), BASE)
    scheduler.push(frame(1, 10), BASE)
    scheduler.push(frame(2, 20), BASE)

    result = scheduler.poll(BASE + 10)
    assert result.status is VideoPlayoutStatus.ACCEPTED
    assert result.frame.stamp.sequence == 1
    assert result.dropped_before_frame == 1
    snapshot = scheduler.snapshot(BASE + 10)
    assert snapshot.queued_frames == 1
    assert snapshot.catchup_drops == 1
    assert scheduler._ordered()[0].frame.stamp.sequence == 2


def test_expiration_invalidates_cached_order_and_releases_frames():
    scheduler = VideoFrameScheduler(VideoPlayoutConfig(
        target_delay_ns=1_000,
        max_frame_age_ns=5,
    ))
    scheduler.push(frame(0, 0), BASE)
    cached = scheduler._ordered()
    snapshot = scheduler.snapshot(BASE + 6)
    assert snapshot.queued_frames == 0
    assert snapshot.expired_frames == 1
    refreshed = scheduler._ordered()
    assert refreshed == ()
    assert refreshed is not cached
