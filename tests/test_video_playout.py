import unittest

from adaptive_sdr.multimedia.architecture import RGB24Frame, VideoConfig
from adaptive_sdr.multimedia.video_playout import (
    VideoFrameScheduler, VideoPlayoutConfig, VideoPlayoutStatus as Status,
    VideoPlayoutState as State,
)

BASE = 1_000_000_000


def make_frame(sequence, *, config=None, pts=None):
    config = config or VideoConfig(16, 16, 15, 1, 10000)
    stamp = config.stamp(sequence, sequence * 10_000_000)
    if pts is not None:
        from dataclasses import replace
        stamp = replace(stamp, pts_ns=pts)
    return RGB24Frame(config, stamp, bytes(config.rgb_bytes))


class TestVideoFrameScheduler(unittest.TestCase):
    def test_target_delay_and_pts_spacing(self):
        scheduler = VideoFrameScheduler(VideoPlayoutConfig(target_delay_ns=50))
        first = make_frame(0)
        second = make_frame(1)
        self.assertEqual(scheduler.push(first, BASE).status, Status.ACCEPTED)
        self.assertEqual(scheduler.push(second, BASE + 1).status, Status.ACCEPTED)
        self.assertIsNone(scheduler.poll(BASE + 49))
        self.assertEqual(scheduler.poll(BASE + 50).frame, first)
        due_second = BASE + 50 + second.stamp.pts_ns - first.stamp.pts_ns
        self.assertIsNone(scheduler.poll(due_second - 1))
        self.assertEqual(scheduler.poll(due_second).frame, second)

    def test_startup_out_of_order_pts_reanchors_buffer(self):
        scheduler = VideoFrameScheduler(VideoPlayoutConfig(target_delay_ns=100))
        later = make_frame(1)
        earlier = make_frame(0)
        scheduler.push(later, BASE)
        scheduler.push(earlier, BASE + 10)
        self.assertEqual(scheduler.snapshot(BASE + 10).next_due_ns, BASE + 110)
        self.assertEqual(scheduler.poll(BASE + 110).frame, earlier)
        later_due = BASE + 110 + later.stamp.pts_ns - earlier.stamp.pts_ns
        self.assertEqual(scheduler.poll(later_due).frame, later)

    def test_duplicate_sequence_or_pts_is_rejected(self):
        scheduler = VideoFrameScheduler()
        first = make_frame(0)
        self.assertEqual(scheduler.push(first, BASE).status, Status.ACCEPTED)
        self.assertEqual(scheduler.push(first, BASE + 1).status, Status.DUPLICATE)
        same_pts = make_frame(1, pts=first.stamp.pts_ns)
        self.assertEqual(scheduler.push(same_pts, BASE + 2).status, Status.DUPLICATE)
        self.assertEqual(scheduler.snapshot(BASE + 2).duplicate_frames, 2)

    def test_capacity_drops_oldest_to_keep_newest_video(self):
        scheduler = VideoFrameScheduler(VideoPlayoutConfig(capacity_frames=2))
        for seq in range(3):
            result = scheduler.push(make_frame(seq), BASE + seq)
        self.assertEqual(result.status, Status.ACCEPTED)
        snap = scheduler.snapshot(BASE + 2)
        self.assertEqual(snap.queued_frames, 2)
        self.assertEqual(snap.overflow_frames, 1)
        due_last = BASE + 100_000_000 + make_frame(2).stamp.pts_ns
        self.assertEqual(scheduler.poll(due_last).frame.stamp.sequence, 2)

    def test_slow_poll_drops_old_due_frames_without_burst(self):
        scheduler = VideoFrameScheduler(VideoPlayoutConfig(
            target_delay_ns=0, max_lateness_ns=1_000_000_000))
        frames = [make_frame(i) for i in range(4)]
        for item in frames:
            scheduler.push(item, BASE)
        result = scheduler.poll(BASE + 200_000_000)
        self.assertEqual(result.frame, frames[-1])
        self.assertEqual(result.dropped_before_frame, 3)
        self.assertEqual(scheduler.snapshot(BASE + 200_000_000).catchup_drops, 3)
        self.assertIsNone(scheduler.poll(BASE + 200_000_000))

    def test_late_frames_are_dropped(self):
        scheduler = VideoFrameScheduler(VideoPlayoutConfig(
            target_delay_ns=0, max_lateness_ns=10))
        scheduler.push(make_frame(0), BASE)
        self.assertIsNone(scheduler.poll(BASE + 11))
        self.assertEqual(scheduler.snapshot(BASE + 11).late_frames, 1)
        self.assertEqual(scheduler.push(make_frame(1), BASE + 12).status, Status.ACCEPTED)

    def test_expired_queued_frames_are_released(self):
        scheduler = VideoFrameScheduler(VideoPlayoutConfig(
            target_delay_ns=1000, max_frame_age_ns=10))
        scheduler.push(make_frame(0), BASE)
        self.assertEqual(scheduler.poll(BASE + 11), None)
        snap = scheduler.snapshot(BASE + 11)
        self.assertEqual((snap.queued_frames, snap.expired_frames), (0, 1))

    def test_format_change_rejected(self):
        scheduler = VideoFrameScheduler()
        scheduler.push(make_frame(0), BASE)
        other = make_frame(1, config=VideoConfig(32, 16, 15, 1, 10000))
        with self.assertRaises(ValueError):
            scheduler.push(other, BASE + 1)

    def test_monotonic_clock_and_close(self):
        scheduler = VideoFrameScheduler()
        scheduler.push(make_frame(0), BASE)
        with self.assertRaises(ValueError):
            scheduler.snapshot(BASE - 1)
        scheduler.close(BASE + 1)
        self.assertEqual(scheduler.snapshot(BASE + 1).state, State.CLOSED)
        self.assertEqual(scheduler.snapshot(BASE + 1).queued_frames, 0)
        self.assertEqual(scheduler.push(make_frame(1), BASE + 1).status, Status.CLOSED)
        self.assertIsNone(scheduler.poll(BASE + 1))

    def test_configuration_validation(self):
        for kwargs in (
            {"capacity_frames": 0}, {"capacity_frames": True},
            {"capacity_frames": 241}, {"target_delay_ns": -1},
            {"max_frame_age_ns": 0}, {"max_lateness_ns": -1},
        ):
            with self.assertRaises(ValueError):
                VideoPlayoutConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
