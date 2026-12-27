import unittest
from contextlib import contextmanager

from adaptive_sdr.mac.architecture import ServiceIndication
from adaptive_sdr.multimedia.architecture import MediaRoute
from adaptive_sdr.multimedia.media_receive import (
    MediaMacReceiveCoordinator,
    MediaMacReceiveDisposition as D,
)
from test_voice_transport import setup, unit, indication


class FakeAudioPlayout:
    def __init__(self, controller, receiver):
        self.controller = controller
        self.receiver = receiver
        self.items = []
        self.clock = controller._now

    @contextmanager
    def serialized(self):
        yield self.clock

    def receive(self, indication):
        self.items.append(indication)
        self.clock = max(self.clock, indication.received_ns)
        return self.receiver.receive(indication, indication.received_ns), None


class FakeVideoReceiver:
    def __init__(self, session_id):
        self.session_id = session_id
        self.items = []
        self.losses = []
        self.polls = []
        self.closed = False

    def receive(self, indication, now_ns):
        self.items.append((indication, now_ns))
        return ("video", len(self.items))

    def notify_loss(self, first, last, now_ns):
        self.losses.append((first, last, now_ns))
        return ("keyframe-request", first, last)

    def poll(self, now_ns):
        self.polls.append(now_ns)
        return ("frame", now_ns)

    def close(self, now_ns):
        self.closed = True


class TestMediaMacReceiveCoordinator(unittest.TestCase):
    def make_coordinator(self):
        tx, rx, endpoints, flows, arqs, ports, now = setup(sender=22)
        audio = FakeAudioPlayout(endpoints[11], rx)
        video = FakeVideoReceiver(endpoints[11].session_id)
        return MediaMacReceiveCoordinator(audio, video, endpoints[11]), tx, rx, audio, video, endpoints, now

    def test_audio_video_and_control_streams_are_demultiplexed(self):
        owner, tx, rx, audio, video, endpoints, now = self.make_coordinator()

        voice = unit(tx.controller, 0, now, now)
        audio_indication = indication(tx, voice, now)
        audio_result = owner.receive(audio_indication, now)
        self.assertEqual(audio_result.disposition, D.AUDIO)
        self.assertTrue(audio_result.routed)
        self.assertEqual(audio_result.output[0].unit.frame, voice.frame)
        self.assertEqual(audio.items, [audio_indication])

        video_indication = ServiceIndication(MediaRoute.VIDEO.stream_id, b"video-sdu", now)
        video_result = owner.receive(video_indication, now)
        self.assertEqual(video_result.disposition, D.VIDEO)
        self.assertEqual(video_result.output, ("video", 1))
        self.assertEqual(video.items, [(video_indication, now)])

        controls = tx.controller.release(now + 1)
        self.assertTrue(controls)
        control = controls[0]
        audio.clock = now + 1
        control_indication = ServiceIndication(
            MediaRoute.CONTROL.stream_id, control.encode(), now + 1,
        )
        control_result = owner.receive(control_indication, now + 1)
        self.assertEqual(control_result.disposition, D.CONTROL)
        self.assertIsInstance(control_result.output, tuple)

        snapshot = owner.snapshot()
        self.assertEqual((snapshot.received, snapshot.audio, snapshot.video, snapshot.control), (3, 1, 1, 1))

    def test_unknown_stream_and_invalid_indication_are_counted(self):
        owner, tx, rx, audio, video, endpoints, now = self.make_coordinator()
        unknown = owner.receive(ServiceIndication(99, b"opaque", now), now)
        self.assertEqual(unknown.disposition, D.UNKNOWN_STREAM)
        self.assertFalse(unknown.routed)

        invalid = owner.receive(ServiceIndication(99, b"future", now + 1), now)
        self.assertEqual(invalid.disposition, D.INVALID)
        self.assertIsNone(invalid.indication)

        snapshot = owner.snapshot()
        self.assertEqual(snapshot.unknown_stream, 1)
        self.assertEqual(snapshot.invalid, 1)
        self.assertEqual(snapshot.received, 1)

    def test_video_loss_and_playout_poll_are_forwarded(self):
        owner, tx, rx, audio, video, endpoints, now = self.make_coordinator()
        self.assertEqual(owner.notify_video_loss(5, 7, now), ("keyframe-request", 5, 7))
        self.assertEqual(owner.poll_video(now), ("frame", now))
        self.assertEqual(video.losses, [(5, 7, now)])
        self.assertEqual(video.polls, [now])

    def test_session_and_controller_ownership_are_validated(self):
        owner, tx, rx, audio, video, endpoints, now = self.make_coordinator()
        class OtherController:
            session_id = b"x" * 16
            def on_indication(self, indication, now_ns):
                return ()
        with self.assertRaisesRegex(ValueError, "same PTT controller"):
            MediaMacReceiveCoordinator(audio, video, OtherController())

        video.session_id = b"y" * 16
        with self.assertRaisesRegex(ValueError, "same MAC session"):
            MediaMacReceiveCoordinator(audio, video, endpoints[11])

    def test_clock_is_monotonic_and_close_is_idempotent(self):
        owner, tx, rx, audio, video, endpoints, now = self.make_coordinator()
        owner.receive(ServiceIndication(99, b"opaque", now + 1), now + 1)
        with self.assertRaisesRegex(ValueError, "moved backwards"):
            owner.poll_video(now)
        owner.close(now + 2)
        owner.close(now + 2)
        self.assertTrue(video.closed)
        self.assertTrue(owner.snapshot().closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            owner.receive(ServiceIndication(99, b"opaque", now + 3), now + 3)


if __name__ == "__main__":
    unittest.main()
