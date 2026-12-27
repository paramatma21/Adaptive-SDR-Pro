"""Phase 10.15 video playback worker and display handoff tests."""
import threading
import time
import unittest

from adaptive_sdr.mac.architecture import ServiceIndication
from adaptive_sdr.multimedia.architecture import (
    EncodedFrame, MediaCodec, MediaKind, MediaRoute, VideoConfig, RGB24Frame,
)
from adaptive_sdr.multimedia.video_playout import VideoPlayoutConfig
from adaptive_sdr.multimedia.video_receive import VideoReceivePipeline
from adaptive_sdr.multimedia.video_transport import VideoPacketizer, VideoPacketizerConfig
from adaptive_sdr.multimedia.video_playback import (
    LatestFrameVideoSink, VideoPlaybackError, VideoPlaybackState,
    VideoPlaybackWorker,
)


SESSION = bytes.fromhex("102132435465768798a9bacbdcedfe0f")
CFG = VideoConfig(32, 24, 15, 1, 200000)
START = bytes.fromhex("00000001")
KEY = START + bytes.fromhex("674211") + bytes.fromhex("00000168ce12") + START + bytes.fromhex("658812")


class Clock:
    def __init__(self, value=2_000_000_000):
        self.value = value
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            return self.value

    def set(self, value):
        with self.lock:
            self.value = value


class FakeDecoder:
    def __init__(self, config, options):
        self.config = config
        self.closed = False

    def decode(self, frame):
        if self.closed:
            raise RuntimeError("decoder closed")
        rgb = bytes([frame.stamp.sequence + 10]) * self.config.rgb_bytes
        return (RGB24Frame(self.config, frame.stamp, rgb),)

    def close(self):
        self.closed = True


def make_frame(sequence):
    stamp = CFG.stamp(sequence, 2_000_000_000 + sequence * 66_666_667)
    return EncodedFrame(MediaKind.VIDEO, MediaCodec.H264, CFG, stamp, KEY, True)


def make_worker(clock=None, sink=None):
    clock = Clock() if clock is None else clock
    pipeline = VideoReceivePipeline(
        SESSION, CFG, decoder_factory=FakeDecoder, request_interval_ns=0,
        playout_config=VideoPlayoutConfig(target_delay_ns=0),
    )
    sink = LatestFrameVideoSink() if sink is None else sink
    worker = VideoPlaybackWorker(pipeline, sink, poll_interval_ns=1_000_000, clock=clock)
    return clock, pipeline, sink, worker


def indication(frame, now_ns):
    packetizer = VideoPacketizer(SESSION, VideoPacketizerConfig(max_sdu_bytes=700))
    chunks = packetizer.packetize(frame)
    return [ServiceIndication(MediaRoute.VIDEO.stream_id, chunk, now_ns) for chunk in chunks]


class TestVideoPlaybackWorker(unittest.TestCase):
    def test_manual_worker_delivers_due_frame_to_latest_sink(self):
        clock, pipeline, sink, worker = make_worker()
        worker.start(background=False)
        for item in indication(make_frame(0), clock()):
            result = worker.receive(item)
        self.assertEqual(result.recovery.disposition.value, "recovered")
        worker.service()
        displayed = sink.read()
        self.assertIsInstance(displayed, RGB24Frame)
        self.assertEqual(displayed.stamp.sequence, 0)
        self.assertEqual(displayed.rgb[0], 10)
        self.assertEqual(worker.snapshot().delivered_frames, 1)
        worker.close()

    def test_deferred_video_rejects_background_polling(self):
        clock = Clock()
        pipeline = VideoReceivePipeline(
            SESSION, CFG, decoder_factory=FakeDecoder, request_interval_ns=0,
        )
        worker = VideoPlaybackWorker(
            pipeline, LatestFrameVideoSink(), clock=clock, defer_sink=True,
        )
        with self.assertRaisesRegex(VideoPlaybackError, "manual mode"):
            worker.start()
        self.assertEqual(worker.snapshot().state, VideoPlaybackState.NEW)
        worker.start(background=False)
        worker.close()

    def test_deferred_video_waits_for_shared_timeline_before_sink_write(self):
        clock = Clock()
        pipeline = VideoReceivePipeline(
            SESSION, CFG, decoder_factory=FakeDecoder, request_interval_ns=0,
            playout_config=VideoPlayoutConfig(target_delay_ns=0),
        )
        sink = LatestFrameVideoSink()
        worker = VideoPlaybackWorker(
            pipeline, sink, poll_interval_ns=1_000_000,
            clock=clock, defer_sink=True,
        )
        worker.start(background=False)
        for item in indication(make_frame(0), clock()):
            worker.receive(item)
        frame = worker.service()
        self.assertIsInstance(frame, RGB24Frame)
        self.assertIsNone(sink.read())
        self.assertTrue(worker.present(frame))
        self.assertEqual(sink.read(), frame)
        self.assertEqual(worker.snapshot().delivered_frames, 1)
        worker.close()

    def test_sink_keeps_only_newest_frame_and_counts_overwrite(self):
        sink = LatestFrameVideoSink()
        first = RGB24Frame(CFG, CFG.stamp(0, 1), bytes([1]) * CFG.rgb_bytes)
        second = RGB24Frame(CFG, CFG.stamp(1, 2), bytes([2]) * CFG.rgb_bytes)
        sink.write(first)
        sink.write(second)
        self.assertEqual(sink.read(), second)
        snapshot = sink.snapshot()
        self.assertEqual(snapshot.written_frames, 2)
        self.assertEqual(snapshot.overwritten_frames, 1)
        self.assertEqual(snapshot.read_frames, 1)
        sink.close()
        with self.assertRaises(VideoPlaybackError):
            sink.write(first)

    def test_background_worker_polls_and_joins_cleanly(self):
        clock, pipeline, sink, worker = make_worker()
        worker.start()
        for item in indication(make_frame(0), clock()):
            worker.receive(item)
        end = time.monotonic() + 2
        displayed = None
        while time.monotonic() < end and displayed is None:
            displayed = sink.read()
            time.sleep(0.002)
        self.assertIsNotNone(displayed)
        self.assertEqual(displayed.stamp.sequence, 0)
        worker.close()
        snapshot = worker.snapshot()
        self.assertEqual(snapshot.state, VideoPlaybackState.STOPPED)
        self.assertFalse(snapshot.worker_alive)
        self.assertTrue(sink.snapshot().closed)

    def test_manual_service_rejects_background_mode(self):
        clock, pipeline, sink, worker = make_worker()
        worker.start()
        with self.assertRaises(VideoPlaybackError):
            worker.service()
        worker.close()

    def test_worker_is_single_use(self):
        clock, pipeline, sink, worker = make_worker()
        worker.start(background=False)
        worker.close()
        with self.assertRaises(VideoPlaybackError):
            worker.start(background=False)

    def test_sink_failure_moves_worker_to_failed_state(self):
        class BrokenSink:
            def write(self, frame):
                raise OSError("display handoff failed")
            def close(self):
                pass

        clock, pipeline, sink, worker = make_worker(sink=BrokenSink())
        worker.start(background=False)
        for item in indication(make_frame(0), clock()):
            worker.receive(item)
        with self.assertRaisesRegex(VideoPlaybackError, "display handoff failed"):
            worker.service()
        self.assertEqual(worker.snapshot().state, VideoPlaybackState.FAILED)
        worker.close()


if __name__ == "__main__":
    unittest.main()
