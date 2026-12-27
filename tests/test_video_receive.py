"""Phase 10.14 integrated video receive and scheduled playout tests."""
import unittest

from adaptive_sdr.mac.architecture import ServiceIndication
from adaptive_sdr.multimedia.architecture import (
    EncodedFrame, MediaCodec, MediaKind, MediaRoute, VideoConfig, RGB24Frame,
)
from adaptive_sdr.multimedia.video_playout import VideoPlayoutConfig
from adaptive_sdr.multimedia.video_recovery import RecoveryDisposition, RecoveryReason
from adaptive_sdr.multimedia.video_transport import VideoPacketizer, VideoPacketizerConfig
from adaptive_sdr.multimedia.video_receive import VideoReceivePipeline


SESSION = bytes.fromhex("00112233445566778899aabbccddeeff")
CFG = VideoConfig(32, 24, 15, 1, 200000)
START = bytes.fromhex("00000001")
SPS = START + bytes.fromhex("674211")
PPS = bytes.fromhex("00000168ce12")
IDR = START + bytes.fromhex("658812")
DELTA = START + bytes.fromhex("419a20")
KEY = SPS + PPS + IDR


class FakeDecoder:
    def __init__(self, config, options):
        self.config = config
        self.closed = False

    def decode(self, frame):
        if self.closed:
            raise RuntimeError("decoder is closed")
        pixels = bytes([frame.stamp.sequence % 256]) * self.config.rgb_bytes
        return (RGB24Frame(self.config, frame.stamp, pixels),)

    def close(self):
        self.closed = True


def encoded(sequence, keyframe=True):
    stamp = CFG.stamp(sequence, 1_000_000_000 + sequence * 10_000_000)
    return EncodedFrame(
        MediaKind.VIDEO, MediaCodec.H264, CFG, stamp,
        KEY if keyframe else DELTA, keyframe,
    )


class TestVideoReceivePipeline(unittest.TestCase):
    def make_pipeline(self, **kwargs):
        return VideoReceivePipeline(
            SESSION, CFG, decoder_factory=FakeDecoder, request_interval_ns=0,
            playout_config=VideoPlayoutConfig(target_delay_ns=100),
            **kwargs,
        )

    def indications(self, frame, now_ns=2_000_000_000):
        chunks = VideoPacketizer(
            SESSION, VideoPacketizerConfig(max_sdu_bytes=700)
        ).packetize(frame)
        return [ServiceIndication(MediaRoute.VIDEO.stream_id, chunk, now_ns)
                for chunk in chunks]

    def test_mac_indications_reassemble_decode_and_schedule_frame(self):
        pipeline = self.make_pipeline()
        frame = encoded(0)
        results = [pipeline.receive(item, 2_000_000_000) for item in self.indications(frame)]
        completed = results[-1]
        self.assertEqual(completed.reassembly.status, "completed")
        self.assertEqual(completed.recovery.disposition, RecoveryDisposition.RECOVERED)
        self.assertEqual(completed.queued_frames, 1)
        self.assertIsNone(pipeline.poll(2_000_000_099))
        output = pipeline.poll(2_000_000_100)
        self.assertIsNotNone(output)
        self.assertEqual(output.frame.stamp.sequence, 0)
        self.assertEqual(output.frame.rgb[0], 0)
        pipeline.close(2_000_000_101)

    def test_known_transport_loss_clears_old_playout_and_recovers_on_idr(self):
        pipeline = self.make_pipeline()
        first = pipeline.receive(self.indications(encoded(0))[0], 2_000_000_000)
        self.assertEqual(first.recovery.disposition, RecoveryDisposition.RECOVERED)
        request = pipeline.notify_loss(1, 1, 2_000_000_010)
        self.assertEqual(request.reason, RecoveryReason.PACKET_LOSS)
        self.assertIsNone(pipeline.poll(2_000_000_110))

        delta = pipeline.receive(
            self.indications(encoded(2, False), 2_000_000_120)[0], 2_000_000_120
        )
        self.assertEqual(delta.recovery.disposition, RecoveryDisposition.DROPPED)
        key = pipeline.receive(
            self.indications(encoded(3), 2_000_000_130)[0], 2_000_000_130
        )
        self.assertEqual(key.recovery.disposition, RecoveryDisposition.RECOVERED)
        self.assertEqual(key.queued_frames, 1)
        pipeline.close(2_000_000_131)

    def test_incomplete_frame_does_not_enter_decoder(self):
        pipeline = self.make_pipeline()
        frame = encoded(0)
        chunks = VideoPacketizer(
            SESSION, VideoPacketizerConfig(max_sdu_bytes=700)
        ).packetize(EncodedFrame(
            MediaKind.VIDEO, MediaCodec.H264, CFG, frame.stamp,
            b"x" * 5000, True,
        ))
        self.assertGreater(len(chunks), 1)
        result = pipeline.receive(
            ServiceIndication(MediaRoute.VIDEO.stream_id, chunks[0], 2_000_000_000),
            2_000_000_000,
        )
        self.assertEqual(result.reassembly.status, "accepted")
        self.assertIsNone(result.recovery)
        self.assertEqual(pipeline.snapshot(2_000_000_000).recovery.decoded_frames, 0)
        pipeline.close(2_000_000_001)

    def test_corrupt_access_unit_clears_queued_frames(self):
        pipeline = self.make_pipeline()
        first = pipeline.receive(
            self.indications(encoded(0))[0], 2_000_000_000
        )
        self.assertEqual(first.queued_frames, 1)

        corrupt_frame = EncodedFrame(
            MediaKind.VIDEO, MediaCodec.H264, CFG,
            CFG.stamp(1, 1_010_000_000), b"broken", False,
        )
        corrupt = pipeline.receive(
            self.indications(corrupt_frame, 2_000_000_010)[0],
            2_000_000_010,
        )
        self.assertEqual(corrupt.recovery.reason, RecoveryReason.CORRUPT_ACCESS_UNIT)
        self.assertEqual(pipeline.snapshot(2_000_000_010).playout.queued_frames, 0)
        self.assertIsNone(pipeline.poll(2_000_000_110))
        pipeline.close(2_000_000_111)

    def test_wrong_stream_is_not_decoded(self):
        pipeline = self.make_pipeline()
        result = pipeline.receive(ServiceIndication(1, b"not-video", 10), 10)
        self.assertEqual(result.reassembly.status, "wrong_stream")
        self.assertIsNone(result.recovery)
        pipeline.close(11)

    def test_startup_delta_returns_keyframe_request(self):
        pipeline = self.make_pipeline()
        result = pipeline.receive(
            self.indications(encoded(0, False))[0], 2_000_000_000
        )
        self.assertEqual(result.recovery.disposition, RecoveryDisposition.DROPPED)
        self.assertEqual(result.keyframe_request.reason, RecoveryReason.STARTUP)
        self.assertEqual(result.queued_frames, 0)
        pipeline.close(2_000_000_001)

    def test_close_is_idempotent_and_rejects_more_input(self):
        pipeline = self.make_pipeline()
        pipeline.close(10)
        pipeline.close(10)
        with self.assertRaises(RuntimeError):
            pipeline.receive(ServiceIndication(2, b"x", 11), 11)


if __name__ == "__main__":
    unittest.main()
