"""Phase 10.11 keyframe recovery, loss feedback and IDR response tests."""
import unittest

from adaptive_sdr.multimedia.architecture import (
    VideoConfig, RGB24Frame, EncodedFrame, MediaKind, MediaCodec,
)
from adaptive_sdr.multimedia.h264_codec import H264Error, H264Encoder, H264Options, _Packet
from adaptive_sdr.multimedia.video_recovery import (
    KeyframeRequest, KeyframeRequestResponder, RecoveryDisposition, RecoveryError,
    RecoveryReason, RecoveryState, VideoRecoveryReceiver,
)

CFG = VideoConfig(width=32, height=24, fps_num=15, bitrate_bps=200000)
START = bytes.fromhex("00000001")
SPS = START + bytes.fromhex("674211")
PPS = bytes.fromhex("00000168ce12")
IDR = START + bytes.fromhex("658812")
DELTA = START + bytes.fromhex("419a20")
KEY = SPS+PPS+IDR


def encoded(sequence, key=True, payload=None):
    stamp = CFG.stamp(sequence, 1000+sequence*100, pts_offset_ns=100)
    return EncodedFrame(MediaKind.VIDEO, MediaCodec.H264, CFG, stamp,
                        (KEY if key else DELTA) if payload is None else payload, key)


class FakeDecoder:
    def __init__(self, config, options):
        self.config = config
        self.closed = False
        self.fail = False
        self.calls = []
    def decode(self, frame):
        if self.closed:
            raise H264Error("decoder closed")
        self.calls.append(frame.stamp.sequence)
        if self.fail:
            raise H264Error("simulated decoder failure")
        return (RGB24Frame(self.config, frame.stamp, bytes([33])*self.config.rgb_bytes),)
    def close(self):
        self.closed = True


class FakeEncoder:
    def __init__(self):
        self.requests = 0
    def request_keyframe(self):
        self.requests += 1


class TestVideoRecovery(unittest.TestCase):
    def receiver(self, interval=500):
        made = []
        def factory(config, options):
            decoder = FakeDecoder(config, options)
            made.append(decoder)
            return decoder
        return VideoRecoveryReceiver(CFG, H264Options(), decoder_factory=factory,
                                     request_interval_ns=interval), made

    def test_startup_waits_for_idr_and_requests_once(self):
        rx, made = self.receiver()
        first = rx.decode(encoded(0, False), 0)
        self.assertEqual(first.disposition, RecoveryDisposition.DROPPED)
        self.assertEqual(first.request.reason, RecoveryReason.STARTUP)
        self.assertEqual(first.request.request_id, 1)
        self.assertEqual(rx.state, RecoveryState.WAITING_FOR_IDR)
        again = rx.decode(encoded(1, False), 100)
        self.assertIsNone(again.request)
        self.assertEqual(rx.snapshot().suppressed_requests, 1)
        recovered = rx.decode(encoded(2, True), 600)
        self.assertEqual(recovered.disposition, RecoveryDisposition.RECOVERED)
        self.assertEqual(recovered.frames[0].stamp.sequence, 2)
        self.assertEqual(rx.state, RecoveryState.DECODING)
        self.assertEqual(len(made), 1)

    def test_initial_idr_needs_no_request(self):
        rx, _ = self.receiver()
        result = rx.decode(encoded(4), 0)
        self.assertEqual(result.disposition, RecoveryDisposition.RECOVERED)
        self.assertIsNone(result.request)
        self.assertEqual(rx.snapshot().keyframe_requests, 0)

    def test_explicit_transport_loss_resets_decoder_until_next_idr(self):
        rx, made = self.receiver(interval=0)
        rx.decode(encoded(0), 0)
        request = rx.notify_loss(1, 2, 10)
        self.assertEqual(request.reason, RecoveryReason.PACKET_LOSS)
        self.assertEqual(request.last_good_sequence, 0)
        self.assertTrue(made[0].closed)
        skipped = rx.decode(encoded(3, False), 11)
        self.assertEqual(skipped.disposition, RecoveryDisposition.DROPPED)
        recovered = rx.decode(encoded(4), 12)
        self.assertEqual(recovered.disposition, RecoveryDisposition.RECOVERED)
        self.assertEqual(len(made), 2)
        self.assertEqual(rx.snapshot().lost_frames, 2)
        self.assertEqual(rx.snapshot().last_good_sequence, 4)

    def test_sequence_gap_alone_is_not_misclassified_as_transport_loss(self):
        rx, _ = self.receiver()
        self.assertEqual(rx.decode(encoded(0), 0).disposition, RecoveryDisposition.RECOVERED)
        result = rx.decode(encoded(7, False), 1)
        self.assertEqual(result.disposition, RecoveryDisposition.DECODED)
        self.assertEqual(rx.snapshot().loss_events, 0)
        self.assertEqual(rx.state, RecoveryState.DECODING)

    def test_corrupt_access_unit_enters_recovery(self):
        rx, made = self.receiver(interval=0)
        rx.decode(encoded(0), 0)
        corrupt = rx.decode(encoded(1, False, payload=b"broken"), 1)
        self.assertEqual(corrupt.reason, RecoveryReason.CORRUPT_ACCESS_UNIT)
        self.assertEqual(corrupt.request.reason, RecoveryReason.CORRUPT_ACCESS_UNIT)
        self.assertTrue(made[0].closed)
        self.assertEqual(rx.decode(encoded(2, False), 2).disposition, RecoveryDisposition.DROPPED)
        self.assertEqual(rx.decode(encoded(3), 3).disposition, RecoveryDisposition.RECOVERED)
        self.assertEqual(rx.snapshot().corrupt_access_units, 1)

    def test_outer_keyframe_flag_mismatch_is_corruption(self):
        rx, _ = self.receiver(interval=0)
        bad = encoded(0, False, payload=KEY)
        result = rx.decode(bad, 0)
        self.assertEqual(result.reason, RecoveryReason.CORRUPT_ACCESS_UNIT)
        self.assertEqual(result.request.reason, RecoveryReason.CORRUPT_ACCESS_UNIT)

    def test_decoder_failure_discards_reference_state_and_recovers(self):
        rx, made = self.receiver(interval=0)
        rx.decode(encoded(0), 0)
        made[0].fail = True
        result = rx.decode(encoded(1, False), 1)
        self.assertEqual(result.reason, RecoveryReason.DECODER_ERROR)
        self.assertEqual(result.request.reason, RecoveryReason.DECODER_ERROR)
        self.assertTrue(made[0].closed)
        self.assertEqual(rx.decode(encoded(2), 2).disposition, RecoveryDisposition.RECOVERED)
        self.assertEqual(len(made), 2)
        self.assertEqual(rx.snapshot().decoder_errors, 1)

    def test_duplicate_and_out_of_order_frames_are_dropped(self):
        rx, _ = self.receiver()
        rx.decode(encoded(2), 0)
        self.assertEqual(rx.decode(encoded(2), 1).disposition, RecoveryDisposition.DROPPED)
        self.assertEqual(rx.decode(encoded(1), 2).disposition, RecoveryDisposition.DROPPED)
        self.assertEqual(rx.snapshot().dropped_frames, 2)
        self.assertEqual(rx.state, RecoveryState.DECODING)

    def test_loss_range_marks_late_packets_stale(self):
        rx, _ = self.receiver(interval=0)
        rx.decode(encoded(0), 0)
        rx.notify_loss(1, 3, 10)
        late = rx.decode(encoded(2), 11)
        self.assertEqual(late.disposition, RecoveryDisposition.DROPPED)
        self.assertEqual(rx.decode(encoded(4), 12).disposition, RecoveryDisposition.RECOVERED)

    def test_request_throttle_and_manual_refresh(self):
        rx, _ = self.receiver(interval=100)
        one = rx.request_keyframe(0)
        self.assertEqual(one.reason, RecoveryReason.MANUAL)
        self.assertIsNone(rx.request_keyframe(99))
        two = rx.request_keyframe(100)
        self.assertEqual(two.request_id, one.request_id+1)
        self.assertEqual(rx.snapshot().suppressed_requests, 1)

    def test_keyframe_request_roundtrip(self):
        request = KeyframeRequest(3, 900, 7, 9, RecoveryReason.PACKET_LOSS)
        self.assertEqual(KeyframeRequest.from_dict(request.to_dict()), request)
        self.assertEqual(request.stream_id, 2)
        with self.assertRaises(ValueError):
            KeyframeRequest.from_dict({"request_id":3})

    def test_request_validation(self):
        for args in ((0,0,None,None,RecoveryReason.STARTUP),
                     (1,-1,None,None,RecoveryReason.STARTUP),
                     (1,0,-1,None,RecoveryReason.STARTUP),
                     (1,0,None,None,"startup")):
            with self.assertRaises(ValueError):
                KeyframeRequest(*args)

    def test_responder_deduplicates_and_forces_encoder(self):
        encoder = FakeEncoder()
        responder = KeyframeRequestResponder(encoder)
        request = KeyframeRequest(1, 0, None, 0, RecoveryReason.STARTUP)
        self.assertTrue(responder.handle(request))
        self.assertFalse(responder.handle(request))
        self.assertEqual(encoder.requests, 1)
        newer = KeyframeRequest(2, 1, 0, 1, RecoveryReason.PACKET_LOSS)
        self.assertTrue(responder.handle(newer))
        self.assertEqual(encoder.requests, 2)

    def test_responder_resets_for_new_session(self):
        encoder = FakeEncoder()
        responder = KeyframeRequestResponder(encoder)
        request = KeyframeRequest(1, 0, None, 0, RecoveryReason.STARTUP)
        self.assertTrue(responder.handle(request))
        responder.reset_session()
        self.assertTrue(responder.handle(request))
        self.assertEqual(encoder.requests, 2)

    def test_responder_rejects_bad_request(self):
        with self.assertRaises(ValueError):
            KeyframeRequestResponder(object())
        responder = KeyframeRequestResponder(FakeEncoder())
        with self.assertRaises(ValueError):
            responder.handle(object())

    def test_loss_and_receiver_lifecycle_validation(self):
        rx, _ = self.receiver()
        with self.assertRaises(ValueError):
            rx.notify_loss(3, 2, 0)
        with self.assertRaises(ValueError):
            rx.decode(encoded(0), -1)
        with self.assertRaises(ValueError):
            rx.decode(object(), 1)
        rx.close()
        rx.close()
        self.assertEqual(rx.state, RecoveryState.CLOSED)
        with self.assertRaises(RecoveryError):
            rx.decode(encoded(1), 2)
        with self.assertRaises(RecoveryError):
            rx.notify_loss(1, 1, 2)

    def test_recovery_time_cannot_move_backwards(self):
        rx, _ = self.receiver()
        rx.request_keyframe(10)
        with self.assertRaises(ValueError):
            rx.request_keyframe(9)

    def test_factory_failure_stays_waiting_and_retries(self):
        calls = [0]
        def factory(config, options):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("native decoder unavailable")
            return FakeDecoder(config, options)
        rx = VideoRecoveryReceiver(CFG, decoder_factory=factory, request_interval_ns=0)
        failed = rx.decode(encoded(0), 0)
        self.assertEqual(failed.reason, RecoveryReason.DECODER_ERROR)
        recovered = rx.decode(encoded(1), 1)
        self.assertEqual(recovered.disposition, RecoveryDisposition.RECOVERED)
        self.assertEqual(calls[0], 2)

    def test_decoder_close_failure_does_not_prevent_recovery(self):
        rx, made = self.receiver(interval=0)
        rx.decode(encoded(0), 0)
        def fail_close():
            raise RuntimeError("close failure")
        made[0].close = fail_close
        rx.notify_loss(1, 1, 1)
        result = rx.decode(encoded(2), 2)
        self.assertEqual(result.disposition, RecoveryDisposition.RECOVERED)
        self.assertIn("cleanup", rx.snapshot().last_error)

    def test_zero_interval_allows_immediate_repeat_requests(self):
        rx, _ = self.receiver(interval=0)
        one = rx.request_keyframe(0)
        two = rx.request_keyframe(0)
        self.assertEqual(two.request_id, one.request_id+1)

    def test_midstream_idr_refresh_is_decoded_without_reset(self):
        rx, made = self.receiver()
        rx.decode(encoded(0), 0)
        result = rx.decode(encoded(1), 1)
        self.assertEqual(result.disposition, RecoveryDisposition.DECODED)
        self.assertEqual(len(made), 1)
        self.assertEqual(rx.snapshot().keyframes_received, 2)


if __name__ == "__main__":
    unittest.main()
