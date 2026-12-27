"""Audio adapter tests with injected PortAudio-style streams. No real I/O."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adaptive_sdr.multimedia.architecture import AudioConfig, PCM16Frame
from adaptive_sdr.multimedia.audio_io import (
    AudioCapture, AudioPlayback, AudioIOState as S, AudioDeviceError,
)


class Clock:
    def __init__(self, ns=1_000_000_000):
        self.ns = ns

    def __call__(self):
        return self.ns

    def step(self, ns):
        self.ns += ns


class FakeStream:
    def __init__(self, **kwargs):
        self.kw = kwargs
        self.events = []
        self.start_error = None
        self.abort_error = None
        self.close_error = None

    def start(self):
        self.events.append("start")
        if self.start_error:
            raise self.start_error

    def abort(self):
        self.events.append("abort")
        if self.abort_error:
            raise self.abort_error
        self.kw["finished_callback"]()

    def close(self):
        self.events.append("close")
        if self.close_error:
            raise self.close_error

    def input(self, data, frames=None, timing=None, status=False):
        self.kw["callback"](data, self.kw["blocksize"] if frames is None else frames,
                            timing, status)

    def output(self, length, frames=None, status=False):
        data = bytearray([0xCD]) * length
        self.kw["callback"](data, self.kw["blocksize"] if frames is None else frames,
                            None, status)
        return bytes(data)


class Factory:
    def __init__(self):
        self.streams = []
        self.constructor_error = None
        self.start_error = None

    def __call__(self, **kwargs):
        if self.constructor_error:
            raise self.constructor_error
        stream = FakeStream(**kwargs)
        stream.start_error = self.start_error
        self.streams.append(stream)
        return stream

    @property
    def stream(self):
        return self.streams[-1]


class TestAudioIO(unittest.TestCase):
    def setUp(self):
        self.config = AudioConfig()
        self.clock = Clock()
        self.factory = Factory()

    def capture(self, **kwargs):
        return AudioCapture(self.config, clock=self.clock, stream_factory=self.factory, **kwargs)

    def playback(self, **kwargs):
        return AudioPlayback(self.config, clock=self.clock, stream_factory=self.factory, **kwargs)

    def frame(self, sequence, value=0x31):
        # Deliberately arbitrary peer/local capture epoch; playback uses
        # enqueue time, not the remote capture clock, for its age limit.
        return PCM16Frame(self.config, self.config.stamp(sequence, 1),
                          bytes([value]) * self.config.pcm_bytes)

    def test_explicit_lazy_start_and_close(self):
        with patch("adaptive_sdr.multimedia.audio_io._stream_factory", side_effect=AssertionError("must be lazy")):
            capture = AudioCapture()
            self.assertIsNone(capture.read())
            self.assertEqual(capture.snapshot().state, S.NEW)
            capture.close()
        self.assertEqual(capture.snapshot().state, S.CLOSED)
        c = self.capture(device=3)
        self.assertEqual(self.factory.streams, [])
        c.start()
        stream = self.factory.stream
        self.assertEqual(stream.kw["device"], 3)
        self.assertEqual((stream.kw["samplerate"], stream.kw["channels"], stream.kw["blocksize"],
                          stream.kw["dtype"], stream.kw["latency"]), (48000, 1, 960, "int16", "low"))
        c.close()
        c.close()
        self.assertEqual(stream.events, ["start", "abort", "close"])
        self.assertEqual(c.snapshot().state, S.CLOSED)
        with self.assertRaises(AudioDeviceError):
            c.start()

    def test_capture_exact_copy_pts_and_estimate(self):
        c = self.capture(pts_offset_ns=50_000_000)
        c.start()
        sample = bytearray([7])*self.config.pcm_bytes
        timing = SimpleNamespace(currentTime=10.05, inputBufferAdcTime=10.02)
        self.factory.stream.input(sample, timing=timing, status=True)
        sample[0] = 9
        first = c.read()
        self.assertEqual(first.pcm[0], 7)
        self.assertEqual(first.stamp.sequence, 0)
        self.assertEqual(first.stamp.pts_ns, 50_000_000)
        self.assertAlmostEqual(first.stamp.captured_ns, self.clock.ns-30_000_000, delta=2)
        self.clock.step(20_000_000)
        self.factory.stream.input(bytes(self.config.pcm_bytes))
        self.assertEqual(c.read().stamp.pts_ns, 70_000_000)
        snapshot = c.snapshot()
        self.assertEqual((snapshot.callbacks, snapshot.accepted_frames, snapshot.delivered_frames,
                          snapshot.device_status_events), (2, 2, 2, 1))
        self.assertIsNone(c.read())
        c.close()

    def test_capture_uses_shared_media_session_timeline(self):
        from adaptive_sdr.multimedia.media_timeline import MediaSessionTimeline

        timeline = MediaSessionTimeline()
        timeline.start(self.clock.ns - self.config.duration_ns)
        capture = self.capture(timeline=timeline)
        capture.start()
        self.factory.stream.input(bytes(self.config.pcm_bytes))
        frame = capture.read()
        self.assertEqual(frame.stamp.pts_ns, 0)
        self.assertEqual(frame.stamp.captured_ns, self.clock.ns - self.config.duration_ns)
        self.assertEqual(timeline.snapshot().audio_frames, 1)
        capture.close()
        timeline.close()

    def test_capture_bounds_and_drop_oldest(self):
        c = self.capture(capacity_frames=2, max_age_ns=300_000_000)
        c.start()
        for i in range(5):
            self.factory.stream.input(bytes([i])*self.config.pcm_bytes)
            self.clock.step(20_000_000)
        s = c.snapshot()
        self.assertEqual((s.queued_frames, s.dropped_full), (2, 3))
        self.assertEqual([c.read().stamp.sequence, c.read().stamp.sequence], [3, 4])
        c.close()

    def test_capture_pcm_expiry_and_wrong_block(self):
        c = self.capture(capacity_frames=3, max_age_ns=60_000_000)
        c.start()
        stream = self.factory.stream
        stream.input(b"bad", frames=5)
        self.clock.step(20_000_000)
        stream.input(bytes(self.config.pcm_bytes))
        self.clock.step(61_000_000)
        self.assertIsNone(c.read())
        stream.input(bytes(self.config.pcm_bytes))
        frame = c.read()
        self.assertEqual(frame.stamp.sequence, 2)  # sequence gaps are not hidden
        self.assertEqual((c.snapshot().invalid_callbacks, c.snapshot().dropped_expired), (1, 1))
        c.close()

    def test_capture_rejects_old_adc_and_clock_regression(self):
        c = self.capture(max_age_ns=100_000_000)
        c.start()
        stream = self.factory.stream
        data = bytes(self.config.pcm_bytes)
        stream.input(data, timing=SimpleNamespace(currentTime=10.5, inputBufferAdcTime=10.0))
        self.assertIsNone(c.read())
        self.assertEqual(c.snapshot().dropped_expired, 1)
        stream.input(data)
        self.assertIsNotNone(c.read())
        stream.input(data, timing=SimpleNamespace(currentTime=5.1, inputBufferAdcTime=5.05))
        self.assertEqual(c.snapshot().invalid_callbacks, 1)
        c.close()

    def test_capture_contended_callback_does_not_wait(self):
        c = self.capture()
        c.start()
        data = bytes(self.config.pcm_bytes)
        # Same-thread callback while lock is held would deadlock if callback
        # attempted a blocking acquire.
        with c._lock:
            self.factory.stream.input(data)
        self.clock.step(20_000_000)
        self.factory.stream.input(data)
        self.assertEqual(c.read().stamp.sequence, 1)
        self.assertEqual(c.snapshot().dropped_contention, 1)
        c.close()

    def test_playback_fifo_and_starvation_silence(self):
        p = self.playback()
        p.start()
        stream = self.factory.stream
        size = self.config.pcm_bytes
        self.assertEqual(stream.output(size), bytes(size))
        a, b = self.frame(0, 88), self.frame(1, 89)
        p.write(a); p.write(b)
        self.assertEqual(stream.output(size), a.pcm)
        self.assertEqual(stream.output(size, status=True), b.pcm)
        self.assertEqual(stream.output(size), bytes(size))
        s = p.snapshot()
        self.assertEqual((s.accepted_frames, s.delivered_frames, s.silence_callbacks,
                          s.device_status_events), (2, 2, 2, 1))
        p.close()

    def test_playback_bounds_remote_clock_and_local_age(self):
        p = self.playback(capacity_frames=2, max_age_ns=100_000_000)
        p.start()
        stream = self.factory.stream
        size = self.config.pcm_bytes
        for i in range(4):
            p.write(self.frame(i, i+1))
        self.assertEqual(p.snapshot().dropped_full, 2)
        self.assertEqual(stream.output(size), self.frame(2, 3).pcm)
        self.clock.step(100_000_001)
        self.assertEqual(stream.output(size), bytes(size))
        self.assertEqual(p.snapshot().dropped_expired, 1)
        p.close()

    def test_playback_rejects_invalid_sequence_and_format(self):
        p = self.playback()
        p.start()
        p.write(self.frame(3))
        for invalid in (self.frame(3), self.frame(2),
                        replace(self.frame(4), stamp=replace(self.frame(4).stamp, pts_ns=0))):
            with self.assertRaises(ValueError):
                p.write(invalid)
        cfg = AudioConfig(sample_rate_hz=16000)
        with self.assertRaises(ValueError):
            p.write(PCM16Frame(cfg, cfg.stamp(0, 0), bytes(cfg.pcm_bytes)))
        self.assertEqual(p.snapshot().rejected_order, 3)
        p.close()
        with self.assertRaises(AudioDeviceError):
            p.write(self.frame(5))

    def test_playback_invalid_block_and_contention_silenced(self):
        p = self.playback()
        p.start()
        stream = self.factory.stream
        size = self.config.pcm_bytes
        frame = self.frame(0)
        p.write(frame)
        self.assertEqual(stream.output(size+8, frames=964), bytes(size+8))
        with p._lock:
            self.assertEqual(stream.output(size), bytes(size))
        self.assertEqual(stream.output(size), frame.pcm)
        s = p.snapshot()
        self.assertEqual((s.invalid_callbacks, s.dropped_contention, s.silence_callbacks), (1, 1, 2))
        p.close()
        self.assertEqual(stream.output(size), bytes(size))

    def test_start_failure_disposes_and_disallows_transfer(self):
        self.factory.start_error = OSError("device busy")
        p = self.playback()
        with self.assertRaisesRegex(AudioDeviceError, "device busy"):
            p.start()
        self.assertEqual(self.factory.stream.events, ["start", "abort", "close"])
        self.assertEqual(p.snapshot().state, S.FAILED)
        with self.assertRaises(AudioDeviceError):
            p.write(self.frame(0))
        p.close()
        self.assertEqual(p.snapshot().state, S.CLOSED)
        self.factory.constructor_error = OSError("no device")
        c = self.capture()
        with self.assertRaisesRegex(AudioDeviceError, "no device"):
            c.start()
        self.assertIsNone(c.read())
        c.close()

    def test_unexpected_device_finish_and_discard(self):
        p = self.playback()
        p.start()
        p.write(self.frame(0))
        self.factory.stream.kw["finished_callback"]()
        self.assertEqual(p.snapshot().state, S.FAILED)
        self.assertEqual(p.snapshot().queued_frames, 0)
        self.assertEqual(self.factory.stream.output(self.config.pcm_bytes),
                         bytes(self.config.pcm_bytes))
        p.close()

    def test_close_attempts_both_operations_and_retries_failed_release(self):
        p = self.playback()
        p.start()
        stream = self.factory.stream
        p.write(self.frame(0))
        stream.abort_error = OSError("abort error")
        stream.close_error = OSError("close error")
        with self.assertRaisesRegex(AudioDeviceError, "close error"):
            p.close()
        self.assertEqual(stream.events, ["start", "abort", "close"])
        self.assertEqual(p.snapshot().queued_frames, 0)
        stream.abort_error = stream.close_error = None
        p.close()
        p.close()
        self.assertEqual(stream.events, ["start", "abort", "close", "abort", "close"])

    def test_capture_to_playback_exact_bounded_pcm(self):
        capture = self.capture()
        sink = self.playback()
        capture.start()
        mic = self.factory.stream
        sink.start()
        speaker = self.factory.stream
        payload = bytes(range(256)) * 7 + bytes(range(128))
        self.assertEqual(len(payload), self.config.pcm_bytes)
        for seq in range(200):
            mic.input(payload)
            frame = capture.read()
            self.assertEqual(frame.stamp.sequence, seq)
            self.assertEqual(frame.stamp.pts_ns, seq * self.config.duration_ns)
            sink.write(frame)
            self.assertEqual(speaker.output(len(payload)), payload)
            self.clock.step(self.config.duration_ns)
        self.assertEqual(capture.snapshot().delivered_frames, 200)
        self.assertEqual(sink.snapshot().delivered_frames, 200)
        self.assertEqual(sink.snapshot().silence_callbacks, 0)
        capture.close()
        sink.close()

    def test_invalid_configuration_and_stereo_format(self):
        for kwargs in (dict(capacity_frames=0), dict(capacity_frames=65), dict(max_age_ns=True),
                       dict(max_age_ns=5_000_000_001), dict(device=-1), dict(device=True),
                       dict(latency="invalid"), dict(pts_offset_ns=-1)):
            with self.assertRaises(ValueError):
                self.capture(**kwargs)
        config = AudioConfig(sample_rate_hz=16000, channels=2, frame_ms=40)
        c = AudioCapture(config, stream_factory=self.factory, clock=self.clock)
        c.start()
        self.assertEqual((self.factory.stream.kw["blocksize"], self.factory.stream.kw["channels"]),
                         (640, 2))
        self.factory.stream.input(bytes(2560))
        self.assertEqual(len(c.read().pcm), 2560)
        c.close()


if __name__ == "__main__":
    unittest.main()
