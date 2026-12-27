"""Native and dependency-independent Opus checks; no actual media devices."""
from dataclasses import replace
import math
import struct
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from adaptive_sdr.multimedia import opus_codec as o
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, MediaKind, MediaCodec, FrameStamp, PCM16Frame, EncodedFrame,
)


def pcm(config, seq=0, *, offset=0):
    # Constant-frequency engineering test signal, interleaved channels.
    length = config.samples_per_channel
    values = []
    for i in range(length):
        for ch in range(config.channels):
            values.append(int(9000*math.sin(2*math.pi*(733+214*ch)*(seq*length+i)/config.sample_rate_hz)))
    return PCM16Frame(config, config.stamp(seq, 100+seq*config.duration_ns, pts_offset_ns=offset),
                      struct.pack("<"+"h"*len(values), *values))


class TestOpusWithoutNative(unittest.TestCase):
    def test_options_and_config_validation_precede_loading(self):
        for kwargs in (dict(application="invalid"), dict(complexity=True), dict(complexity=11),
                       dict(variable_bitrate=1), dict(constrained_vbr="yes"),
                       dict(variable_bitrate=False, constrained_vbr=True)):
            with self.assertRaises(ValueError):
                o.OpusOptions(**kwargs)
        with patch.object(o, "_load_api", side_effect=AssertionError("must not load")):
            with self.assertRaises(ValueError):
                o.OpusEncoder("invalid")
            with self.assertRaises(ValueError):
                o.OpusEncoder(options={})
            with self.assertRaises(ValueError):
                o.OpusDecoder("invalid")
        self.assertEqual(o.OpusOptions().application, "voice")
        self.assertEqual(o.OpusOptions().complexity, 5)

    def test_unavailable_native_reported(self):
        with patch.object(o, "_library_candidates", return_value=()):
            with self.assertRaisesRegex(o.OpusUnavailable, "active environment"):
                o.OpusEncoder()
        with patch.object(o, "_library_candidates", return_value=("invalid",)), patch.object(o.ct, "CDLL", side_effect=OSError("missing symbol")):
            with self.assertRaisesRegex(o.OpusUnavailable, "missing symbol"):
                o.OpusDecoder()

    def test_windows_candidates_are_active_environment_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            folder = prefix/"Library"/"bin"
            folder.mkdir(parents=True)
            library = folder/"opus.dll"
            library.touch()
            with patch.object(o.sys, "platform", "win32"), patch.object(o.sys, "prefix", tmp), patch.object(o.ctypes.util, "find_library", side_effect=AssertionError("no unsafe DLL search")):
                candidates = tuple(o._library_candidates())
            self.assertEqual(candidates, (str(library.resolve()),))

    def test_selftest_argument_bound(self):
        for count in (0, 19, 2001, True, 20.5):
            with self.assertRaises(ValueError):
                o.self_test(count)


class TestNativeOpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            with o.OpusEncoder() as encoder, o.OpusDecoder() as decoder:
                cls.version = encoder.version
        except o.OpusUnavailable as exc:
            raise unittest.SkipTest("native libopus unavailable: " + str(exc))

    def test_real_selftest_signal_compression_delay(self):
        report = o.self_test(40)
        self.assertEqual(report["frames"], 40)
        self.assertEqual(report["raw_pcm_bytes"], 40*AudioConfig().pcm_bytes)
        self.assertGreater(report["compression_ratio"], 2)
        self.assertGreater(report["aligned_signal_correlation"], 0.8)
        self.assertGreater(report["lookahead_samples"], 0)
        self.assertEqual(report["effective_bitrate_bps"], 24000)
        self.assertFalse(report["physical_audio_io_tested"])

    def test_all_supported_rates_channels_and_frame_durations(self):
        for rate in (8000,12000,16000,24000,48000):
            for channels in (1,2):
                for ms in (10,20,40,60):
                    with self.subTest(rate=rate, channels=channels, duration=ms):
                        config = AudioConfig(rate, channels, ms, 24000 if channels==1 else 48000)
                        with o.OpusEncoder(config) as encoder, o.OpusDecoder(config) as decoder:
                            frame = pcm(config, offset=5_000_000)
                            packet, = encoder.encode(frame)
                            self.assertEqual((packet.kind, packet.codec, packet.stamp),
                                             (MediaKind.AUDIO, MediaCodec.OPUS, frame.stamp))
                            self.assertGreater(len(packet.payload), 0)
                            self.assertLessEqual(len(packet.payload), o.MAX_OPUS_PACKET_BYTES)
                            result, = decoder.decode(packet)
                            self.assertEqual(result.stamp, frame.stamp)
                            self.assertEqual(len(result.pcm), config.pcm_bytes)
                            self.assertEqual(encoder.flush(), ())
                            self.assertEqual(decoder.flush(), ())

    def test_high_bitrate_multiframe_and_cbr(self):
        config = AudioConfig(48000,2,60,256000)
        opts = o.OpusOptions(application="audio", complexity=8,
                             variable_bitrate=False, constrained_vbr=False)
        with o.OpusEncoder(config, opts) as encoder, o.OpusDecoder(config) as decoder:
            self.assertEqual(encoder.effective_bitrate_bps, 256000)
            packet, = encoder.encode(pcm(config))
            # 60 ms * 256 kbit/s = 1920 bytes; a multi-frame Opus packet
            # can exceed a single-frame 1275-byte limit.
            self.assertGreater(len(packet.payload), 1275)
            self.assertLessEqual(len(packet.payload), o.MAX_OPUS_PACKET_BYTES)
            self.assertEqual(len(decoder.decode(packet)[0].pcm), config.pcm_bytes)

    def test_duplicate_and_discontinuous_packet_handling(self):
        config = AudioConfig()
        with o.OpusEncoder(config) as encoder, o.OpusDecoder(config) as decoder:
            p0, = encoder.encode(pcm(config, 0))
            decoder.decode(p0)
            with self.assertRaises(ValueError):
                encoder.encode(pcm(config, 0))
            with self.assertRaises(ValueError):
                decoder.decode(p0)
            # Discontinuous forward jump resets persistent codec history;
            # does not invent an unbounded batch of missing frames.
            p8, = encoder.encode(pcm(config, 8))
            out, = decoder.decode(p8)
            self.assertEqual(out.stamp.sequence, 8)
            encoder.reset()
            decoder.reset()
            p0, = encoder.encode(pcm(config, 0))
            self.assertEqual(decoder.decode(p0)[0].stamp.sequence, 0)

    def test_explicit_single_frame_loss_concealment(self):
        config = AudioConfig()
        with o.OpusEncoder(config) as encoder, o.OpusDecoder(config) as decoder:
            packets = [encoder.encode(pcm(config, n))[0] for n in range(4)]
            with self.assertRaises(ValueError):
                decoder.conceal(packets[0].stamp)
            decoder.decode(packets[0])
            with self.assertRaises(ValueError):
                decoder.conceal(packets[2].stamp)
            lost, = decoder.conceal(packets[1].stamp)
            self.assertEqual(lost.stamp, packets[1].stamp)
            self.assertEqual(len(lost.pcm), config.pcm_bytes)
            with self.assertRaises(ValueError):
                decoder.conceal(packets[1].stamp)
            self.assertEqual(decoder.decode(packets[2])[0].stamp.sequence, 2)
            self.assertEqual(decoder.decode(packets[3])[0].stamp.sequence, 3)

    def test_bad_duration_payload_and_type_rejected(self):
        config = AudioConfig()
        short = AudioConfig(frame_ms=10)
        with o.OpusEncoder(config) as encoder, o.OpusDecoder(config) as decoder, o.OpusEncoder(short) as other:
            with self.assertRaises(ValueError):
                encoder.encode(pcm(short))
            packet, = encoder.encode(pcm(config))
            short_packet, = other.encode(pcm(short))
            with self.assertRaises(ValueError):
                decoder.decode(replace(packet, payload=short_packet.payload))
            with self.assertRaises(ValueError):
                decoder.decode(replace(packet, payload=bytes(o.MAX_OPUS_PACKET_BYTES+1)))
            with self.assertRaises(o.OpusError):
                decoder.decode(replace(packet, payload=b"\x03"))
            with self.assertRaises(ValueError):
                decoder.decode(pcm(config))
            # Rejections do not advance the valid timeline.
            self.assertEqual(decoder.decode(packet)[0].stamp, packet.stamp)

    def test_low_delay_options_run(self):
        config = AudioConfig()
        with o.OpusEncoder(config, o.OpusOptions(application="low_delay", complexity=0)) as e, o.OpusDecoder(config) as d:
            self.assertGreater(e.lookahead_samples, 0)
            self.assertEqual(len(d.decode(e.encode(pcm(config))[0])[0].pcm), config.pcm_bytes)

    def test_context_manager_close_and_no_reuse(self):
        config = AudioConfig()
        encoder = o.OpusEncoder(config)
        decoder = o.OpusDecoder(config)
        with encoder, decoder:
            packet, = encoder.encode(pcm(config))
            decoder.decode(packet)
        self.assertTrue(encoder.closed)
        self.assertTrue(decoder.closed)
        encoder.close()
        decoder.close()
        for action in (lambda: encoder.encode(pcm(config)), lambda: decoder.decode(packet),
                       encoder.flush, decoder.reset, lambda: decoder.conceal(packet.stamp)):
            with self.assertRaises(o.OpusError):
                action()


if __name__ == "__main__":
    unittest.main()
