"""Persistent native Opus encoding/decoding for the Phase 10 PCM contracts.

This module operates on raw Opus packets, not Ogg/Opus files. It has no audio
device, disk or radio dependency and no per-frame subprocess. Native libopus is loaded only
when constructing a codec. Calls on an instance must be serialized.
"""
import argparse
import ctypes as ct
import ctypes.util
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
import time
import weakref

from adaptive_sdr.multimedia.architecture import (
    AudioConfig, PCM16Frame, FrameStamp, EncodedFrame, MediaKind, MediaCodec,
)

# Bound an entire Opus packet (potentially multiple internal frames). This
# allows the configured 60 ms / 256 kbit/s case; 1275 is a per-frame
# maximum, not a safe universal bound for a multi-frame Opus packet.
MAX_OPUS_PACKET_BYTES = 4000
_APPLICATION = {"voice": 2048, "audio": 2049, "low_delay": 2051}
_SET_BITRATE = 4002
_GET_BITRATE = 4003
_SET_VBR = 4006
_SET_COMPLEXITY = 4010
_SET_VBR_CONSTRAINT = 4020
_GET_LOOKAHEAD = 4027
_RESET = 4028


class OpusError(RuntimeError):
    """Native codec operation failed."""


class OpusUnavailable(OpusError):
    """A usable native libopus library is not available."""


@dataclass(frozen=True, slots=True)
class OpusOptions:
    application: str = "voice"
    complexity: int = 5
    variable_bitrate: bool = True
    constrained_vbr: bool = True

    def __post_init__(self):
        if not isinstance(self.application, str) or self.application not in _APPLICATION:
            raise ValueError("invalid Opus application")
        if type(self.complexity) is not int or not 0 <= self.complexity <= 10:
            raise ValueError("Opus complexity must be 0..10")
        if type(self.variable_bitrate) is not bool or type(self.constrained_vbr) is not bool:
            raise ValueError("invalid Opus VBR setting")
        if self.constrained_vbr and not self.variable_bitrate:
            raise ValueError("constrained VBR requires variable bitrate")


def _library_candidates():
    """Prefer the active environment; never search Windows working directory."""
    prefix = Path(sys.prefix)
    if sys.platform == "win32":
        names = ("opus.dll", "libopus-0.dll", "libopus.dll", "opus-0.dll")
        for directory in (prefix / "Library" / "bin", prefix / "DLLs", prefix / "bin", prefix):
            for name in names:
                path = directory / name
                if path.is_file():
                    yield str(path.resolve())
        # No bare DLL names or fallback to a different Conda environment.
        return
    names = ("libopus.0.dylib", "libopus.dylib") if sys.platform == "darwin" else ("libopus.so.0", "libopus.so")
    for name in names:
        path = prefix / "lib" / name
        if path.is_file():
            yield str(path.resolve())
    detected = ctypes.util.find_library("opus")
    if detected:
        yield detected
    yield from names


class _OpusAPI:
    def __init__(self, dll):
        self.dll = dll
        v, i, p16, p8, pi = ct.c_void_p, ct.c_int, ct.POINTER(ct.c_int16), ct.POINTER(ct.c_ubyte), ct.POINTER(ct.c_int)
        # ctl is cdecl and variadic: declare only the fixed arguments; pass
        # all variadic integers/pointers explicitly with ctypes types.
        specs = {
            "opus_get_version_string": (ct.c_char_p, []),
            "opus_strerror": (ct.c_char_p, [i]),
            "opus_encoder_create": (v, [ct.c_int32, i, i, pi]),
            "opus_encoder_destroy": (None, [v]),
            "opus_encoder_ctl": (i, [v, i]),
            "opus_encode": (ct.c_int32, [v, p16, i, p8, ct.c_int32]),
            "opus_decoder_create": (v, [ct.c_int32, i, pi]),
            "opus_decoder_destroy": (None, [v]),
            "opus_decoder_ctl": (i, [v, i]),
            "opus_decode": (i, [v, p8, ct.c_int32, p16, i, i]),
            "opus_packet_get_nb_samples": (i, [p8, ct.c_int32, ct.c_int32]),
        }
        for name, (restype, argtypes) in specs.items():
            fn = getattr(dll, name)
            fn.restype, fn.argtypes = restype, argtypes
            setattr(self, name, fn)

    @property
    def version(self):
        return self.opus_get_version_string().decode("ascii", errors="replace")

    def check(self, code, operation):
        if code < 0:
            detail = self.opus_strerror(code).decode("ascii", errors="replace")
            raise OpusError(f"{operation}: {detail} ({code})")
        return code


def _load_api():
    errors = []
    try:
        candidates = tuple(dict.fromkeys(_library_candidates()))
    except OSError as exc:
        raise OpusUnavailable(f"libopus discovery failed: {exc}") from exc
    for candidate in candidates:
        try:
            api = _OpusAPI(ct.CDLL(candidate))
            return api
        except (OSError, AttributeError) as exc:
            errors.append(f"{candidate}: {exc}")
    detail = "; ".join(errors)[:1500] or "no libopus library found in the active environment"
    raise OpusUnavailable(detail)


def _config(config):
    config = AudioConfig() if config is None else config
    if not isinstance(config, AudioConfig):
        raise ValueError("expected AudioConfig")
    if sys.byteorder != "little":
        raise OpusUnavailable("PCM16LE codec adapter requires a little-endian host")
    return config


class _Codec:
    def _setup(self, api, config, handle, destroy, ctl):
        self._api = api
        self.config = config
        self._handle = handle
        self._destroy = weakref.finalize(self, destroy, handle)
        self._ctl = ctl
        self._last = None

    @property
    def version(self):
        return self._api.version

    @property
    def closed(self):
        return self._handle is None

    def _ensure_open(self):
        if self.closed:
            raise OpusError("codec is closed")

    def _control(self, request, *args):
        self._ensure_open()
        return self._api.check(self._ctl(self._handle, request, *args), "Opus control")

    def _reset_state(self):
        self._control(_RESET)

    def reset(self):
        """Explicitly reset codec history and start a new logical timeline."""
        self._reset_state()
        self._last = None

    def _discontinuous(self, stamp):
        if self._last is None:
            return False
        if stamp.sequence <= self._last.sequence or stamp.pts_ns < self._last.end_pts_ns:
            raise ValueError("duplicate or out-of-order Opus frame")
        return stamp.sequence != self._last.sequence + 1 or stamp.pts_ns != self._last.end_pts_ns

    def _recover_error(self):
        # A failed native operation must not leave unknown internal codec
        # history. Keep the last successful timeline position for admission.
        try:
            self._reset_state()
        except OpusError:
            self.close()

    def flush(self):
        """One raw packet/frame per call; no delayed file-container packets."""
        self._ensure_open()
        return ()

    def close(self):
        if not self.closed:
            self._handle = None
            self._destroy()

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class OpusEncoder(_Codec):
    def __init__(self, config=None, options=None):
        config = _config(config)
        options = OpusOptions() if options is None else options
        if not isinstance(options, OpusOptions):
            raise ValueError("expected OpusOptions")
        api = _load_api()
        error = ct.c_int()
        handle = api.opus_encoder_create(config.sample_rate_hz, config.channels,
                                         _APPLICATION[options.application], ct.byref(error))
        if error.value < 0 or not handle:
            if handle:
                api.opus_encoder_destroy(handle)
            api.check(error.value, "create Opus encoder")
            raise OpusError("Opus encoder creation returned no handle")
        self._setup(api, config, handle, api.opus_encoder_destroy, api.opus_encoder_ctl)
        self.options = options
        try:
            self._control(_SET_BITRATE, ct.c_int(config.bitrate_bps))
            self._control(_SET_COMPLEXITY, ct.c_int(options.complexity))
            self._control(_SET_VBR, ct.c_int(int(options.variable_bitrate)))
            self._control(_SET_VBR_CONSTRAINT, ct.c_int(int(options.constrained_vbr)))
            self._packet_buffer = (ct.c_ubyte * MAX_OPUS_PACKET_BYTES)()
            self._pcm_type = ct.c_int16 * (config.samples_per_channel * config.channels)
        except Exception:
            self.close()
            raise

    @property
    def lookahead_samples(self):
        value = ct.c_int()
        self._control(_GET_LOOKAHEAD, ct.byref(value))
        return value.value

    @property
    def effective_bitrate_bps(self):
        value = ct.c_int()
        self._control(_GET_BITRATE, ct.byref(value))
        return value.value

    def encode(self, frame):
        self._ensure_open()
        if not isinstance(frame, PCM16Frame) or frame.config != self.config:
            raise ValueError("Opus input must match configured PCM format")
        if self._discontinuous(frame.stamp):
            self._reset_state()
        pcm = self._pcm_type.from_buffer_copy(frame.pcm)
        try:
            n = self._api.check(self._api.opus_encode(
                self._handle, pcm, self.config.samples_per_channel,
                self._packet_buffer, MAX_OPUS_PACKET_BYTES), "Opus encode")
            if not 1 <= n <= MAX_OPUS_PACKET_BYTES:
                raise OpusError("invalid Opus encoded packet length")
        except OpusError:
            self._recover_error()
            raise
        packet = ct.string_at(self._packet_buffer, n)
        self._last = frame.stamp
        return (EncodedFrame(MediaKind.AUDIO, MediaCodec.OPUS, self.config, frame.stamp, packet),)


class OpusDecoder(_Codec):
    def __init__(self, config=None):
        config = _config(config)
        api = _load_api()
        error = ct.c_int()
        handle = api.opus_decoder_create(config.sample_rate_hz, config.channels, ct.byref(error))
        if error.value < 0 or not handle:
            if handle:
                api.opus_decoder_destroy(handle)
            api.check(error.value, "create Opus decoder")
            raise OpusError("Opus decoder creation returned no handle")
        self._setup(api, config, handle, api.opus_decoder_destroy, api.opus_decoder_ctl)
        try:
            self._pcm_buffer = (ct.c_int16 * (config.samples_per_channel * config.channels))()
        except Exception:
            self.close()
            raise

    def _decode(self, packet, length, stamp):
        try:
            n = self._api.check(self._api.opus_decode(
                self._handle, packet, length, self._pcm_buffer,
                self.config.samples_per_channel, 0), "Opus decode")
            if n != self.config.samples_per_channel:
                raise OpusError("decoded Opus duration does not match PCM frame")
        except OpusError:
            self._recover_error()
            raise
        self._last = stamp
        return PCM16Frame(self.config, stamp, ct.string_at(self._pcm_buffer, self.config.pcm_bytes))

    def decode(self, frame):
        self._ensure_open()
        if (not isinstance(frame, EncodedFrame) or frame.kind != MediaKind.AUDIO or
                frame.codec != MediaCodec.OPUS or frame.config != self.config):
            raise ValueError("expected configured Opus audio access unit")
        length = len(frame.payload)
        if not 1 <= length <= MAX_OPUS_PACKET_BYTES:
            raise ValueError("Opus packet exceeds decoder size bound")
        gap = self._discontinuous(frame.stamp)
        packet = (ct.c_ubyte * length).from_buffer_copy(frame.payload)
        # Header duration inspection does not prove packet integrity. Native
        # decode still validates the compressed payload as far as Opus can.
        n = self._api.check(self._api.opus_packet_get_nb_samples(
            packet, length, self.config.sample_rate_hz), "Opus packet duration")
        if n != self.config.samples_per_channel:
            raise ValueError("Opus packet duration does not match configured frame")
        if gap:
            self._reset_state()
        return (self._decode(packet, length, frame.stamp),)

    def conceal(self, stamp):
        """Explicitly synthesize one missing, contiguous frame using Opus PLC.

        An application must identify the missing frame and its stamp; no
        unbounded auto-gap filling and no claim of lost speech reconstruction.
        """
        self._ensure_open()
        if not isinstance(stamp, FrameStamp) or stamp.duration_ns != self.config.duration_ns:
            raise ValueError("invalid missing-frame stamp")
        if self._last is None or self._discontinuous(stamp):
            raise ValueError("PLC requires the next contiguous frame after decoded audio")
        return (self._decode(None, 0, stamp),)


def _signal_quality_metrics(reference, decoded):
    """Return aligned PCM distortion metrics for equal-length sample sequences."""
    if len(reference) != len(decoded) or not reference:
        raise ValueError("quality metrics require equal non-empty signals")
    count = len(reference)
    signal_energy = 0.0
    error_energy = 0.0
    peak_error = 0
    dot = 0.0
    decoded_energy = 0.0
    for original, recovered in zip(reference, decoded):
        error = original - recovered
        signal_energy += original * original
        decoded_energy += recovered * recovered
        error_energy += error * error
        dot += original * recovered
        if abs(error) > peak_error:
            peak_error = abs(error)
    mse = error_energy / count
    correlation_denominator = math.sqrt(signal_energy * decoded_energy)
    correlation = dot / correlation_denominator if correlation_denominator else 0.0
    snr_db = (float("inf") if error_energy == 0 else
              10.0 * math.log10(signal_energy / error_energy) if signal_energy else float("-inf"))
    return {
        "aligned_signal_correlation": correlation,
        "signal_to_noise_ratio_db": snr_db,
        "mean_squared_error": mse,
        "peak_absolute_error": peak_error,
    }


def self_test(frames=100):
    """Real native, in-memory synthetic test signal; no media device or file."""
    if type(frames) is not int or not 20 <= frames <= 2000:
        raise ValueError("self-test frames must be 20..2000")
    config = AudioConfig()
    source, decoded = [], []
    packet_bytes = 0
    encode_ns = decode_ns = 0
    with OpusEncoder(config) as encoder, OpusDecoder(config) as decoder:
        lookahead = encoder.lookahead_samples
        version = encoder.version
        effective_bitrate = encoder.effective_bitrate_bps
        for seq in range(frames):
            offset = seq * config.samples_per_channel
            # A non-musical, deterministic single-frequency test signal.
            samples = [int(10000 * math.sin(2 * math.pi * 733 * (offset+i) / config.sample_rate_hz))
                       for i in range(config.samples_per_channel)]
            source.extend(samples)
            raw = PCM16Frame(config, config.stamp(seq, seq * config.duration_ns),
                             struct.pack("<" + "h" * len(samples), *samples))
            start = time.perf_counter_ns()
            packet, = encoder.encode(raw)
            encode_ns += time.perf_counter_ns() - start
            start = time.perf_counter_ns()
            out, = decoder.decode(packet)
            decode_ns += time.perf_counter_ns() - start
            if out.stamp != raw.stamp or len(out.pcm) != config.pcm_bytes:
                raise OpusError("round-trip frame metadata/length mismatch")
            packet_bytes += len(packet.payload)
            decoded.extend(struct.unpack("<" + "h" * len(samples), out.pcm))
    # Real Opus is lossy and has algorithmic delay. Compare the decoded
    # signal with the input at aligned sample positions after warm-up.
    warmup = config.samples_per_channel * 5
    if not 0 <= lookahead < len(source) - warmup:
        raise OpusError("unexpected codec lookahead")
    a = source[warmup:len(source)-lookahead]
    b = decoded[warmup+lookahead:]
    quality = _signal_quality_metrics(a, b)
    correlation = quality["aligned_signal_correlation"]
    raw_bytes = frames * config.pcm_bytes
    if not correlation > 0.8 or not 0 < packet_bytes < raw_bytes:
        raise OpusError("native Opus compression/signal round-trip check failed")
    return {
        "native_library": version, "frames": frames, "raw_pcm_bytes": raw_bytes,
        "opus_packet_bytes": packet_bytes, "compression_ratio": raw_bytes / packet_bytes,
        "configured_bitrate_bps": config.bitrate_bps, "effective_bitrate_bps": effective_bitrate,
        "measured_payload_bitrate_bps": packet_bytes * 8 * 1000 / (frames * config.frame_ms),
        "lookahead_samples": lookahead, "lookahead_ms": lookahead * 1000 / config.sample_rate_hz,
        **quality,
        "mean_encode_ms": encode_ns / frames / 1_000_000,
        "mean_decode_ms": decode_ns / frames / 1_000_000,
        "physical_audio_io_tested": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Native Opus in-memory software self-test")
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args(argv)
    print(json.dumps(self_test(args.frames), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
