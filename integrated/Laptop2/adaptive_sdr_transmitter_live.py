#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Laptop 1 - GNU Radio transmit chain: software DRY RUN (default) or B210 RF.

    adaptive_selected_symbols.c64  --> RRC interpolating FIR (4 sps) --> sink

Both modes run the SAME chain on the SAME stream; only the sink differs:
    default / --dry-run : file sink  -> adaptive_pulse_shaped.c64   (NO RF, UHD is never imported)
    --transmit-rf       : UHD USRP sink (B210)                       (explicit, confirmed)

The stream is never taken on trust.  Before either mode starts, it is checked
against adaptive_transmission_info.json (written by adaptive_sdr_transmitter.py):
size, SHA-256, sps, sample-rate, symbol count.  A stale, truncated or foreign
.c64 file is rejected.

Examples (PowerShell, radioconda python):
  python adaptive_sdr_transmitter_live.py                       # dry run, no RF
  python adaptive_sdr_transmitter_live.py --manifest "C:\\...\\transmitter\\adaptive_transmission_info.json"
  python adaptive_sdr_transmitter_live.py --tone-test --transmit-rf --serial 36C3FE5 --gain 40   # RF sanity test
  python adaptive_sdr_transmitter_live.py --transmit-rf --serial 36C3FE5 --gain 50
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Must match pilot_spec.py / the manifest (checked against the manifest below).
SPS = 4
SAMPLE_RATE = 1_000_000
RRC_ALPHA = 0.35
RRC_SPAN_SYMBOLS = 11
RRC_NTAPS = RRC_SPAN_SYMBOLS * SPS + 1
DEFAULT_FREQ = 2.45e9
# B210 TX gain 0 dB = LOWEST output power (about -80 dBm): useless over the air.
# 40 dB is roughly -40 dBm: safe on the bench and strong enough for a tone test at ~1 m.
DEFAULT_GAIN = 40.0
SAFE_GAIN_LIMIT = 70.0          # above this needs --allow-high-gain
B210_GAIN_MAX = 89.75
B210_FREQ_MIN, B210_FREQ_MAX = 70e6, 6e9
MANIFEST_NAME = "adaptive_transmission_info.json"


class LiveError(RuntimeError):
    pass


# ------------------------------------------------------------ manifest / stream
def find_manifest(explicit=None):
    """Locate the manifest without relying on the terminal's working directory."""
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise LiveError(f"Manifest not found: {p}")
        return p
    env = os.environ.get("ASDR_MANIFEST")
    if env and Path(env).is_file():
        return Path(env)
    candidates = [HERE / MANIFEST_NAME]
    for up in [HERE] + list(HERE.parents)[:4]:
        candidates.append(up / "transmitter" / MANIFEST_NAME)
    for c in candidates:
        if c.is_file():
            return c
    raise LiveError(
        "adaptive_transmission_info.json not found. Run adaptive_sdr_transmitter.py "
        "first, or pass --manifest <path> (or set ASDR_MANIFEST).")


def load_manifest(path):
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as error:
        raise LiveError(f"Manifest is not valid JSON: {error}")
    if not isinstance(m, dict):
        raise LiveError("Manifest must be a JSON object.")
    need = {"manifest_version": int, "modulation": str, "samples_per_symbol": int,
            "sample_rate_hz": int, "symbol_rate_hz": int, "stream_file": str,
            "stream_symbols": int, "stream_bytes": int, "stream_sha256": str,
            "expected_pulse_shaped_samples": int, "pilot": dict,
            "channel_estimate": dict}
    for key, kind in need.items():
        if key not in m or not isinstance(m[key], kind):
            raise LiveError(f"Manifest field {key!r} missing or wrong type "
                            "(re-run adaptive_sdr_transmitter.py).")
    if m["modulation"] not in ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM"):
        raise LiveError(f"Manifest modulation {m['modulation']!r} is not supported.")
    return m


def sha256_file(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def validate_stream(manifest, manifest_path, stream_override=None, samp_rate=SAMPLE_RATE):
    """Return the verified stream path or raise LiveError."""
    if manifest["samples_per_symbol"] != SPS:
        raise LiveError(f"Manifest sps {manifest['samples_per_symbol']} != flowgraph sps {SPS}.")
    if manifest["sample_rate_hz"] != samp_rate:
        raise LiveError(f"Manifest sample rate {manifest['sample_rate_hz']} != "
                        f"requested {samp_rate}. Stream was prepared for a different rate.")
    if manifest["symbol_rate_hz"] * SPS != samp_rate:
        raise LiveError("sample_rate != symbol_rate * sps.")
    rrc = manifest.get("rrc", {})
    if (rrc.get("alpha"), rrc.get("span_symbols")) != (RRC_ALPHA, RRC_SPAN_SYMBOLS):
        raise LiveError(f"Manifest RRC {rrc} != flowgraph (alpha {RRC_ALPHA}, span {RRC_SPAN_SYMBOLS}).")
    stream = Path(stream_override) if stream_override else Path(manifest_path).parent / manifest["stream_file"]
    if not stream.is_file():
        raise LiveError(f"IQ stream not found: {stream}")
    size = stream.stat().st_size
    if size != manifest["stream_bytes"] or size != 8 * manifest["stream_symbols"]:
        raise LiveError(f"IQ stream size {size} != manifest {manifest['stream_bytes']} "
                        "(stale or truncated stream).")
    if manifest["expected_pulse_shaped_samples"] != manifest["stream_symbols"] * SPS:
        raise LiveError("Manifest expected_pulse_shaped_samples is inconsistent.")
    if sha256_file(stream) != manifest["stream_sha256"]:
        raise LiveError("IQ stream SHA-256 differs from the manifest: this is NOT the "
                        "stream the AI prepared (stale or foreign file). Re-run "
                        "adaptive_sdr_transmitter.py.")
    return stream


def check_pilot_if_possible(stream, manifest):
    """Compare the first pilot symbols with pilot_spec.py when it can be found."""
    for up in [HERE] + list(HERE.parents)[:4]:
        if (up / "pilot_spec.py").is_file():
            sys.path.insert(0, str(up))
            try:
                import numpy as np
                import pilot_spec
            finally:
                sys.path.pop(0)
            n = manifest["pilot"]["symbols"]
            head = np.fromfile(stream, dtype=np.complex64, count=n)
            if manifest["pilot"]["id"] != pilot_spec.PILOT_ID or \
               not np.array_equal(head, pilot_spec.pilot_symbols(n)):
                raise LiveError("Pilot at the start of the stream does not match pilot_spec.py.")
            return True
    return False


# ------------------------------------------------------------ GNU Radio chain
def build_chain(stream, sink_factory, repeat, scale=1.0):
    """source -> RRC interpolator [-> scale] -> sink.  Identical for dry run and RF."""
    from gnuradio import gr, blocks, filter
    from gnuradio.filter import firdes

    class Chain(gr.top_block):
        def __init__(self):
            gr.top_block.__init__(self, "ASDR Laptop1 TX chain")
            self.taps = firdes.root_raised_cosine(1.0, SPS, 1.0, RRC_ALPHA, RRC_NTAPS)
            self.source = blocks.file_source(gr.sizeof_gr_complex, str(stream), bool(repeat))
            self.rrc = filter.interp_fir_filter_ccf(SPS, self.taps)
            self.rrc.declare_sample_delay(0)
            self.sink = sink_factory()
            if scale != 1.0:
                self.mult = blocks.multiply_const_cc(scale)
                self.connect(self.source, self.rrc, self.mult, self.sink)
            else:
                self.connect(self.source, self.rrc, self.sink)
    return Chain()


def dry_run(stream, manifest, shaped_out, scale):
    import numpy as np
    from gnuradio import gr, blocks
    shaped_out = Path(shaped_out)
    if shaped_out.exists():
        shaped_out.unlink()
    tb = build_chain(stream, lambda: blocks.file_sink(gr.sizeof_gr_complex, str(shaped_out)),
                     repeat=False, scale=scale)
    tb.run()
    tb.wait()
    expected = manifest["expected_pulse_shaped_samples"]
    got = shaped_out.stat().st_size // 8 if shaped_out.is_file() else 0
    if got != expected:
        raise LiveError(f"Pulse-shaped output has {got} samples, expected {expected}.")
    y = np.memmap(shaped_out, dtype=np.complex64, mode="r")
    taps = np.asarray(tb.taps, dtype=np.float64)

    # Independent check of the RRC interpolation on the head and the tail.
    x = np.memmap(stream, dtype=np.complex64, mode="r")
    n = len(x)
    W = min(n, 20000)
    H = RRC_SPAN_SYMBOLS + 1

    def ref(start_sym, count):
        lo = max(0, start_sym - H)
        up = np.zeros((start_sym + count - lo) * SPS, dtype=np.complex128)
        up[::SPS] = x[lo:start_sym + count]
        full = np.convolve(up, taps)[:len(up)] * scale
        return full[(start_sym - lo) * SPS:]

    def aligned_err(ref_seg, y_seg, d):
        """Max error between ref and y shifted by d samples (edges excluded)."""
        m = len(ref_seg) - abs(d)
        r = ref_seg[:m] if d >= 0 else ref_seg[-d:-d + m]
        v = y_seg[d:d + m] if d >= 0 else y_seg[:m]
        cut = RRC_NTAPS
        return float(np.max(np.abs(r[cut:-cut] - np.asarray(v[cut:-cut]))))

    ref_h, y_h = ref(0, W), np.asarray(y[:W * SPS])
    errs = {d: aligned_err(ref_h, y_h, d) for d in range(-RRC_NTAPS, RRC_NTAPS + 1)}
    shift = min(errs, key=errs.get)
    err_head = errs[shift]
    ref_t, y_t = ref(n - W, W), np.asarray(y[(n - W) * SPS:])
    err_tail = aligned_err(ref_t, y_t, shift)
    if not (err_head < 1e-4 and err_tail < 1e-4):
        raise LiveError(f"RRC output does not match the reference waveform (best head error "
                        f"{err_head:.2e} at shift {shift}, tail {err_tail:.2e}).")
    a = np.asarray(y[:min(len(y), 4_000_000)])
    if not np.all(np.isfinite(a.view(np.float32))):
        raise LiveError("Pulse-shaped output contains NaN/Inf.")
    peak = float(np.max(np.abs(a)))
    rms = float(np.sqrt(np.mean(np.abs(a) ** 2)))
    return {"samples": got, "peak": peak, "rms": rms, "err_head": err_head,
            "err_tail": err_tail, "shift": shift, "out": str(shaped_out)}


def validate_rf_args(a):
    if not a.serial or not re.fullmatch(r"[0-9A-Za-z]{4,16}", a.serial):
        raise LiveError("--serial is required for RF and must be the B210 serial "
                        "(find it with: uhd_find_devices). It is deliberately not hard-coded.")
    if not (B210_FREQ_MIN <= a.freq <= B210_FREQ_MAX):
        raise LiveError("Centre frequency outside the B210 range (70 MHz - 6 GHz).")
    if not (0.0 <= a.gain <= B210_GAIN_MAX) or not math.isfinite(a.gain):
        raise LiveError(f"TX gain must be 0..{B210_GAIN_MAX} dB.")
    if a.gain > SAFE_GAIN_LIMIT and not a.allow_high_gain:
        raise LiveError(f"TX gain {a.gain} dB exceeds {SAFE_GAIN_LIMIT} dB; add --allow-high-gain "
                        "only in an authorised, shielded or attenuated setup.")


def make_usrp_sink(a):
    """Create and configure the B210 sink, then print what UHD REALLY applied."""
    from gnuradio import uhd          # imported ONLY on RF paths
    dev = f"serial={a.serial}" + (f",{a.device_args}" if a.device_args else "")
    s = uhd.usrp_sink(dev, uhd.stream_args(cpu_format="fc32", channels=[0]), "")
    s.set_samp_rate(a.samp_rate)
    s.set_center_freq(a.freq, 0)
    s.set_antenna("TX/RX", 0)
    s.set_gain(a.gain, 0)
    rate, freq, gain, ant = s.get_samp_rate(), s.get_center_freq(0), s.get_gain(0), s.get_antenna(0)
    print(f"UHD readback : rate {rate/1e6:.6f} MS/s | centre {freq/1e9:.6f} GHz | "
          f"gain {gain:.2f} dB | TX antenna {ant}")
    if abs(rate - a.samp_rate) > 1 or abs(freq - a.freq) > 1000:
        print("WARNING: UHD did not apply the requested rate/frequency exactly.")
    if abs(gain - a.gain) > 0.5:
        print(f"WARNING: UHD applied gain {gain} dB, not the requested {a.gain} dB.")
    return s


def run_tone(a):
    """RF sanity test: one continuous tone at +offset from the centre frequency.
    No file, no AI, no stream, no packets - only proves host -> B210 -> antenna."""
    validate_rf_args(a)
    if not (0 < a.tone_amplitude <= 0.9):
        raise LiveError("--tone-amplitude must be in (0, 0.9].")
    if abs(a.tone_offset) > a.samp_rate / 4:
        raise LiveError("--tone-offset must be within +/- samp_rate/4.")
    secs = a.duration or 30.0
    print("=" * 60)
    print("RF TONE TEST REQUESTED  (single CW tone, no data)")
    print(f"  Device serial : {a.serial}   Frequency: {a.freq/1e9:.4f} GHz   TX gain: {a.gain} dB")
    print(f"  Tone          : {(a.freq + a.tone_offset)/1e9:.6f} GHz  (centre {a.tone_offset/1e3:+.0f} kHz), "
          f"amplitude {a.tone_amplitude} ({20*math.log10(a.tone_amplitude):.1f} dBFS)")
    print(f"  Duration      : {secs:.0f} s")
    print("=" * 60)
    if not a.yes:
        if input("Type TRANSMIT to start RF (anything else aborts): ").strip() != "TRANSMIT":
            print("Aborted. No RF was emitted.")
            return 1
    from gnuradio import gr, analog
    tb = gr.top_block("ASDR tone test")
    src = analog.sig_source_c(a.samp_rate, analog.GR_COS_WAVE, a.tone_offset, a.tone_amplitude, 0)
    tb.connect(src, make_usrp_sink(a))
    tb.start()
    print("Transmitting tone... (UHD prints 'U' on underflow; Ctrl+C stops)")
    try:
        time.sleep(secs)
    except KeyboardInterrupt:
        pass
    finally:
        tb.stop()
        tb.wait()
    print("Tone stopped.")
    return 0


def run_rf(stream, manifest, a):
    validate_rf_args(a)
    ce = manifest["channel_estimate"]
    print("=" * 60)
    print("RF TRANSMISSION REQUESTED")
    print(f"  Device serial : {a.serial}")
    print(f"  Frequency     : {a.freq/1e9:.4f} GHz")
    print(f"  TX gain       : {a.gain} dB")
    print(f"  Sample rate   : {a.samp_rate/1e6} MS/s  ({SPS} sps, RRC {RRC_ALPHA})")
    print(f"  Modulation    : {manifest['modulation']}   (stream SHA-256 verified)")
    print(f"  Channel source: {ce.get('provenance')}"
          f"{'  <-- SIMULATED, not a real measurement' if not ce.get('real_receiver_feedback') else ''}")
    print(f"  Repeat        : {'no (single pass)' if a.once else 'yes (continuous)'}")
    print(f"  Output scale  : {a.scale}  (check the dry-run RMS/peak line before RF)")
    print("=" * 60)
    if not a.yes:
        if input("Type TRANSMIT to start RF (anything else aborts): ").strip() != "TRANSMIT":
            print("Aborted. No RF was emitted.")
            return 1
    # Stream from a LOCAL temp copy (not OneDrive / network), re-verified against the manifest.
    local = Path(tempfile.gettempdir()) / "asdr_tx_stream.c64"
    shutil.copyfile(stream, local)
    if sha256_file(local) != manifest["stream_sha256"]:
        raise LiveError("Local copy of the stream failed SHA-256 verification.")
    stream = local

    def sink():
        return make_usrp_sink(a)

    tb = build_chain(stream, sink, repeat=not a.once, scale=a.scale)

    def stop(sig=None, frame=None):
        print("\nStopping transmitter...")
        tb.stop()
        tb.wait()
        sys.exit(0)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    tb.start()
    try:
        if a.duration:
            time.sleep(a.duration)
        elif a.once:
            tb.wait()
        else:
            input("Transmitting. Press Enter to stop...\n")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        tb.stop()
        tb.wait()
    print("Transmission stopped.")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Laptop 1 transmit chain (dry run by default)")
    p.add_argument("--manifest", type=Path, help="adaptive_transmission_info.json")
    p.add_argument("--stream", type=Path, help="override IQ file (still verified against manifest)")
    p.add_argument("--shaped-out", type=Path, help="dry-run output (default: next to manifest)")
    p.add_argument("--samp-rate", type=int, default=SAMPLE_RATE)
    p.add_argument("--scale", type=float, default=1.0, help="linear amplitude scale after RRC")
    p.add_argument("--dry-run", action="store_true", help="explicit software-only mode (default)")
    rf = p.add_argument_group("RF (real transmission)")
    rf.add_argument("--transmit-rf", action="store_true", help="ENABLE real B210 transmission")
    rf.add_argument("--serial", help="B210 serial, e.g. 36C3FE5 (confirm with uhd_find_devices)")
    rf.add_argument("--freq", type=float, default=DEFAULT_FREQ)
    rf.add_argument("--gain", type=float, default=DEFAULT_GAIN)
    rf.add_argument("--allow-high-gain", action="store_true")
    rf.add_argument("--once", action="store_true", help="send the stream once instead of repeating")
    rf.add_argument("--duration", type=float, help="stop automatically after N seconds")
    rf.add_argument("--yes", action="store_true", help="skip the TRANSMIT confirmation prompt")
    rf.add_argument("--device-args", default="", help="extra UHD device args, e.g. master_clock_rate=16e6")
    rf.add_argument("--tone-test", action="store_true",
                    help="RF sanity test: transmit one CW tone (needs --transmit-rf; no manifest/stream)")
    rf.add_argument("--tone-offset", type=float, default=100e3, help="tone offset from centre, Hz")
    rf.add_argument("--tone-amplitude", type=float, default=0.5)
    a = p.parse_args(argv)

    if a.transmit_rf and a.dry_run:
        p.error("--dry-run and --transmit-rf are mutually exclusive")
    if a.tone_test and not a.transmit_rf:
        p.error("--tone-test emits RF, so it also needs --transmit-rf (and --serial)")
    try:
        if a.tone_test:
            return run_tone(a)
        if not (0 < a.scale <= 4):
            raise LiveError("--scale must be in (0, 4].")
        mpath = find_manifest(a.manifest)
        manifest = load_manifest(mpath)
        stream = validate_stream(manifest, mpath, a.stream, a.samp_rate)
        pilot_ok = check_pilot_if_possible(stream, manifest)
        print(f"Manifest : {mpath}")
        print(f"Stream   : {stream}  (size + SHA-256 verified)")
        print(f"Pilot    : {'verified against pilot_spec.py' if pilot_ok else 'pilot_spec.py not found - covered by SHA-256 only'}")
        print(f"Modulation {manifest['modulation']} | symbols {manifest['stream_symbols']} | "
              f"channel source {manifest['channel_estimate'].get('provenance')}")
        print(f"Prepared : {manifest.get('created_utc', 'unknown time')} | source file: "
              f"{manifest.get('source_file', {}).get('name', '?')}")
        if not manifest["channel_estimate"].get("real_receiver_feedback"):
            print("NOTE     : SNR for this stream was SIMULATED - not a live receiver measurement.")
        if a.transmit_rf:
            return run_rf(stream, manifest, a)
        shaped = a.shaped_out or (mpath.parent / "adaptive_pulse_shaped.c64")
        r = dry_run(stream, manifest, shaped, a.scale)
        print("\nDRY RUN COMPLETE - NO RF WAS TRANSMITTED (UHD not loaded)")
        print(f"Pulse-shaped samples : {r['samples']} (= symbols x {SPS})")
        print(f"RRC check vs numpy   : head {r['err_head']:.2e}, tail {r['err_tail']:.2e}  OK "
              f"(alignment shift {r['shift']} samples)")
        print(f"Output level         : RMS {r['rms']:.4f}, peak {r['peak']:.4f} (full scale = 1.0)")
        if r["peak"] * 1.0 > 0.95:
            print("WARNING: peak is near full scale; reduce --scale to avoid DAC clipping.")
        print(f"Written              : {r['out']}")
        return 0
    except LiveError as error:
        print("\nTRANSMITTER STOPPED:", error)
        return 1
    except ImportError as error:
        print("\nTRANSMITTER STOPPED: GNU Radio could not be imported "
              f"({error}). Run with radioconda python.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
