#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Laptop 2 - B210 IQ capture (GNU Radio + UHD).  Replaces the old 'press Enter' recorder.

!! This is a hand-written, runnable replacement for the file GNU Radio Companion generated
!! from adaptive_sdr_receiver_live.grc.  Do NOT open that .grc and press Generate: it would
!! overwrite this file with the old unbounded recorder.

Safe by default: with no flag nothing is started.  UHD/GNU Radio are imported only by
--capture.  --probe only runs the UHD command-line enumerator (opens no stream).

  --probe                              list connected USRPs (uhd_find_devices)
  --capture --serial S --out FILE      bounded RX capture, complex64, one file, then exit
        length: --manifest <adaptive_transmission_info.json>   (2.1 stream lengths, automatic)
           or   --seconds N  /  --samples N
  --check-only                         validate the configuration and print it; no hardware

Capture length matters: if the transmitter repeats the stream, the capture can start in the
middle of it, so one complete repetition is only guaranteed after 2 stream lengths.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot_spec as spec  # noqa: E402

DEFAULT_FREQ = spec.CENTER_FREQ_HZ
DEFAULT_RATE = spec.SAMPLE_RATE
DEFAULT_GAIN = 20.0
DEFAULT_ANT = "RX2"
B210_RX_GAIN_MAX = 76.0
B210_ANTENNAS = ("RX2", "TX/RX")
B210_FREQ_MIN, B210_FREQ_MAX = 70e6, 6e9
SETTLE_S = 0.3                    # samples discarded after start (AGC/LO settling)
MAX_SAMPLES_DEFAULT = 200_000_000  # 1.6 GB - override with --allow-large


class HardwareError(RuntimeError):
    """Clear, user-facing hardware / configuration failure."""


def expected_samples_from_manifest(path):
    p = Path(path)
    if not p.is_file():
        raise HardwareError(f"Manifest not found: {p}")
    try:
        m = json.loads(p.read_text(encoding="utf-8-sig"))
        n = int(m["expected_pulse_shaped_samples"])
    except (ValueError, KeyError, TypeError) as e:
        raise HardwareError(f"Manifest unusable for capture length ({e})")
    if m.get("sample_rate_hz") != DEFAULT_RATE:
        raise HardwareError("Manifest sample rate differs from the receiver's configured sample-rate protocol")
    return n


def validate_config(a):
    """Pure validation: raises HardwareError. Never touches hardware."""
    if not (B210_FREQ_MIN <= a.freq <= B210_FREQ_MAX):
        raise HardwareError(f"Centre frequency {a.freq} outside the B210 range 70 MHz - 6 GHz")
    if not (isinstance(a.gain, (int, float)) and math.isfinite(a.gain) and 0 <= a.gain <= B210_RX_GAIN_MAX):
        raise HardwareError(f"RX gain must be 0..{B210_RX_GAIN_MAX} dB (got {a.gain})")
    if a.antenna not in B210_ANTENNAS:
        raise HardwareError(f"Antenna must be one of {B210_ANTENNAS} (got {a.antenna!r})")
    if int(a.samp_rate) != DEFAULT_RATE and not a.allow_rate_mismatch:
        raise HardwareError(f"Sample rate {a.samp_rate} != transmitter rate {DEFAULT_RATE}. The TX stream is "
                            "prepared for the transmitter rate (4 sps); a different RX rate cannot decode it.")
    if a.serial is not None and not (a.serial.isalnum() and 4 <= len(a.serial) <= 16):
        raise HardwareError(f"Serial {a.serial!r} looks invalid (use the value from uhd_find_devices)")
    n = resolve_samples(a)
    if n <= 0:
        raise HardwareError("Capture length must be positive")
    if n > a.max_samples and not a.allow_large:
        raise HardwareError(f"Capture of {n} samples ({n * 8 / 1e9:.2f} GB) exceeds the {a.max_samples} sample "
                            "safety limit; shorten it or add --allow-large")
    return n


def resolve_samples(a):
    if a.samples:
        return int(a.samples)
    if a.seconds:
        return int(round(a.seconds * a.samp_rate))
    if a.manifest:
        return int(math.ceil(2.1 * expected_samples_from_manifest(a.manifest))) + int(SETTLE_S * a.samp_rate)
    raise HardwareError("Give the capture length: --manifest FILE, --seconds N or --samples N")


def find_uhd_tool(name):
    p = shutil.which(name)
    if p:
        return p
    for base in (Path(sys.executable).parent, Path(sys.executable).parent / "Library" / "bin",
                 Path(sys.executable).parent / "Scripts"):
        for ext in ("", ".exe"):
            c = base / (name + ext)
            if c.is_file():
                return str(c)
    return None


def probe():
    tool = find_uhd_tool("uhd_find_devices")
    if not tool:
        raise HardwareError("uhd_find_devices not found. Activate radioconda or run it from "
                            r"C:\ProgramData\radioconda\Library\bin")
    try:
        out = subprocess.run([tool], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise HardwareError("uhd_find_devices timed out")
    print(out.stdout.strip() or "(no output)")
    if out.stderr.strip():
        print(out.stderr.strip())
    if "No UHD Devices Found" in out.stdout or "No UHD Devices Found" in out.stderr:
        raise HardwareError("No USRP found. Check USB 3.0 cable/port and the B210 driver.")
    return 0


def capture(a, gr_mods=None):
    """Bounded capture. gr_mods=(gr, blocks, uhd) may be injected (tests)."""
    n = validate_config(a)
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise HardwareError(f"{out} exists; use --overwrite or choose another --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    if gr_mods is None:
        try:
            from gnuradio import gr, blocks, uhd
        except ImportError as e:
            raise HardwareError(f"GNU Radio/UHD Python modules not importable ({e}). "
                                "Run with C:\\ProgramData\\radioconda\\python.exe")
    else:
        gr, blocks, uhd = gr_mods
    addr = f"serial={a.serial}" if a.serial else ""
    total = n + int(SETTLE_S * a.samp_rate)
    print("=" * 60)
    print("B210 RX CAPTURE (receive only; nothing is transmitted)")
    print(f"  device        : {addr or '(first USRP found)'}")
    print(f"  centre freq   : {a.freq / 1e9:.6f} GHz")
    print(f"  sample rate   : {a.samp_rate / 1e6} MS/s")
    print(f"  RX gain       : {a.gain} dB   antenna: {a.antenna}")
    print(f"  length        : {n} samples ({n / a.samp_rate:.2f} s, {n * 8 / 1e6:.1f} MB) + {SETTLE_S}s settle")
    print(f"  output        : {out}  (complex64)")
    print("=" * 60)
    try:
        tb = gr.top_block("ASDR Laptop2 RX capture")
        src = uhd.usrp_source(addr, uhd.stream_args(cpu_format="fc32", otw_format="sc16", args="", channels=[0]))
        src.set_samp_rate(a.samp_rate)
        src.set_center_freq(a.freq, 0)
        src.set_antenna(a.antenna, 0)
        src.set_gain(a.gain, 0)
    except Exception as e:      # UHD raises RuntimeError/LookupError/KeyError for missing devices
        raise HardwareError(f"USRP could not be opened/configured: {e}\n"
                            "  Check: uhd_find_devices shows the serial; USB 3.0 port; no other program is using the B210.")
    try:
        print("  actual rate   :", src.get_samp_rate(), "| freq:", src.get_center_freq(0),
              "| gain:", src.get_gain(0), "| antenna:", src.get_antenna(0))
        if abs(float(src.get_samp_rate()) - a.samp_rate) > 1.0 and not a.allow_rate_mismatch:
            raise HardwareError(f"USRP gave sample rate {src.get_samp_rate()} instead of {a.samp_rate}")
    except HardwareError:
        raise
    except Exception:
        pass
    skip = blocks.skiphead(gr.sizeof_gr_complex, int(SETTLE_S * a.samp_rate))
    head = blocks.head(gr.sizeof_gr_complex, n)
    # Write directly to the final capture path. Windows can deny os.replace()
    # while GNU Radio/UHD still holds the file handle open, even after sink.close().
    # The capture runs in a separate process; by the time the parent decoder reads
    # this file, the subprocess has fully exited and Windows has released handles.
    sink = blocks.file_sink(gr.sizeof_gr_complex, str(out), False)
    tb.connect(src, skip, head, sink)

    def stop(sig=None, frame=None):
        print("\nStopping capture...")
        tb.stop()
        tb.wait()
    signal.signal(signal.SIGINT, stop)
    limit = n / a.samp_rate + 30
    timer = threading.Timer(limit, lambda: (print("Capture watchdog timeout - stopping"), tb.stop()))
    timer.daemon = True
    timer.start()
    try:
        tb.run()
    except Exception as e:
        raise HardwareError(f"Capture failed while running: {e}")
    finally:
        timer.cancel()
        # Release the GNU Radio File Sink's Windows file handle before os.replace.
        # tb.run() finishes processing but does not guarantee that the sink's
        # underlying file handle has already been closed on Windows.
        sink.close()
    size = out.stat().st_size if out.exists() else 0
    got = size // 8
    if got < n:
        raise HardwareError(f"Capture incomplete: {got} of {n} samples written (USB overflow 'O' or early stop). "
                            f"Capture kept at {out}. Close other USB 3.0 devices and retry.")
    try:
        report_levels(out)
    except (OSError, PermissionError) as e:
        # Windows may keep the GNU Radio file handle locked until process exit.
        # The parent process reads the IQ file only after this process exits.
        print(f"  Signal-level report deferred until process exit: {e}")
    print(f"CAPTURE COMPLETE: {out} ({got} samples; no rename required)")
    return 0


def report_levels(path):
    import numpy as np
    x = np.memmap(path, dtype=np.complex64, mode="r")
    step = max(1, len(x) // 4_000_000)
    s = np.asarray(x[::step])
    rms = float(np.sqrt(np.mean(np.abs(s) ** 2)))
    peak = float(np.max(np.abs(s)))
    print(f"  signal level  : RMS {rms:.5f}, peak {peak:.4f} (full scale 1.0)")
    if peak > 0.9:
        print("  WARNING: peak near full scale -> ADC clipping. Lower RX gain or add attenuation.")
    elif rms < 2e-4:
        print("  WARNING: very low level -> probably no signal. Raise RX gain / check antenna & cable.")
    else:
        print("  level looks usable. Next: python laptop2_rx.py --iq <file> --manifest <...> --metadata <...>")


def build_parser():
    p = argparse.ArgumentParser(description="Laptop 2 B210 capture (receive only)")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--capture", action="store_true", help="start the bounded RX capture")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--serial", help="B210 serial from uhd_find_devices (omit = first device)")
    p.add_argument("--freq", type=float, default=DEFAULT_FREQ)
    p.add_argument("--samp-rate", type=float, default=DEFAULT_RATE)
    p.add_argument("--gain", type=float, default=DEFAULT_GAIN)
    p.add_argument("--antenna", default=DEFAULT_ANT)
    p.add_argument("--out", type=Path, default=HERE / "receiver_capture.c64")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--seconds", type=float)
    p.add_argument("--samples", type=int)
    p.add_argument("--max-samples", type=int, default=MAX_SAMPLES_DEFAULT)
    p.add_argument("--allow-large", action="store_true")
    p.add_argument("--allow-rate-mismatch", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv=None, gr_mods=None):
    p = build_parser()
    a = p.parse_args(argv)
    if not (a.probe or a.capture or a.check_only):
        p.print_help()
        print("\nNothing started (no --probe / --capture / --check-only).")
        return 0
    try:
        if a.probe:
            return probe()
        n = validate_config(a)
        if a.check_only:
            print(f"Configuration OK: {a.freq / 1e9} GHz, {a.samp_rate / 1e6} MS/s, gain {a.gain} dB, "
                  f"antenna {a.antenna}, serial {a.serial or '(first device)'}, {n} samples "
                  f"({n * 8 / 1e6:.1f} MB). No hardware was touched.")
            return 0
        return capture(a, gr_mods)
    except HardwareError as e:
        print("CAPTURE STOPPED:", e)
        return 3


if __name__ == "__main__":
    sys.exit(main())
