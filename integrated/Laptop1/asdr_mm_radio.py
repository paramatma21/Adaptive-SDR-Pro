#!/usr/bin/env python3
"""B210 radio glue for the multimedia system.  Reuses the ORIGINAL working scripts:

  * adaptive_sdr_receiver_live.py  -> every capture (run as a subprocess, exactly as the BPSK scripts do)
  * adaptive_sdr_transmitter_live.py -> make_usrp_sink(): the same UHD sink configuration

A transmit "burst" repeats an already pulse-shaped complex64 file for N seconds, then releases the
B210 so the same device can listen (turn-taking link; each laptop's B210 is used for one thing at a time).

CLI (used internally as a subprocess so UHD is fully released after every burst):
  python asdr_mm_radio.py burst --iq FILE --seconds S --serial SER --freq F --gain G
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def capture(seconds: float, serial: str, freq: float, gain: float, antenna: str, out: Path) -> Path:
    """Bounded RX capture via the original receiver script.  Returns the capture path."""
    rx = HERE / "asdr_mm_capture_direct.py"
    if not rx.is_file():
        raise FileNotFoundError("asdr_mm_capture_direct.py (Windows-safe capture) must be next to this script")
    cmd = [sys.executable, str(rx), "--capture", "--serial", serial, "--freq", str(freq),
           "--gain", str(gain), "--antenna", antenna, "--seconds", str(seconds),
           "--out", str(out), "--overwrite"]
    if subprocess.call(cmd, cwd=str(HERE)) != 0:
        raise RuntimeError("B210 capture failed (see messages above)")
    return Path(out)


def load_capture(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.complex64)


def run_burst(iq_file: Path, seconds: float, serial: str, freq: float, gain: float) -> int:
    cmd = [sys.executable, str(Path(__file__).resolve()), "burst", "--iq", str(iq_file),
           "--seconds", str(seconds), "--serial", serial, "--freq", str(freq), "--gain", str(gain)]
    return subprocess.call(cmd, cwd=str(HERE))


def _burst(a) -> int:
    sys.path.insert(0, str(HERE))
    import adaptive_sdr_transmitter_live as live   # original; imports GNU Radio only when used
    from gnuradio import gr, blocks
    ns = argparse.Namespace(serial=a.serial, device_args="", samp_rate=__import__("asdr_rate").sample_rate(), freq=a.freq,
                            gain=a.gain, allow_high_gain=a.allow_high_gain)
    live.validate_rf_args(ns)
    iq = Path(a.iq)
    if not iq.is_file() or iq.stat().st_size % 8:
        print("TX burst: invalid IQ file")
        return 2
    tb = gr.top_block("ASDR multimedia TX burst")
    src = blocks.file_source(gr.sizeof_gr_complex, str(iq), True)
    tb.connect(src, live.make_usrp_sink(ns))
    tb.start()
    try:
        time.sleep(a.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        tb.stop()
        tb.wait()
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="ASDR B210 radio helper")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("burst")
    b.add_argument("--iq", required=True)
    b.add_argument("--seconds", type=float, required=True)
    b.add_argument("--serial", required=True)
    b.add_argument("--freq", type=float, default=2.45e9)
    b.add_argument("--gain", type=float, default=50.0)
    b.add_argument("--allow-high-gain", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "burst":
        return _burst(a)
    return 1


if __name__ == "__main__":
    sys.exit(main())
