"""Pilot-based SNR estimator -> channel_feedback.json   (runs on the RECEIVER side)

Reference = the shared PRBS15 BPSK pilot (pilot_spec.py), the SAME pilot that
adaptive_sdr_transmitter.py puts at the start of every stream.  (The old
alternating +1,-1 reference did not match any transmitter and is removed.)

Input : rx_pilots.bin  - complex64, ONE sample per pilot symbol, already
        symbol-aligned (and CFO-corrected) so sample 0 = pilot symbol 0.
        1000..10000 samples.

--source states where the samples came from and sets the label the
transmitter checks:
    usrp       -> measurement_source "usrp_receiver_pilots"  (real receiver capture)
    simulated  -> measurement_source "simulated_awgn_pilots" (transmitter REFUSES
                  this as real feedback)
The estimator cannot prove where a file came from; the label is the operator's
declaration, so only use --source usrp on genuine receiver captures.

Usage:
  python estimate_gnuradio_snr.py --source usrp
  python estimate_gnuradio_snr.py --source simulated --rx rx_pilots.bin
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import pilot_spec as spec  # noqa: E402

MIN_SAMPLES = 1000
MAX_SAMPLES = spec.PILOT_SYMBOLS
MIN_PILOT_CORRELATION = 0.05     # |<tx,rx>|^2/(|tx|^2|rx|^2); noise-only ~ 1/N
LABELS = {"usrp": "usrp_receiver_pilots", "simulated": "simulated_awgn_pilots"}


def estimate(rx):
    """Return (snr_db, noise_power, signal_power, gain, correlation)."""
    n = len(rx)
    if n < MIN_SAMPLES:
        raise ValueError("Insufficient received pilot samples.")
    if n > MAX_SAMPLES:
        raise ValueError(f"Received pilot file exceeds {MAX_SAMPLES} samples.")
    if not np.all(np.isfinite(rx)):
        raise ValueError("Received samples contain invalid values.")
    tx = spec.pilot_symbols(n).astype(np.complex128)
    rx = rx.astype(np.complex128)
    gain = np.vdot(tx, rx) / np.vdot(tx, tx)
    corr = float(abs(np.vdot(tx, rx)) ** 2 /
                 (np.vdot(tx, tx).real * max(np.vdot(rx, rx).real, 1e-30)))
    if corr < MIN_PILOT_CORRELATION:
        raise ValueError(
            f"Received samples do not correlate with the shared pilot "
            f"({spec.PILOT_ID}); correlation {corr:.4f}. Wrong pilot, wrong "
            "alignment or no signal - SNR would be meaningless.")
    signal = gain * tx
    residual = rx - signal
    sp = float(np.mean(np.abs(signal) ** 2))
    npow = float(np.mean(np.abs(residual) ** 2))
    if sp <= 0 or npow <= 0:
        raise ValueError("Invalid signal or noise power.")
    snr = float(10 * np.log10(sp / npow))
    if not np.isfinite(snr):
        raise ValueError("Invalid SNR estimate.")
    return snr, npow, sp, gain, corr


def estimate_snr(rx_file, out_file, source):
    rx_file = Path(rx_file)
    if not rx_file.is_file():
        raise FileNotFoundError(f"Received pilot file not found: {rx_file}")
    rx = np.fromfile(rx_file, dtype=np.complex64)
    snr, npow, sp, gain, corr = estimate(rx)
    feedback = {
        "estimated_snr_db": snr,
        "estimated_noise_power": npow,
        "estimated_signal_power": sp,
        "pilot_samples": int(len(rx)),
        "pilot_id": spec.PILOT_ID,
        "pilot_correlation": corr,
        "measurement_time_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_source": LABELS[source],
    }
    tmp = Path(str(out_file) + ".tmp")
    tmp.write_text(json.dumps(feedback, indent=4), encoding="utf-8")
    os.replace(tmp, out_file)
    print("=" * 55)
    print("PILOT SNR ESTIMATION  (source: %s)" % source)
    print("=" * 55)
    print("Pilot:", spec.PILOT_ID, "| samples:", len(rx), "| correlation: %.4f" % corr)
    print("Estimated channel gain:", gain)
    print("Estimated signal power:", sp)
    print("Estimated noise power:", npow)
    print("Estimated SNR:", round(snr, 2), "dB")
    print("Label written:", LABELS[source])
    print("Feedback saved:", out_file)
    return feedback


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=sorted(LABELS), required=True)
    p.add_argument("--rx", type=Path, default=BASE / "rx_pilots.bin")
    p.add_argument("--out", type=Path, default=BASE / "channel_feedback.json")
    a = p.parse_args(argv)
    try:
        estimate_snr(a.rx, a.out, a.source)
    except (FileNotFoundError, ValueError) as error:
        print("ESTIMATION FAILED:", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
