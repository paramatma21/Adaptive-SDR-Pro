#!/usr/bin/env python3
"""Laptop 2: receive an image / audio / video file (BPSK, QPSK, 16-QAM or 64-QAM; the modulation is detected automatically).

No file, manifest or reference waveform is needed here.  Each capture is decoded from RF alone:
pilot -> in-band metadata (name, size, SHA-256, modulation) -> CRC-verified packets (kept in a
persistent cache) -> explicit feedback report sent back to Laptop 1 on the reverse frequency.
The file is written ONLY when every packet is present and the SHA-256 matches.

  python asdr_mm_rx.py                         (live: capture, decode, feedback, repeat)
  python asdr_mm_rx.py --rx capture.c64        (offline decode of one capture, no RF)
  python asdr_mm_rx.py --no-feedback           (receive only; Laptop 1 must run open loop)

Feedback reliability (PART 8): the report of the newest decoded frame is sent as one burst.  If the next capture
contains NO newer frame (Laptop 1 is listening, not transmitting) the SAME report is repeated, so Laptop 1 hears it
even when the first burst fell inside its own transmit window.  After the exact SHA-256 is verified this laptop keeps
repeating the confirmation for --linger-seconds (the file is already saved; Ctrl+C is safe) so a missed
confirmation cannot leave Laptop 1 transmitting for ever.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import asdr_mm_link as link
import asdr_rate
import asdr_mm_protocol as P

HERE = Path(__file__).resolve().parent

# Measurement log (one reusable CSV, one row per capture) and the single most recent failed capture.
LOG_FILE = HERE / "asdr_mm_rx_log.csv"
FAIL_FILE = HERE / "rx_capture_last_fail.c64"
LOG_FIELDS = (["time", "source", "capture", "samples", "frame_found", "kind", "mod", "tx_seq",
               "snr_db", "cfo_hz", "peak", "clip", "acq_path"]
              + [f"{k}_{m}" for m in P.MODS for k in ("snd_ok", "snd_n", "evm_snr_db")]
              + ["data_ok", "data_slots", "have", "total", "sha_ok", "done", "fb_rc", "kept_failed"])


def summarize(rep):
    q = rep.get("quality", {})
    if rep.get("snr_valid", True):
        snr_txt = f"pilot Es/N0 {rep['snr_db']} dB"
    else:
        snr_txt = "pilot Es/N0 UNAVAILABLE"
    extra = ""
    if rep.get("rms_dbfs") is not None:
        extra = f" | level {rep['rms_dbfs']} dBFS rms, clipped {100 * rep.get('clip_frac', 0):.4f} %"
    print(f"  {snr_txt} | CFO {rep['cfo_hz']} Hz | peak {rep['peak']}{extra}"
          + (" CLIPPING - lower RX gain" if rep["clip"] else "")
          + f" | packets {rep['have']}/{rep['total']}")
    parts = []
    for m, v in q.items():
        if m not in ("BPSK", "QPSK", "16QAM"):
            continue
        e = v.get("evm_known_snr_db", v.get("evm_snr_db"))
        parts.append(f"{m} {v['ok']}/{v['n']} (detected {v.get('det', '?')}, EVM-SNR "
                     + (f"{e} dB" if e is not None else "n/a") + ")")
    print("  sounding CRC pass: " + ", ".join(parts))
    missing_mods = [m for m in ("BPSK", "QPSK", "16QAM") if m not in q]
    if missing_mods:
        print("  sounding NOT measured for: " + ", ".join(missing_mods))
    d = rep.get("data") or {}
    if d.get("slots"):
        print(f"  data frame {d['mod']}: {d['ok']}/{d['slots']} packet slots passed CRC")


def capture_failed(rep):
    """A capture counts as failed if no frame was found or not every data slot passed CRC."""
    if rep is None:
        return True
    # A valid no-payload channel sounding frame is not a failed file frame.
    if rep.get("probe") or rep.get("done"):
        return False
    d = rep.get("data") or {}
    return not d.get("slots") or d.get("ok", 0) < d["slots"]


def record_capture(source, n, rx, rep, lines, cap_path=None, fb_rc=""):
    """Append one row to the CSV log; keep this capture as the latest failed one if it failed.
    Never raises: logging problems must not stop reception."""
    kept = 0
    if cap_path is not None and capture_failed(rep):
        try:
            shutil.copyfile(cap_path, FAIL_FILE)
            kept = 1
            print(f"  failed capture kept (latest only): {FAIL_FILE.name}", flush=True)
        except OSError as exc:
            print(f"  (could not keep failed capture: {exc})", flush=True)
    try:
        acq = sorted({m for ln in lines for m in re.findall(r"pilot acquired via ([\w-]+):", ln)})
        if rep is not None:
            peak = rep["peak"]
        else:
            step = max(1, len(rx) // 2_000_000)
            peak = round(float(np.max(np.abs(np.asarray(rx[::step])))), 3) if len(rx) else 0.0
        row = {k: "" for k in LOG_FIELDS}
        row.update(time=datetime.now().isoformat(timespec="seconds"), source=source, capture=n,
                   samples=len(rx), frame_found=int(rep is not None), peak=peak,
                   acq_path="|".join(acq), fb_rc=fb_rc, kept_failed=kept)
        if rep is not None:
            d = rep.get("data") or {}
            row.update(kind=rep.get("kind", ""), mod=d.get("mod", ""), tx_seq=rep["frame_seq"],
                       snr_db=rep["snr_db"], cfo_hz=rep["cfo_hz"], clip=int(bool(rep["clip"])),
                       data_ok=d.get("ok", ""), data_slots=d.get("slots", ""), have=rep["have"],
                       total=rep["total"], sha_ok=int(bool(rep["sha_ok"])), done=int(bool(rep["done"])))
            for m, v in (rep.get("quality") or {}).items():
                row[f"snd_ok_{m}"], row[f"snd_n_{m}"] = v["ok"], v["n"]
                row[f"evm_snr_db_{m}"] = "" if v["evm_snr_db"] is None else v["evm_snr_db"]
        new = not LOG_FILE.is_file() or LOG_FILE.stat().st_size == 0
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    except (OSError, KeyError, ValueError) as exc:
        print(f"  (measurement log not written: {exc})", flush=True)


def open_file(path: Path):
    if sys.platform == "win32":
        try:
            os.startfile(str(path))
        except OSError as exc:
            print("Saved; automatic open failed:", exc)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rx", type=Path, help="decode an existing complex64 capture (no RF)")
    p.add_argument("--serial", default="36C3FE5")
    p.add_argument("--gain", type=float, default=40.0)
    p.add_argument("--antenna", default="RX2")
    p.add_argument("--freq", type=float, default=2.45e9)
    p.add_argument("--fb-freq", type=float, default=2.46e9, help="reverse (feedback) frequency")
    p.add_argument("--fb-gain", type=float, default=40.0, help="feedback TX gain (TX/RX port); matches previously tested reverse link")
    cap_s, fb_s, _ = asdr_rate.timing()
    p.add_argument("--capture-seconds", type=float, default=cap_s, help="MUST equal Laptop 1 --capture-seconds")
    p.add_argument("--fb-seconds", type=float, default=fb_s, help="MUST equal Laptop 1 --fb-seconds")
    p.add_argument("--done-seconds", type=float, default=15.0, help="final confirmation burst length")
    p.add_argument("--max-captures", type=int, default=200)
    p.add_argument("--no-feedback", action="store_true")
    p.add_argument("--yes", action="store_true", help="skip the TRANSMIT confirmation for feedback RF")
    p.add_argument("--resend-max", type=int, default=6,
                   help="repeat the last report up to this many times while no newer frame is seen")
    p.add_argument("--linger-seconds", type=float, default=170.0,
                   help="after the exact SHA-256 is verified keep repeating the confirmation this long (0 = exit at once)")
    p.add_argument("--fresh", action="store_true", help="ignore previous cached packets (for fresh RF proof)")
    p.add_argument("--out-dir", type=Path, default=HERE / "received")
    a = p.parse_args(argv)
    print("[PHY] waveform={} fec={} encryption={}".format(*link.phy2.profile(), "on" if link.secure.key() else "off"), flush=True)
    sess = link.RxSession(a.out_dir, rx_gain_db=a.gain, fresh=a.fresh)
    import asdr_identity; sess.dev = asdr_identity.local(a.serial)

    if a.rx:
        rx = np.fromfile(a.rx, dtype=np.complex64)
        lines = []

        def lg(msg):
            print(msg)
            lines.append(str(msg))
        rep = sess.process_capture(rx, log=lg)
        record_capture("offline", 0, rx, rep, lines)
        if rep is None:
            print("NO VALID FRAME: pilot/metadata not found in this capture.")
            return 2
        summarize(rep)
        if rep["done"]:
            print(f"SUCCESS: exact SHA-256 verified -> {sess.saved}")
            return 0
        print(f"INCOMPLETE: {len(rep['missing'])} chars of missing ranges: {rep['missing']}")
        return 2

    import asdr_mm_radio as radio
    if not a.no_feedback and not a.yes:
        print(f"This laptop will transmit SMALL feedback bursts on {a.fb_freq/1e9:.4f} GHz "
              f"(B210 {a.serial}, TX/RX port, gain {a.fb_gain} dB).")
        if input("Type TRANSMIT to allow feedback RF (anything else aborts): ").strip() != "TRANSMIT":
            raise SystemExit("Aborted. No RF was emitted.")
    tmp_fb = Path(tempfile.gettempdir()) / "asdr_mm_fb_frame.c64"
    cap = HERE / "rx_capture.c64"

    def send_feedback(rep, why):
        """One feedback burst for `rep`.  Returns the burst exit code (0 = sent)."""
        w, _, _ = link.tx_waveform(P.build_feedback_frame(rep))
        w.tofile(tmp_fb)
        secs = a.done_seconds if rep["done"] else a.fb_seconds
        print(f"  sending {why} feedback #{rep['seq']} for {secs:.0f} s on {a.fb_freq/1e9:.4f} GHz", flush=True)
        try:
            rc = radio.run_burst(tmp_fb, secs, a.serial, a.fb_freq, a.fb_gain)
        except OSError as exc:
            print(f"  could not start the feedback burst: {exc}", flush=True)
            rc = -1
        if rc != 0:
            print(f"  FEEDBACK TX FAILED (burst exit code {rc}): Laptop 1 will not receive "
                  f"report #{rep['seq']}. Check the B210 TX/RX port, antenna and the messages above.", flush=True)
            if rep["done"]:
                print("  The file is saved here, but Laptop 1 was NOT told it is complete; "
                      "stop Laptop 1 manually.", flush=True)
        return rc

    last_rep = None        # newest report already sent; repeated while nothing newer arrives
    resends = 0
    done_at = None         # time.monotonic() of the latest confirmation of the exact file
    try:
        for n in range(1, a.max_captures + 1):
            if done_at is not None and time.monotonic() - done_at > a.linger_seconds:
                break
            print(f"\nCAPTURE {n}: listening {a.capture_seconds:.0f} s at {a.freq/1e9:.4f} GHz ...", flush=True)
            try:
                radio.capture(a.capture_seconds, a.serial, a.freq, a.gain, a.antenna, cap)
            except (RuntimeError, FileNotFoundError) as exc:
                print("STOP:", exc)
                return 1 if done_at is None else 0
            lines = []

            def lg(msg):
                print(msg)
                lines.append(str(msg))
            rx = radio.load_capture(cap)
            t_dec = time.monotonic()
            rep = sess.process_capture(rx, log=lg)
            print(f"[TIME] decode {time.monotonic() - t_dec:.2f} s", flush=True)
            if rep is not None and os.environ.get("ASDR_DATASET"):
                from ext import rfdata
                rfdata.record(os.environ["ASDR_DATASET"], rep, side="rx", run=rep.get("sess"),
                              rate=P.RATE, gain=a.gain, freq=a.freq)
            if rep is None:
                record_capture("live", n, rx, rep, lines, cap)
                print("  no valid frame in this capture (is Laptop 1 transmitting?)", flush=True)
                # Laptop 1 is silent now (listening for our report): repeat the report it may have missed.
                if not a.no_feedback and last_rep is not None and (last_rep["done"] or resends < a.resend_max):
                    resends += 1
                    send_feedback(last_rep, f"repeated ({resends})")
                continue
            resends = 0
            if not rep["done"]:
                done_at = None          # a new transfer started: do not let the old linger timer end it
            if rep.get("probe"):
                print("CHANNEL SOUNDING RECEIVED: measured BPSK/QPSK/16QAM; "
                      "no image/audio/video payload has arrived yet", flush=True)
            summarize(rep)
            fb_rc = ""
            if not a.no_feedback:
                fb_rc = send_feedback(rep, "new")
                last_rep = rep
            record_capture("live", n, rx, rep, lines, cap, fb_rc)
            if rep["done"]:
                if done_at is None:
                    print(f"\nSUCCESS: EXACT FILE RECOVERED, SHA-256 verified -> {sess.saved}")
                    open_file(sess.saved)
                    if not a.no_feedback and a.linger_seconds > 0:
                        print(f"  Staying up {a.linger_seconds:.0f} s to repeat the confirmation until Laptop 1 "
                              f"stops transmitting (the file is already saved; Ctrl+C is safe).", flush=True)
                done_at = time.monotonic()
                if a.no_feedback or a.linger_seconds <= 0:
                    return 0
    except KeyboardInterrupt:
        if sess.done:
            print(f"\nInterrupted. The verified file is saved: {sess.saved}")
            return 0
        print("\nInterrupted before a complete verified file was received.")
        return 130
    if sess.done:
        print(f"\nSUCCESS (confirmed earlier): exact SHA-256 verified file saved -> {sess.saved}")
        return 0
    print("STOPPED: max captures reached without a complete verified file.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
