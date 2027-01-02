#!/usr/bin/env python3
"""Laptop 1: transmit an image / audio / video file with BPSK / QPSK / 16-QAM / 64-QAM (fixed or AI-selected).

Nothing is copied to Laptop 2.  The file name, size, SHA-256, packet count and the modulation of
every frame travel in-band; Laptop 2 answers with an explicit feedback report on a second
frequency (default 2.46 GHz).  The AI controller turns that report into the next modulation and
the receiver's missing-packet list into the next (repair) frame.

  python asdr_mm_tx.py                                   (file picker, AI modulation, feedback)
  python asdr_mm_tx.py --file clip.mp4 --yes
  python asdr_mm_tx.py --file photo.jpg --mod QPSK --no-feedback --duration 120   (open loop)
  python asdr_mm_tx.py --file photo.jpg --dry-run        (builds frames, NO RF)
  python asdr_mm_tx.py --file photo.jpg --mod 64QAM --no-feedback --duration 120   (fixed 64-QAM, open loop)
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import asdr_mm_ai as ai
import asdr_mm_link as link
import asdr_mm_modem as modem
import asdr_mm_protocol as P

HERE = Path(__file__).resolve().parent


def pick_file() -> Path:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    exts = " ".join("*" + e for v in P.EXTENSIONS.values() for e in v)
    path = filedialog.askopenfilename(title="Select the image / audio / video to send wirelessly",
                                      filetypes=[("Media", exts), ("All files", "*.*")])
    root.destroy()
    if not path:
        raise SystemExit("Selection cancelled. No RF transmitted.")
    return Path(path)


def confirm(args, what: str):
    print("=" * 64)
    print(what)
    print(f"  TX B210 {args.serial} | {args.freq/1e9:.4f} GHz | gain {args.gain} dB | 1 MS/s")
    if not args.no_feedback:
        print(f"  Feedback listen: RX2 | {args.fb_freq/1e9:.4f} GHz | gain {args.fb_rx_gain} dB")
    print("=" * 64)
    if not args.yes and input("Type TRANSMIT to start RF (anything else aborts): ").strip() != "TRANSMIT":
        raise SystemExit("Aborted. No RF was emitted.")


def log_decision(path: Path, tx, f):
    """Append one row per round (modulation, reason, predicted reliability, last measured SNR) for later analysis."""
    import csv
    rep = tx.last_report or {}
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "round": tx.round, "modulation": f["mod"],
           "reason": f["details"].get("reason"), "ai_used": f["details"].get("ai", False),
           "no_reliable_predicted": f["details"].get("no_reliable", False), "report_snr_db": rep.get("snr_db"),
           **{f"p_{m}": round(v, 4) for m, v in (f["details"].get("p") or {}).items()}}
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["time", "round", "modulation", "reason", "ai_used", "no_reliable_predicted",
                                           "report_snr_db"] + [f"p_{m}" for m in P.MODS])
        if new:
            w.writeheader()
        w.writerow(row)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", type=Path)
    p.add_argument("--mod", default="auto", help="auto (AI) | BPSK | QPSK | 16QAM | 64QAM")
    p.add_argument("--serial", default="36C3FB3")
    p.add_argument("--gain", type=float, default=50.0)
    p.add_argument("--freq", type=float, default=2.45e9)
    p.add_argument("--fb-freq", type=float, default=2.46e9, help="reverse (feedback) frequency")
    p.add_argument("--fb-rx-gain", type=float, default=40.0)
    p.add_argument("--fb-antenna", default="RX2")
    p.add_argument("--frame-seconds", type=float, default=10.0, help="max air time of one frame")
    p.add_argument("--capture-seconds", type=float, default=24.0, help="MUST equal Laptop 2 --capture-seconds")
    p.add_argument("--fb-seconds", type=float, default=12.0, help="MUST equal Laptop 2 --fb-seconds")
    p.add_argument("--listen-seconds", type=float, default=5.0, help="one listen chunk")
    p.add_argument("--listen-timeout", type=float, default=90.0)
    p.add_argument("--max-rounds", type=int, default=60)
    p.add_argument("--scale", type=float, default=1.0, help="output level vs original BPSK chain")
    p.add_argument("--ai-model", type=Path, default=None, help="trained model json (default: asdr_ai_model.json)")
    p.add_argument("--max-step-up", type=int, default=ai.MAX_STEP_UP, help="AI: max modulation steps up per round")
    p.add_argument("--no-feedback", action="store_true", help="open loop: fixed --mod, no reverse link")
    p.add_argument("--duration", type=float, default=120.0, help="open-loop transmit seconds")
    p.add_argument("--dry-run", action="store_true", help="build frames only, NO RF")
    p.add_argument("--yes", action="store_true", help="skip the TRANSMIT confirmation")
    p.add_argument("--work-dir", type=Path, default=HERE / "tx_work")
    a = p.parse_args(argv)

    path = (a.file or pick_file()).expanduser().resolve()
    if not path.is_file():
        p.error(f"file not found: {path}")
    data = path.read_bytes()
    mode = "auto" if a.mod.lower() == "auto" else P.normalize_mod(a.mod)
    if a.no_feedback and mode == "auto":
        p.error("--no-feedback needs a fixed --mod (BPSK, QPSK, 16QAM or 64QAM)")
    a.work_dir.mkdir(parents=True, exist_ok=True)
    controller = None
    if mode == "auto":
        controller = ai.ModController(a.ai_model, state_path=a.work_dir / "ai_state.json", max_step_up=a.max_step_up)
        print(controller.describe())
    try:
        tx = link.TxSession(path.name, data, mode, controller, a.frame_seconds)
    except ValueError as exc:
        print("STOP:", exc)
        return 1
    print(f"FILE {path.name} | {len(data):,} bytes | {tx.n} packets | SHA-256 {tx.sha}")
    print("Metadata, SHA-256 and modulation are sent over RF. NOTHING is copied to Laptop 2.")

    if a.dry_run:
        f = tx.next_frame()
        w, peak, rms = link.tx_waveform(f["symbols"], a.scale)
        out = a.work_dir / "dryrun_frame.c64"
        w.tofile(out)
        print(f"DRY RUN: mod {f['mod']} ({f['details'].get('reason')}), {len(f['ids'])} data packets, "
              f"{len(f['symbols'])} symbols = {len(w)/P.RATE:.2f} s, RMS {rms:.4f}, peak {peak:.3f}")
        print(f"Written {out}. NO RF was transmitted.")
        return 0

    import asdr_mm_radio as radio
    tmp = Path(tempfile.gettempdir()) / "asdr_mm_tx_frame.c64"
    burst_s = a.capture_seconds + a.fb_seconds + 4.0

    if a.no_feedback:
        confirm(a, f"OPEN-LOOP TRANSMISSION of {path.name} in {mode} for {a.duration:.0f} s")
        ids = list(range(tx.n))
        info = P.make_info(tx.name, tx.data, mode, ids, 0, 0)
        w, peak, rms = link.tx_waveform(P.build_frame(info, ids, tx.data), a.scale)
        w.tofile(tmp)
        print(f"Frame {len(w)/P.RATE:.1f} s, repeating for {a.duration:.0f} s ...")
        return radio.run_burst(tmp, a.duration, a.serial, a.freq, a.gain)

    confirm(a, f"CLOSED-LOOP TRANSMISSION of {path.name} (AI modulation: {mode == 'auto'})")
    t0 = time.time()
    while not tx.done and tx.round < a.max_rounds:
        f = tx.next_frame()
        w, peak, rms = link.tx_waveform(f["symbols"], a.scale)
        w.tofile(tmp)
        pr = f["details"].get("p") or {}
        log_decision(a.work_dir / "ai_decisions.csv", tx, f)
        print(f"\nROUND {tx.round}: {f['mod']} ({f['details'].get('reason')}), {len(f['ids'])} packets, "
              f"{tx.n - len(tx.missing)}/{tx.n} confirmed so far | frame {len(w)/P.RATE:.1f} s | "
              f"peak {peak:.2f}" + (" | P(ok) " + ", ".join(f"{k} {v:.2f}" for k, v in pr.items()) if pr else ""),
              flush=True)
        if radio.run_burst(tmp, burst_s, a.serial, a.freq, a.gain) != 0:
            print("STOP: transmit burst failed")
            return 1
        deadline = time.time() + a.listen_timeout
        got = False
        while time.time() < deadline and not got:
            cap = a.work_dir / "fb_listen.c64"
            try:
                radio.capture(a.listen_seconds, a.serial, a.fb_freq, a.fb_rx_gain, a.fb_antenna, cap)
            except (RuntimeError, FileNotFoundError) as exc:
                print("STOP:", exc)
                return 1
            rep = modem.decode_feedback(radio.load_capture(cap))
            if rep is not None and tx.on_report(rep):
                got = True
                q = rep.get("quality", {})
                print(f"FEEDBACK #{rep['seq']}: SNR {rep['snr_db']} dB, CFO {rep['cfo_hz']} Hz, "
                      f"{rep['have']}/{rep['total']} packets, sounding pass "
                      + ", ".join(f"{m} {q[m]['ok']}/{q[m]['n']}" for m in q), flush=True)
        if not got:
            tx.on_timeout()
            print(f"No feedback received ({tx.timeouts}); stepping down and repeating.", flush=True)
    if tx.done:
        print(f"\nSUCCESS: Laptop 2 confirmed exact SHA-256 in {tx.round} rounds, {time.time()-t0:.0f} s.")
        return 0
    print(f"\nSTOPPED after {tx.round} rounds; {len(tx.missing)} packets unconfirmed.")
    return 2


if __name__ == "__main__":
    sys.exit(main())