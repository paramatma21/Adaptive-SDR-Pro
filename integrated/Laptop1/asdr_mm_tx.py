#!/usr/bin/env python3
"""Laptop 1: transmit an image / audio / video file with BPSK / QPSK / 16-QAM (fixed or AI-selected).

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
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import asdr_mm_ai as ai
import asdr_mm_link as link
import asdr_mm_modem as modem
import asdr_mm_protocol as P
import asdr_rate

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
    print(f"  TX B210 {args.serial} | {args.freq/1e9:.4f} GHz | gain {args.gain} dB | {P.RATE/1e6:g} MS/s")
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


def dataset_record(a, tx, rep):
    """Opt-in logging of measured feedback for retraining (set ASDR_DATASET to a .jsonl path)."""
    path = os.environ.get("ASDR_DATASET")
    if not path or rep is None:
        return
    try:
        from ext import rfdata
        rfdata.record(path, rep, run=tx.first_seq, sent_seq=tx.sent_seq, freq=a.freq, gain=a.gain,
                      rate=P.RATE, mod=tx.last_mod)
    except ImportError as exc:
        print(f"[DATASET] unavailable: {exc}", flush=True)


def log_listen(path, rnd, x, rep):
    """One line per feedback listen chunk (console + CSV): shows whether anything arrived on the reverse link."""
    try:
        x = np.asarray(x)
        rms = float(np.sqrt(np.mean(np.abs(x) ** 2))) if len(x) else 0.0
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        got = f"report #{rep['seq']}" if rep is not None else "none"
        print(f"  listen (round {rnd}): RMS {rms:.5f} peak {peak:.4f} -> feedback {got}", flush=True)
        new = not Path(path).exists()
        with Path(path).open("a", encoding="utf-8", newline="") as fh:
            if new:
                fh.write("time,round,rms,peak,report_seq\n")
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{rnd},{rms:.6f},{peak:.5f},"
                     f"{'' if rep is None else rep['seq']}\n")
    except OSError:
        pass


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", type=Path)
    p.add_argument("--mod", default="auto", help="auto (AI) | BPSK | QPSK | 16QAM")
    p.add_argument("--serial", default="36C3FB3")
    p.add_argument("--gain", type=float, default=50.0)
    p.add_argument("--freq", type=float, default=2.45e9)
    p.add_argument("--fb-freq", type=float, default=2.46e9, help="reverse (feedback) frequency")
    p.add_argument("--fb-rx-gain", type=float, default=40.0)
    p.add_argument("--fb-antenna", default="RX2")
    p.add_argument("--frame-seconds", type=float, default=10.0, help="max air time of one frame")
    p.add_argument("--capture-seconds", type=float, default=asdr_rate.timing()[0], help="MUST equal Laptop 2 --capture-seconds")
    p.add_argument("--fb-seconds", type=float, default=asdr_rate.timing()[1], help="MUST equal Laptop 2 --fb-seconds")
    p.add_argument("--listen-seconds", type=float, default=asdr_rate.timing()[2], help="one listen chunk")
    p.add_argument("--listen-timeout", type=float, default=asdr_rate.listen_timeout())
    p.add_argument("--max-rounds", type=int, default=60)
    p.add_argument("--scale", type=float, default=1.0, help="output level vs original BPSK chain")
    p.add_argument("--ai-model", type=Path, default=None, help="trained model json (default: asdr_ai_model.json)")
    p.add_argument("--max-step-up", type=int, default=ai.MAX_STEP_UP, help="AI: max modulation steps up per round")
    p.add_argument("--ai-enable", default=None,
                   help='AI: modulations it may choose, a prefix of BPSK,QPSK,16QAM, e.g. "BPSK,QPSK,16QAM" '
                        "(default: BPSK,QPSK, or env ASDR_AI_ENABLE_MODS)")
    p.add_argument("--no-feedback", action="store_true", help="open loop: fixed --mod, no reverse link")
    p.add_argument("--duration", type=float, default=120.0, help="open-loop transmit seconds")
    p.add_argument("--dry-run", action="store_true", help="build frames only, NO RF")
    p.add_argument("--yes", action="store_true", help="skip the TRANSMIT confirmation")
    p.add_argument("--work-dir", type=Path, default=HERE / "tx_work")
    a = p.parse_args(argv)
    a.ai_enable = a.ai_enable or "BPSK,QPSK,16QAM"
    if "64" in a.mod or "64" in str(getattr(a, "ai_enable", "")):
        p.error("64-QAM is disabled; use BPSK, QPSK or 16QAM")

    path = (a.file or pick_file()).expanduser().resolve()
    if not path.is_file():
        p.error(f"file not found: {path}")
    data = path.read_bytes()
    print("[PHY] waveform={} fec={} encryption={}".format(*link.phy2.profile(), "on" if link.secure.key() else "off"), flush=True)
    mode = "auto" if a.mod.lower() == "auto" else P.normalize_mod(a.mod)
    if a.no_feedback and mode == "auto":
        p.error("--no-feedback needs a fixed modulation; AI requires RF feedback")
    a.work_dir.mkdir(parents=True, exist_ok=True)
    controller = None
    if mode == "auto":
        controller = ai.ModController(a.ai_model, state_path=a.work_dir / "ai_state.json", max_step_up=a.max_step_up,
                                       enabled_mods=a.ai_enable)
        print(controller.describe())
    try:
        tx = link.TxSession(path.name, data, mode, controller, a.frame_seconds)
        import asdr_identity; tx.dev = asdr_identity.local(a.serial)
    except ValueError as exc:
        print("STOP:", exc)
        return 1
    print(f"FILE {path.name} | {len(data):,} bytes | {tx.n} packets | SHA-256 {tx.sha}")
    # For files larger than the original limit, allocate enough rounds to send all
    # 1024-byte packets even in BPSK, plus a retransmission margin.  A user-provided
    # --max-rounds value other than the default is respected.
    if len(data) > 1_500_000 and a.max_rounds == 60 and not a.no_feedback:
        rounds_one_pass = (tx.n + tx._slots_for('BPSK') - 1) // tx._slots_for('BPSK')
        a.max_rounds = max(a.max_rounds, 3 * rounds_one_pass)
        print(f"Large-file mode: 1024-byte packetization, up to {a.max_rounds} "
              "rounds including repairs; transfer time depends on channel quality.")
    print("Metadata, SHA-256 and modulation are sent over RF. NOTHING is copied to Laptop 2.")

    if a.dry_run:
        # Dry-run needs no receiver; leave it as a data-frame build demonstration.
        f = tx.next_frame()
        w, peak, rms = link.frame_waveform(f["info"], f["ids"], tx.data, f["symbols"], a.scale)
        out = a.work_dir / "dryrun_frame.c64"
        w.tofile(out)
        print(f"DRY RUN: mod {f['mod']} ({f['details'].get('reason')}), {len(f['ids'])} data packets, "
              f"{len(f['symbols'])} symbols = {len(w)/P.RATE:.2f} s, RMS {rms:.4f}, peak {peak:.3f}")
        print(f"Written {out}. NO RF was transmitted.")
        return 0

    import asdr_mm_radio as radio
    tmp = Path(tempfile.gettempdir()) / "asdr_mm_tx_frame.c64"
    burst_s = a.capture_seconds + 2.0  # finish TX near RX capture end; listen during its FIRST feedback burst

    if a.no_feedback:
        # Open-loop repeats ONE entire frame. For a large input that would create
        # an unbounded IQ array, and a 24s RX window could not contain the frame.
        # The normal closed-loop path already packetizes the whole file over many rounds.
        max_ids = tx._slots_for(mode)
        if tx.n > max_ids:
            print(f"STOP: open-loop single-frame mode supports at most {max_ids} packets "
                  f"({max_ids * P.MAX_PAYLOAD:,} bytes at --frame-seconds {a.frame_seconds:g} "
                  f"with {mode}). For this {len(data):,}-byte file, remove --no-feedback "
                  "and use automatic closed-loop packetization/ACK-NACK retransmission instead. "
                  "No RF transmitted.")
            return 2
        confirm(a, f"OPEN-LOOP TRANSMISSION of {path.name} in {mode} for {a.duration:.0f} s")
        ids = list(range(tx.n))
        info = P.make_info(tx.name, tx.data, mode, ids, 0, 0)
        if tx.dev:
            info["dev"] = tx.dev  # Report actual local UHD identity even in open-loop tests.
        w, peak, rms = link.frame_waveform(info, ids, tx.data, None, a.scale)
        w.tofile(tmp)
        print(f"Frame {len(w)/P.RATE:.1f} s, repeating for {a.duration:.0f} s ...")
        return radio.run_burst(tmp, a.duration, a.serial, a.freq, a.gain)

    confirm(a, f"CLOSED-LOOP TRANSMISSION of {path.name} (AI modulation: {mode == 'auto'})")
    t0 = time.time()

    def stamp(stage, since):
        print(f"[TIME] {stage} {time.time() - since:.2f} s (total {time.time() - t0:.2f} s)", flush=True)
    if mode == "auto":
        # Stage 1: send ONLY pilot/metadata/sounding (no media packets). The RX
        # returns its measurements on the reverse frequency. Stage 2 uses the
        # trained controller to choose the FIRST real file-data modulation.
        if not controller.loaded:
            print("STOP: trained AI model not loaded; no file data transmitted", flush=True)
            return 2
        # Before any payload is sent, a one-step-per-round cap does not make
        # sense; actual measured reliability and confidence checks still apply.
        controller.max_step_up = min(2, max(1, len(controller.enabled) - 1))
        initial_choice = None
        for attempt in range(1, 4):
            probe = tx.sounding_frame()
            w, peak, rms = link.frame_waveform(probe["info"], [], tx.data, probe["symbols"], a.scale)
            w.tofile(tmp)
            print(f"[AI] Channel sounding {attempt}/3: measuring BPSK/QPSK/16QAM, "
                  "NO FILE DATA SENT", flush=True)
            if radio.run_burst(tmp, burst_s, a.serial, a.freq, a.gain) != 0:
                print("STOP: channel sounding RF burst failed", flush=True)
                return 1
            deadline = time.time() + a.listen_timeout
            got = False
            while time.time() < deadline and not got:
                cap = a.work_dir / "fb_listen.c64"
                try:
                    radio.capture(a.listen_seconds, a.serial, a.fb_freq,
                                  a.fb_rx_gain, a.fb_antenna, cap)
                except (RuntimeError, FileNotFoundError) as exc:
                    print("STOP:", exc)
                    return 1
                fbx = radio.load_capture(cap)
                t_dec = time.time()
                rep = modem.decode_feedback(fbx)
                stamp("feedback decode", t_dec)
                log_listen(a.work_dir / "fb_listen_log.csv", 0, fbx, rep)
                if (rep is not None and rep.get("probe") is True and
                        rep.get("frame_seq") == probe["seq"] and tx.on_report(rep)):
                    dataset_record(a, tx, rep)
                    got = True
                    print(f"[AI] Fresh SOUNDING feedback #{rep['seq']}: "
                          f"pilot Es/N0 {rep['snr_db']} dB; "
                          + ", ".join(f"{m}: {v['ok']}/{v['n']} CRC"
                                      for m,v in rep.get("quality", {}).items()
                                      if m in ("BPSK", "QPSK", "16QAM")), flush=True)
                    candidate, detail = controller.select(tx.last_report, None, None)
                    if detail.get("ai") and detail.get("reliable") and candidate in controller.enabled:
                        initial_choice = (candidate, detail)
                        # On an excellent link 16-QAM needs two independent
                        # fresh positive reports. Probe again for confirmation.
                        may_16 = detail.get("eligible", {}).get("16QAM", {}).get("up", False)
                        if (candidate != "16QAM" and may_16 and attempt < 3 and
                                "16QAM" in controller.enabled and
                                controller.up_streak.get("16QAM", 0) < controller.up_confirm["16QAM"]):
                            print("[AI] A second fresh sounding is required to qualify 16-QAM", flush=True)
                            initial_choice = None
                        else:
                            break
                    else:
                        print("[AI] No reliable modulation from this sounding: "
                              + detail.get("reason", "insufficient measurements"), flush=True)
                elif rep is not None:
                    print("[AI] Ignoring feedback not belonging to this channel sounding", flush=True)
            if initial_choice is not None:
                break
            if not got:
                print(f"[AI] Sounding {attempt}/3 got no valid feedback; retrying measurement", flush=True)
        if initial_choice is None:
            print("STOP: AI has no fresh, reliable receiver measurements. "
                  "No image/audio/video data was transmitted.", flush=True)
            return 2
        tx.first_ai_decision = initial_choice
        stamp("AI selection (sounding + feedback)", t0)
        print("[AI] FIRST FILE-DATA MODULATION CHOSEN FROM REAL CHANNEL FEEDBACK: "
              + initial_choice[0] + " | " + initial_choice[1].get("reason", ""), flush=True)
    while not tx.done and tx.round < a.max_rounds:
        f = tx.next_frame()
        w, peak, rms = link.frame_waveform(f["info"], f["ids"], tx.data, f["symbols"], a.scale)
        w.tofile(tmp)
        pr = f["details"].get("p") or {}
        log_decision(a.work_dir / "ai_decisions.csv", tx, f)
        print(f"\nROUND {tx.round}: {f['mod']} ({f['details'].get('reason')}), {len(f['ids'])} packets, "
              f"{tx.n - len(tx.missing)}/{tx.n} confirmed so far | frame {len(w)/P.RATE:.1f} s | "
              f"peak {peak:.2f}" + (" | P(ok) " + ", ".join(f"{k} {v:.2f}" for k, v in pr.items()
                                                     if k in ("BPSK", "QPSK", "16QAM")) if pr else ""),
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
            fbx = radio.load_capture(cap)
            rep = modem.decode_feedback(fbx)
            log_listen(a.work_dir / "fb_listen_log.csv", tx.round, fbx, rep)
            if rep is not None and tx.on_report(rep):
                dataset_record(a, tx, rep)
                got = True
                q = rep.get("quality", {})
                print(f"FEEDBACK #{rep['seq']}: SNR {rep['snr_db']} dB, CFO {rep['cfo_hz']} Hz, "
                      f"{rep['have']}/{rep['total']} packets, sounding pass "
                      + ", ".join(f"{m} {q[m]['ok']}/{q[m]['n']}" for m in ("BPSK", "QPSK", "16QAM") if m in q), flush=True)
        if not got:
            tx.on_timeout()
            print(f"No feedback received ({tx.timeouts}); "
                  + ("repeating (fixed modulation)." if mode != "auto" else "stepping down and repeating."), flush=True)
    if tx.done:
        secs = max(time.time() - t0, 1e-9)
        print(f"[TIME] confirmed transfer {secs:.2f} s, effective {len(data) * 8 / secs / 1000:.1f} kbit/s", flush=True)
        print(f"\nSUCCESS: Laptop 2 confirmed exact SHA-256 in {tx.round} rounds, {time.time()-t0:.0f} s.")
        return 0
    print(f"\nSTOPPED after {tx.round} rounds; {len(tx.missing)} packets unconfirmed. "
          f"This is NOT a confirmed transfer: it counts only when Laptop 2 prints 'EXACT FILE RECOVERED'.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
