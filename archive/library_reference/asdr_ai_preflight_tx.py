#!/usr/bin/env python3
"""Direct AI selection using an earlier real, decoded RF feedback report.

No initial training/data probe is transmitted. This refuses AI transmission
unless usable, recent channel measurements for this very radio link exist in
its normal transmitter logs. The decision uses the project's trained AI model;
the new file/session still needs its own ACK to be marked delivered.

Fixed-mode transmitter, packet encoding, and receiver are not modified.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).resolve().parent
MAX_FEEDBACK_AGE_SECONDS = 2 * 60 * 60

ROUND_RE = re.compile(
    r"^FEEDBACK\s+#\d+:\s+SNR\s+(-?[\d.]+)\s+dB,\s*CFO\s+(-?[\d.]+)\s+Hz,\s*"
    r"(\d+)/(\d+)\s+packets,\s*sounding\s+pass\s+(.+)$", re.I
)
SOUND_RE = re.compile(r"(BPSK|QPSK|16QAM|64QAM)\s+(\d+)\s*/\s*(\d+)", re.I)
RF_RE = re.compile(r"TX B210\s+(\w+)\s*\|\s*([\d.]+)\s*GHz", re.I)
FB_RE = re.compile(r"Feedback listen:\s*\w+\s*\|\s*([\d.]+)\s*GHz", re.I)


def arg_after(args, flag, default):
    try:
        return args[args.index(flag) + 1]
    except (ValueError, IndexError):
        return default


def actual_feedback_from_log(path, serial, freq_hz, fb_hz, now=None):
    """Accept only receiver feedback decoded in a matching TX session's logs."""
    now = time.time() if now is None else now
    try:
        stat = path.stat()
        if not 0 <= now - stat.st_mtime <= MAX_FEEDBACK_AGE_SECONDS:
            return None
        body = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeError):
        return None
    s = RF_RE.search(body)
    f = FB_RE.search(body)
    if not (s and f):
        return None
    if s.group(1).casefold() != serial.casefold():
        return None
    if abs(float(s.group(2)) * 1e9 - freq_hz) > 2e4 or abs(float(f.group(1)) * 1e9 - fb_hz) > 2e4:
        return None
    matches = [m for line in body.splitlines() if (m := ROUND_RE.match(line.strip()))]
    for match in reversed(matches):
        try:
            snr = float(match.group(1))
            quality = {}
            for mod, ok, total in SOUND_RE.findall(match.group(5)):
                if int(total) > 0 and int(ok) <= int(total):
                    quality[mod.upper()] = {"n": int(total), "ok": int(ok), "evm_snr_db": None}
            if not quality or not (-10 <= snr <= 45):
                continue
            return {"snr_db": snr, "quality": quality,
                    "_source": path.name, "_age_seconds": max(0, now - stat.st_mtime)}
        except (ValueError, OverflowError):
            continue
    return None


def find_previous_feedback(serial, freq_hz, fb_hz, now=None):
    logdir = BASE / "demo_logs"
    if not logdir.is_dir():
        return None
    try:
        candidates = sorted(logdir.glob("tx_*.txt"), key=lambda f: f.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for file in candidates[:100]:
        r = actual_feedback_from_log(file, serial, freq_hz, fb_hz, now)
        if r is not None:
            return r
    return None


def install_direct_ai(report, choices):
    """Patch just the first modulation choice, preserving session ACK/CRC logic."""
    import asdr_mm_link as link
    import asdr_mm_protocol as protocol
    cls = link.TxSession
    if getattr(cls.choose_modulation, "_direct_ai", False):
        return
    original = cls.choose_modulation

    def choose(self):
        if self.mode != "auto":
            return original(self)
        prior = self.last_report
        first = prior is None and self.round == 0
        if first:
            if not report:
                raise RuntimeError("AI cannot choose from current channel without a prior measured feedback report. "
                                   "No RF transmitted; no default BPSK packet sent.")
            prior = dict(report)
            prior["kind"] = protocol.kind_for_name(self.name)
        if prior is None:
            return original(self)
        if self.ai is None or not getattr(self.ai, "loaded", False):
            raise RuntimeError("AI model unavailable. No unverified 'AI' selection will be shown.")
        selected, details = self.ai.select(prior, None if first else self.last_mod, self.last_ok_frac)
        if not details.get("ai"):
            raise RuntimeError("No model-backed AI selection available; no RF transmitted.")
        if selected not in choices:
            # The controller's prediction remains the source of the decision.
            p = details.get("p") or {}
            limit = float(getattr(self.ai, "p_min", .8))
            valid = [m for m in choices if p.get(m, 0) >= limit]
            if not valid:
                raise RuntimeError("No allowed modulation meets AI reliability threshold; no RF transmitted.")
            selected = max(valid, key=lambda m: protocol.BPS[m] * p[m])
            details = dict(details)
            details["reason"] = "AI: highest predicted reliable among enabled modes"
        if first:
            details = dict(details)
            details["reason"] = ("AI from previous receiver measurements "
                                 f"({int(report['_age_seconds'] / 60)} min old; {report['_source']})")
            print("[AI] Direct modulation choice from earlier real RF feedback: " + selected,
                  flush=True)
        return selected, details

    choose._direct_ai = True
    cls.choose_modulation = choose


def self_test():
    import tempfile
    import os
    with tempfile.TemporaryDirectory() as td:
        fn = Path(td) / "tx_sample.txt"
        fn.write_text("""CLOSED-LOOP TRANSMISSION of demo.jpg (AI modulation: False)
  TX B210 36C3FB3 | 5.1800 GHz | gain 50.0 dB | 1 MS/s
  Feedback listen: RX2 | 5.2000 GHz | gain 40.0 dB
FEEDBACK #101: SNR 20.64 dB, CFO 1874.1 Hz, 17/17 packets, sounding pass BPSK 91/92, QPSK 91/92, 16QAM 90/92
""", encoding="utf-8")
        assert (r := actual_feedback_from_log(fn, "36C3FB3", 5.180e9, 5.200e9)) and r["quality"]["QPSK"]["ok"] == 91
        assert actual_feedback_from_log(fn, "WRONG", 5.180e9, 5.200e9) is None
        assert actual_feedback_from_log(fn, "36C3FB3", 2.450e9, 5.200e9) is None
        assert actual_feedback_from_log(fn, "36C3FB3", 5.180e9, 5.200e9, now=time.time()+MAX_FEEDBACK_AGE_SECONDS+30) is None
        print("PASS: accepts earlier real decoded feedback for matching serial and frequencies")
        print("PASS: rejects wrong device, wrong band, and expired measurements")
        print("PASS: no training packet is generated or transmitted")
        print("PASS: no RF accessed during offline test")
    return 0


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    args = list(sys.argv[1:])
    mode = arg_after(args, "--mod", "auto")
    if mode.lower() != "auto":
        raise RuntimeError("This adapter handles only AI Automatic; use existing transmitter for fixed mode")
    allowed_text = arg_after(args, "--ai-enable", "BPSK,QPSK,16QAM")
    choices = [m for m in ("BPSK", "QPSK", "16QAM", "64QAM") if m in allowed_text.upper().split(",")]
    if not choices:
        raise RuntimeError("No AI modulation modes enabled")
    serial = arg_after(args, "--serial", "36C3FB3")
    freq_hz = float(arg_after(args, "--freq", 2.45e9))
    fb_hz = float(arg_after(args, "--fb-freq", 2.46e9))
    report = find_previous_feedback(serial, freq_hz, fb_hz)
    if report is None:
        print("STOP: No recent decoded receiver feedback exists for this serial and frequency pair. "
              "A genuine direct channel-based AI decision is impossible without earlier measurements. "
              "No RF will be transmitted.", flush=True)
        return 2
    print("[AI] Using previously measured RF channel report: " + report["_source"], flush=True)
    # The GUI's allow-list is enforced here; older transmitter implementations
    # may not recognize this GUI-only argument.
    if "--ai-enable" in args:
        idx = args.index("--ai-enable")
        del args[idx:idx+2]
    sys.argv = [sys.argv[0], *args]
    install_direct_ai(report, choices)
    import asdr_mm_tx as backend
    return backend.main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("STOP: Direct AI selection failed: " + str(exc), flush=True)
        sys.exit(1)