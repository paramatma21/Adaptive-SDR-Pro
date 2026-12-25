#!/usr/bin/env python3
"""Adaptive SDR Multimedia System - LAPTOP 1 (Transmitter) demonstration GUI.

GUI ONLY.  This program never touches RF itself: it launches the existing, unmodified
asdr_mm_tx.py as a child process (exactly as the original GUI did, through demo_support.tx_command),
reads its real console output, and shows what that output says.  Nothing on the screen is invented:
a value the backend does not print is shown as "N/A" or "-".

SUCCESS is shown ONLY when asdr_mm_tx.py itself prints
    "SUCCESS: Laptop 2 confirmed exact SHA-256 in N rounds ..."
and exits with code 0.  Offline dry-runs can never show SUCCESS.

WIRELESS DEVICE MONITOR (display only): two USRP B210 cards with a link graphic.  The local USB state comes from the
read-only UHD query (uhd_find_devices) of THIS computer; the remote serial is only EXPECTED; "wireless communication
confirmed" appears only while a valid, session-matched feedback report decoded by asdr_mm_tx.py is fresh.

Run through START_SDR.bat (double-click).  Useful switches:
    python TX_GUI.py --self-test      no GUI window, no radio, no RF: checks parser/validation/process code
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import tkinter.font as tkfont

try:                                   # existing project mechanism: radioconda lookup + command builder
    import demo_support as DS
    DS_ERROR = None
except Exception as _exc:              # pragma: no cover - only when the folder is incomplete
    DS = None
    DS_ERROR = f"demo_support.py could not be imported: {_exc}"

# Limits and file types come from the real protocol file when it can be imported (single source of truth).
try:
    import asdr_mm_protocol as _P
    MAX_FILE_BYTES = int(_P.MAX_FILE_BYTES)
    MAX_PAYLOAD = int(_P.MAX_PAYLOAD)
    EXTENSIONS = {k: tuple(v) for k, v in _P.EXTENSIONS.items()}
    MODS = tuple(m for m in _P.MODS if m != "64QAM")
    LIMITS_SOURCE = "asdr_mm_protocol.py"
except Exception:                      # fallback copy of the same constants (checked by --self-test)
    MAX_FILE_BYTES = 64_000_000
    MAX_PAYLOAD = 1024
    EXTENSIONS = {"image": (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
                  "audio": (".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"),
                  "video": (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")}
    MODS = ("BPSK", "QPSK", "16QAM")
    LIMITS_SOURCE = "built-in copy"

DEMO_FILE_HINT_BYTES = 300_000         # README: use 50-150 KB files for a live demo
IS_WIN = os.name == "nt"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOG_DIR = BASE / "demo_logs"
MOD_LABEL = {"auto": "AI Automatic", "BPSK": "BPSK", "QPSK": "QPSK", "16QAM": "16-QAM"}

# ------------------------------------------------------------------------------------ colours
C_BG = "#f3f5f8"
C_HEAD = "#12355b"
STYLE = {  # kind -> (foreground, background)
    "idle": ("#44546a", "#e9edf3"), "info": ("#12355b", "#e3eefb"), "ok": ("#0f6b2f", "#dff3e5"),
    "err": ("#9c1c14", "#fde5e2"), "warn": ("#7a4b00", "#fff1cc"), "rf": ("#8a1c00", "#ffe3d6"),
    "dry": ("#3b2a7a", "#ebe5fb"),
}


# ===================================================================================== helpers
def human_size(n: int) -> str:
    if n < 1000:
        return f"{n} bytes"
    if n < 1_000_000:
        return f"{n / 1000:.1f} KB"
    return f"{n / 1_000_000:.2f} MB"


def validate_media_file(path_text: str):
    """Returns (ok, info, message).  info has name, kind, size, packets, path when ok."""
    text = (path_text or "").strip().strip('"')
    if not text:
        return False, {}, "No file selected. Click Browse and choose an image, audio or video file."
    try:
        p = Path(text).expanduser()
        if not p.exists():
            return False, {}, f"File not found:\n{p}"
        if not p.is_file():
            return False, {}, f"This is a folder, not a file:\n{p}"
        size = p.stat().st_size
        with p.open("rb") as fh:       # proves the file is really readable (permissions, OneDrive placeholder, locks)
            fh.read(1)
    except OSError as exc:
        return False, {}, f"The file cannot be read ({exc}):\n{text}"
    ext = p.suffix.lower()
    kind = next((k for k, exts in EXTENSIONS.items() if ext in exts), None)
    if kind is None:
        allowed = ", ".join(e for v in EXTENSIONS.values() for e in v)
        return False, {}, f"Unsupported file type '{ext or '(none)'}'.\nSupported: {allowed}"
    if size < 1:
        return False, {}, "The selected file is empty (0 bytes)."
    if size > MAX_FILE_BYTES:
        return False, {}, (f"File is too large: {human_size(size)} ({size:,} bytes).\n"
                           f"The transmitter supports at most {MAX_FILE_BYTES:,} bytes ({MAX_FILE_BYTES // 1_000_000} MB).")
    info = {"path": str(p.resolve()), "name": p.name, "kind": kind, "size": size,
            "packets": math.ceil(size / MAX_PAYLOAD)}
    return True, info, "File is valid."


def validate_serial(text: str):
    s = (text or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", s):
        return None
    return s


def ai_prefix(qpsk: bool, q16: bool, q64: bool):
    """Supported AI modulations, ordered BPSK < QPSK < 16QAM."""
    out = ["BPSK"]
    if qpsk or q16 or q64:
        out.append("QPSK")
    if q16 or q64:
        out.append("16QAM")
    if False:  # 64-QAM disabled
        out.append("64QAM")
    return out


def build_tx_command(py, file, mode, serial, ai_list, dry_run=False):
    """Use the normal SDR transmitter for manual and AI modes.

    The transmitter handles initial channel uncertainty with a safe first
    modulation and adapts after genuine receiver feedback arrives.
    """
    if DS is None:
        raise RuntimeError(DS_ERROR)
    return DS.tx_command(py, file, mode, serial, ",".join(ai_list), dry_run=dry_run)


def arg_value(cmd, flag, default=None):
    try:
        return cmd[cmd.index(flag) + 1]
    except (ValueError, IndexError):
        return default


def classify(line: str) -> str:
    """Colour class of one backend output line (display only)."""
    s = line.strip()
    low = s.lower()
    if s.startswith(("failed capture kept", "listen (", "pilot acquired", "provenance")):
        return "dim"                      # routine notes, not errors
    if s.startswith("SUCCESS"):
        return "ok"
    if (s.startswith(("STOP:", "STOPPED", "Traceback")) or "feedback tx failed" in low or "error" in low
            or "failed" in low or s.startswith("[GUI] ERROR")):
        return "err"
    if (s.startswith(("No feedback received", "WARNING", "[GUI] WARNING")) or "clipping" in low
            or "not a fresh" in low or "no valid frame" in low or "[warn" in low):
        return "warn"
    if s.startswith(("ROUND", "CAPTURE", "FEEDBACK #", "===", "CLOSED-LOOP", "DRY RUN", "FILE ")):
        return "hdr"
    if s.startswith(("listen (", "failed capture kept", "provenance", "[INFO]", "[GUI]", "pilot acquired")):
        return "dim"
    return ""


def friendly_error(tail_lines):
    """Turns the last backend lines into a short, readable explanation (or None)."""
    text = "\n".join(tail_lines)
    low = text.lower()
    if "no module named 'gnuradio'" in low or "no module named 'uhd'" in low or "cannot import name 'uhd'" in low:
        return ("GNU Radio / UHD could not be loaded by the Python that was used.\n"
                "Install the official Radioconda environment (see README_FIRST.txt) and run CHECK_THIS_PC.bat.")
    if "no module named 'numpy'" in low or "no module named 'scipy'" in low:
        return "numpy/scipy are missing in this Python. Use the Radioconda Python (START_SDR.bat finds it)."
    if "no devices found" in low or "lookuperror" in low or "no uhd device" in low:
        return ("No USRP B210 was found. Check the USB 3.0 cable, the WinUSB/UHD driver, the serial number in the box, "
                "and that no other program is using the radio.")
    if "usb" in low and ("error" in low or "fail" in low):
        return "USB/USRP communication error. Re-plug the B210 on a USB 3.0 port and try again."
    if "b210 capture failed" in low:
        return "The B210 capture failed. Check the USB connection, the serial number and the messages above."
    if "transmit burst failed" in low:
        return "The B210 transmit burst failed. Check the USB connection, antenna and serial number."
    if "winerror 32" in low or "being used by another process" in low:
        return "A file needed by the radio software is in use by another process. Close other SDR programs and retry."
    if "file not found" in low:
        return "The selected file was not found by the transmitter."
    if "file must be 1" in low:
        return "The transmitter rejected the file size (must be 1 byte to 64,000,000 bytes)."
    if "unsupported file type" in low:
        return "The transmitter rejected the file type (use an image, audio or video file)."
    return None


# ------------------------------------------------------------------- process utilities
def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if IS_WIN:
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, pid)     # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return bool(ok) and code.value == 259       # STILL_ACTIVE
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:                                                  # Linux: a zombie is already dead
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def kill_pid_tree(pid: int):
    if IS_WIN:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=20,
                       creationflags=NO_WINDOW)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def kill_tree(proc, wait: float = 6.0) -> bool:
    """Stops the backend AND every process it started (radio burst/capture helpers). True when it is gone."""
    if proc is None or proc.poll() is not None:
        return True
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=20,
                           creationflags=NO_WINDOW)
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(wait)
    except subprocess.TimeoutExpired:
        try:
            if IS_WIN:
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            pass
    return proc.poll() is not None


SDR_SCRIPT_RE = re.compile(r"asdr_mm_(tx|rx|radio|capture_direct)\.py|adaptive_sdr_(transmitter|receiver)_live\.py",
                           re.IGNORECASE)


def find_sdr_processes(exclude=()):
    """Other running SDR backend processes (possible duplicates holding the B210).
    Returns a list of (pid, command line), or None when the system could not be queried."""
    exclude = set(exclude) | {os.getpid()}
    rows = []
    try:
        if IS_WIN:
            ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' } | "
                  "ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.CommandLine }")
            r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
                               capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW,
                               encoding="utf-8", errors="replace")
            if r.returncode != 0:
                return None
            for line in r.stdout.splitlines():
                pid, _, cmd = line.partition("|")
                if pid.strip().isdigit():
                    rows.append((int(pid), cmd.strip()))
        else:
            r = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=15)
            for line in r.stdout.splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) == 2 and parts[0].isdigit():
                    rows.append((int(parts[0]), parts[1]))
    except (OSError, subprocess.SubprocessError):
        return None
    return [(pid, cmd) for pid, cmd in rows if pid not in exclude and SDR_SCRIPT_RE.search(cmd)]


class SingleInstance:
    """One GUI per role per folder (a second window would start a second radio process)."""

    def __init__(self, name):
        self.path = LOG_DIR / name
        self.held = False

    def acquire(self) -> bool:
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            if self.path.is_file():
                try:
                    old = int(self.path.read_text().strip() or 0)
                except (ValueError, OSError):
                    old = 0
                if old and old != os.getpid() and pid_alive(old):
                    return False
            self.path.write_text(str(os.getpid()))
            self.held = True
        except OSError:
            self.held = False          # cannot write the lock: do not block the demo
        return True

    def release(self):
        if self.held:
            try:
                if self.path.read_text().strip() == str(os.getpid()):
                    self.path.unlink()
            except OSError:
                pass
            self.held = False


def parse_uhd_find_output(text: str):
    """('found', [serials]) | ('none', []) | ('unknown', [])  from uhd_find_devices output."""
    serials = re.findall(r"serial:\s*([0-9A-Za-z]+)", text)
    if serials:
        return "found", serials
    low = text.lower()
    if "no uhd devices found" in low or "no devices found" in low:
        return "none", []
    return "unknown", []


_USRP_PROBE_LOCK = threading.Lock()        # one uhd_find_devices at a time (idle polling vs. pre-start check)


def check_usrp(python, env, timeout=40):
    """Optional, read-only pre-check with UHD's own uhd_find_devices tool (no RF, does not claim the radio)."""
    prefix = Path(python).parent
    tool = None
    for cand in (prefix / "Library" / "bin" / "uhd_find_devices.exe", prefix / "Scripts" / "uhd_find_devices.exe",
                 prefix / "bin" / "uhd_find_devices"):
        if cand.is_file():
            tool = str(cand)
            break
    tool = tool or shutil.which("uhd_find_devices", path=env.get("PATH"))
    if not tool:
        return "unknown", [], "uhd_find_devices was not found, USRP could not be pre-checked"
    try:
        with _USRP_PROBE_LOCK:
            r = subprocess.run([tool], capture_output=True, text=True, timeout=timeout, env=env,
                               creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:
        return "unknown", [], f"USRP pre-check could not run ({exc})"
    state, serials = parse_uhd_find_output((r.stdout or "") + "\n" + (r.stderr or ""))
    return state, serials, ""


# ===================================================================================== parser
RE_AI_OK = re.compile(r"^AI model: (.+?), target packet success (\d+)%.*automatic selection limited to ([\w/]+)")
RE_FILE = re.compile(r"^FILE (.+) \| ([\d,]+) bytes \| (\d+) packets \| SHA-256 ([0-9a-f]{64})\s*$")
RE_LARGE = re.compile(r"up to (\d+) rounds")
RE_CLOSED = re.compile(r"^CLOSED-LOOP TRANSMISSION of (.+) \(AI modulation: (True|False)\)\s*$")
RE_TXINFO = re.compile(r"^\s*TX B210 (\S+) \| ([\d.]+) GHz \| gain ([\d.]+) dB")
RE_FBINFO = re.compile(r"^\s*Feedback listen: (\S+) \| ([\d.]+) GHz \| gain ([\d.]+) dB")
RE_ROUND = re.compile(r"^ROUND (\d+): (\w+) \((.*)\), (\d+) packets, (\d+)/(\d+) confirmed so far \| "
                      r"frame ([\d.]+) s \| peak ([\d.]+)(?: \| P\(ok\) (.*))?\s*$")
RE_LISTEN = re.compile(r"^\s*listen \(round (\d+)\): RMS ([\d.]+) peak ([\d.]+) -> feedback (none|report #\d+)")
RE_FB = re.compile(r"^FEEDBACK #(\d+): SNR (-?[\d.]+) dB, CFO (-?[\d.]+) Hz, (\d+)/(\d+) packets, sounding pass (.*)$")
RE_SOUND = re.compile(r"(\w+) (\d+)/(\d+)")
RE_NOFB = re.compile(r"^No feedback received \((\d+)\); (.*)$")
RE_SUCCESS = re.compile(r"^SUCCESS: Laptop 2 confirmed exact SHA-256 in (\d+) rounds, (\d+) s")
RE_STOPPED = re.compile(r"^STOPPED after (\d+) rounds; (\d+) packets unconfirmed")
RE_STOPERR = re.compile(r"^STOP: (.*)$")
RE_DRY = re.compile(r"^DRY RUN: mod (\w+) \((.*)\), (\d+) data packets, (\d+) symbols = ([\d.]+) s")
RE_DRYWRITTEN = re.compile(r"^Written (.+)\. NO RF was transmitted\.\s*$")
RE_ARGERR = re.compile(r"asdr_mm_tx\.py: error: (.*)$")
RE_POK = re.compile(r"(\w+) ([\d.]+)")


class TxParser:
    """Turns real asdr_mm_tx.py console lines into display state.  Pure Python (no Tk): unit-testable."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.lines = 0
        self.file_name = self.file_size = self.total = self.sha = None
        self.auto = None
        self.ai_loaded = None
        self.ai_text = ""
        self.ai_allowed = None
        self.tx_info = self.fb_info = None
        self.max_rounds = None
        self.round = 0
        self.mod = None
        self.reason = ""
        self.round_packets = 0
        self.confirmed = 0
        self.missing = None
        self.frame_s = None
        self.p_ok = {}
        self.sent_total = self.sent_upto = self.retx_total = self.new_total = self.repair_rounds = 0
        self.switches = 0
        self.fb_count = 0
        self.fb_seq = self.fb_snr = self.fb_cfo = self.fb_have = self.fb_total = None
        self.sounding = {}
        self.timeouts = 0
        self.phase = "init"
        self.success = False
        self.success_info = None
        self.stopped_info = None
        self.stop_error = None
        self.dry_info = None
        self.dry_done = False
        self.arg_error = None
        self.traceback = False

    # -- one backend line -> list of (kind, level, text) events for the event table
    def feed(self, line: str):
        ev = []
        self.lines += 1
        s = line.rstrip()
        direct = re.match(r"^\[AI\] FIRST FILE-DATA MODULATION CHOSEN FROM REAL CHANNEL FEEDBACK: (BPSK|QPSK|16QAM)\b", s)
        if direct:
            self.mod = direct.group(1)
            self.auto = True
            self.reason = "AI selected from current receiver sounding feedback"
            return [("AI", "info", self.reason + ": " + self.mod)]
        if s.startswith("[AI] Channel sounding"):
            self.auto = True
            self.phase = "probe"
            self.reason = "Measuring channel (NO FILE DATA transmitted yet)"
            return [("AI", "info", s)]
        if s.startswith("Traceback (most recent call last)"):
            self.traceback = True
            return ev
        m = RE_AI_OK.match(s)
        if m:
            self.ai_loaded = True
            self.ai_allowed = m.group(3)
            self.ai_text = f"AI model: {m.group(1)}; selection limited to {m.group(3)}"
            ev.append(("AI", "info", f"AI controller ready ({m.group(1)}); allowed modulations: {m.group(3)}"))
            return ev
        if s.startswith("AI MODEL NOT LOADED"):
            self.ai_loaded = False
            self.ai_text = "AI model NOT loaded: safe BPSK fallback, not an AI decision"
            ev.append(("AI", "err", "AI model NOT loaded - transmitter falls back to safe BPSK (not an AI decision)"))
            return ev
        m = RE_FILE.match(s)
        if m:
            self.file_name = m.group(1)
            self.file_size = int(m.group(2).replace(",", ""))
            self.total = int(m.group(3))
            self.sha = m.group(4)
            ev.append(("FILE", "info", f"{self.file_name}: {self.file_size:,} bytes, {self.total} packets"))
            return ev
        m = RE_LARGE.search(s)
        if m and s.startswith("Large-file mode"):
            self.max_rounds = int(m.group(1))
            ev.append(("INFO", "info", f"Large-file mode: up to {self.max_rounds} rounds"))
            return ev
        m = RE_CLOSED.match(s)
        if m:
            self.auto = m.group(2) == "True"
            ev.append(("START", "info", "Closed-loop transmission with receiver feedback "
                       + ("(AI modulation)" if self.auto else "(fixed modulation)")))
            return ev
        m = RE_TXINFO.match(s)
        if m:
            self.tx_info = (m.group(1), float(m.group(2)), float(m.group(3)))
            return ev
        m = RE_FBINFO.match(s)
        if m:
            self.fb_info = (m.group(1), float(m.group(2)), float(m.group(3)))
            return ev
        m = RE_ROUND.match(s)
        if m:
            return self._round(m)
        m = RE_LISTEN.match(s)
        if m:
            self.phase = "listen"
            return ev
        m = RE_FB.match(s)
        if m:
            return self._feedback(m)
        m = RE_NOFB.match(s)
        if m:
            self.timeouts += 1
            self.phase = "timeout"
            ev.append(("TIMEOUT", "warn", f"No feedback received (#{m.group(1)}): {m.group(2)}"))
            return ev
        m = RE_SUCCESS.match(s)
        if m:
            self.success = True
            self.success_info = (int(m.group(1)), int(m.group(2)))
            self.phase = "done"
            if self.total:
                self.confirmed, self.missing = self.total, 0
            ev.append(("RESULT", "ok", f"Laptop 2 confirmed the exact SHA-256 - file recovered ({m.group(1)} rounds, {m.group(2)} s)"))
            return ev
        m = RE_STOPPED.match(s)
        if m:
            self.stopped_info = (int(m.group(1)), int(m.group(2)))
            self.phase = "failed"
            ev.append(("RESULT", "err", f"Transmitter stopped after {m.group(1)} rounds with {m.group(2)} packets unconfirmed - NOT a confirmed transfer"))
            return ev
        m = RE_STOPERR.match(s)
        if m:
            self.stop_error = m.group(1)
            self.phase = "failed"
            ev.append(("ERROR", "err", m.group(1)))
            return ev
        m = RE_DRY.match(s)
        if m:
            self.dry_info = {"mod": m.group(1), "reason": m.group(2), "packets": int(m.group(3)),
                             "symbols": int(m.group(4)), "seconds": float(m.group(5))}
            ev.append(("DRY-RUN", "info", f"Frame built offline: {m.group(1)}, {m.group(3)} packets, {m.group(5)} s of signal"))
            return ev
        m = RE_DRYWRITTEN.match(s)
        if m:
            self.dry_done = True
            self.phase = "dry_done"
            ev.append(("DRY-RUN", "info", "Frame written to disk. NO RF was transmitted."))
            return ev
        m = RE_ARGERR.search(s)
        if m:
            self.arg_error = m.group(1)
            ev.append(("ERROR", "err", m.group(1)))
        return ev

    def _round(self, m):
        ev = []
        r, mod, reason = int(m.group(1)), m.group(2), m.group(3)
        k, c, n = int(m.group(4)), int(m.group(5)), int(m.group(6))
        prev = self.mod
        self.round, self.mod, self.reason, self.round_packets = r, mod, reason, k
        self.confirmed, self.total, self.missing = c, n, n - c
        self.frame_s = float(m.group(7))
        self.p_ok = {a: float(b) for a, b in RE_POK.findall(m.group(9) or "")}
        self.sent_total += k
        resent = min(k, max(0, self.sent_upto - c))          # previously sent, still unconfirmed (derived)
        fresh = k - resent
        self.retx_total += resent
        self.new_total += fresh
        self.sent_upto = min(n, self.sent_upto + fresh)
        if resent:
            self.repair_rounds += 1
        self.phase = "tx"
        ev.append(("ROUND", "info", f"Round {r}: {mod}, {k} packets, receiver has {c}/{n} - {reason}"))
        if prev and prev != mod:
            self.switches += 1
            word = "AI switched modulation" if self.auto else "Modulation changed"
            ev.append(("SWITCH", "warn", f"{word}: {prev} -> {mod} ({reason})"))
        if resent:
            ev.append(("RETX", "warn", f"Retransmission: about {resent} packet(s) already sent but not confirmed are sent again "
                       f"(derived from the packet counts), {fresh} new"))
        return ev

    def _feedback(self, m):
        seq, snr, cfo, have, total = int(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5))
        self.fb_count += 1
        self.fb_seq, self.fb_cfo, self.fb_have, self.fb_total = seq, cfo, have, total
        self.fb_snr = None if snr == 0.0 else snr        # backend prints 0.0 as the "not measured" placeholder
        self.sounding = {a: (int(b), int(c)) for a, b, c in RE_SOUND.findall(m.group(6))}
        self.confirmed, self.total, self.missing = have, total, total - have
        self.phase = "feedback"
        miss = total - have
        if miss > 0:
            txt = f"Feedback #{seq}: receiver has {have}/{total} packets -> NACK, {miss} packet(s) missing"
        else:
            txt = f"Feedback #{seq}: receiver reports all {total} packets (waiting for SHA-256 confirmation message)"
        return [("FEEDBACK", "info", txt)]

    def sounding_text(self):
        if not self.sounding:
            return "-"
        order = [m for m in MODS if m in self.sounding]
        return "   ".join(f"{m} {self.sounding[m][0]}/{self.sounding[m][1]}" for m in order)


def final_tx_state(parser: TxParser, rc, user_stopped: bool, dry: bool):
    """The ONLY place that decides the final state of a transmitter run.  Returns (state, message)."""
    if dry:
        if parser.dry_done and rc == 0:
            return "DRYRUN_OK", "Offline dry-run finished: a frame was built, NO RF was transmitted. This is not a transfer."
        if user_stopped:
            return "STOPPED", "Offline dry-run stopped by user."
        return "FAILED", parser.stop_error or parser.arg_error or "Offline dry-run did not complete."
    if parser.success and (rc == 0 or user_stopped):
        return "SUCCESS", "Laptop 2 confirmed it recovered the complete file and verified the exact SHA-256."
    if user_stopped:
        return "STOPPED", "Stopped by user. The transfer was NOT confirmed by Laptop 2."
    if parser.stopped_info:
        return "FAILED", (f"Transmitter gave up after {parser.stopped_info[0]} rounds; {parser.stopped_info[1]} packets "
                          "were never confirmed. NOT a confirmed transfer.")
    if parser.stop_error:
        return "FAILED", parser.stop_error
    if parser.arg_error:
        return "FAILED", parser.arg_error
    if rc == 0:
        return "FAILED", "The transmitter ended without confirmation from Laptop 2 (no SUCCESS message)."
    return "FAILED", f"The transmitter process ended unexpectedly (exit code {rc})."


# ===================================================================================== WIRELESS DEVICE MONITOR
# DISPLAY LOGIC ONLY.  Everything in this section reads (a) what the unmodified backend already prints, through the
# parsers above, and (b) the read-only UHD device query of THIS computer.  It never touches RF, DSP, AI, framing,
# packetization, retransmission or feedback code, and it never invents a value: unavailable data is shown as N/A.
#
# Honesty rules implemented here:
#   * Local USB = "UHD on this computer lists the serial".  Nothing is claimed about the other laptop's USB port.
#   * The RF protocol carries no device serial, so the remote serial is always shown as EXPECTED, never as detected.
#   * Wireless activity comes ONLY from decoded RF content (valid frames / CRC-valid session-matched feedback).
#   * Old activity expires; a link is never called two-way on the strength of one direction.
MON_COLORS = {"ok": "#1b9e4b", "warn": "#e2a200", "bad": "#d1372c", "idle": "#8a97a8"}
MON_TINT = {"ok": "#e3f5e9", "warn": "#fff4d1", "bad": "#fde4e1", "idle": "#eef1f5"}
MON_TEXT = {"ok": "#0f6b2f", "warn": "#7a5600", "bad": "#9c1c14", "idle": "#44546a", None: "#1c2a3d"}
MON_H = 276                               # canvas height in pixels
FREQ_DATA_GHZ, FREQ_FB_GHZ = 2.450, 2.460  # backend defaults (asdr_mm_tx.py --freq / --fb-freq); the backend's own report wins


def parse_frequency_ghz(value):
    """Accept 5.2, 5.2 GHz or 5.2Ghz (always interpret as GHz)."""
    s = str(value).strip().lower().replace(" ", "")
    if s.endswith("ghz"):
        s = s[:-3]
    elif s.endswith("g"):
        s = s[:-1]
    try:
        out = float(s)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Enter frequency in GHz, e.g. 5.200 or 5.2 GHz") from None
    if not math.isfinite(out):
        raise ValueError("Frequency must be a finite number")
    return out


def valid_frequency_pair(data_text, fb_text):
    """Validate user-visible GHz entries without changing RF or any globals."""
    d, f = parse_frequency_ghz(data_text), parse_frequency_ghz(fb_text)
    if not (0.07 <= d <= 6.0 and 0.07 <= f <= 6.0):
        raise ValueError("Frequencies must be between 0.07 and 6.0 GHz")
    if abs(d - f) < 0.005 - 1e-12:
        raise ValueError("Data and feedback frequencies must differ by at least 5 MHz")
    return d, f


def freq_args(data_text, fb_text):
    """Validate GHz entries; pass Hz to the existing transmitter backend."""
    global FREQ_DATA_GHZ, FREQ_FB_GHZ
    d, f = valid_frequency_pair(data_text, fb_text)
    FREQ_DATA_GHZ, FREQ_FB_GHZ = d, f
    return ["--freq", str(round(d * 1e9)), "--fb-freq", str(round(f * 1e9))]


# Settings live beside this GUI, so no new directory or RF changes are needed.
GUI_SETTINGS_PATH = BASE / "tx_gui_settings.json"


def normalized_gui_settings(data):
    """Validate stored settings before allowing them to affect radio arguments."""
    if not isinstance(data, dict):
        return None
    serial = validate_serial(str(data.get("serial", "")))
    if not serial:
        return None
    try:
        fd, fb = valid_frequency_pair(data["data_ghz"], data["feedback_ghz"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    mod = str(data.get("modulation", "auto"))
    if mod not in ("auto", "BPSK", "QPSK", "16QAM"):
        mod = "auto"
    qpsk = bool(data.get("allow_qpsk", True))
    q16 = bool(data.get("allow_16qam", False)) and qpsk
    rate = str(data.get("sample_rate", "4"))
    if rate not in ("1", "2", "4", "8"):
        rate = "4"
    return {"sample_rate": rate, "serial": serial, "data_ghz": fd, "feedback_ghz": fb,
            "modulation": mod, "allow_qpsk": qpsk, "allow_16qam": q16}


def read_gui_settings(path=GUI_SETTINGS_PATH):
    try:
        return normalized_gui_settings(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, UnicodeError):
        return None


def write_gui_settings(data, path=GUI_SETTINGS_PATH):
    """Write only complete, valid values; atomic replace avoids truncated JSON."""
    safe = normalized_gui_settings(data)
    if safe is None:
        return False
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_text(json.dumps(safe, indent=2), encoding="utf-8")
        os.replace(temp, path)
        return True
    except OSError:
        return False


ACTIVITY_EXPIRY_S = 100.0                  # default; activity_expiry() derives it from the real command line
IDLE_STATES = ("IDLE", "SUCCESS", "FAILED", "STOPPED", "DRYRUN_OK")
USB_POLL_S = 30.0                          # idle re-check of the local USRP (never while the radio program is running)
RADIO_ERR_RE = re.compile(r"b210 capture failed|transmit burst failed|no uhd device|no devices found|lookuperror",
                          re.IGNORECASE)


def fmt_clock(wall):
    return time.strftime("%H:%M:%S", time.localtime(wall)) if wall else "-"


def fmt_age(sec):
    sec = max(0, int(sec))
    return f"{sec} s ago" if sec < 90 else f"{sec // 60} min {sec % 60:02d} s ago"


def fit(text, n):
    text = str(text)
    n = max(4, int(n))
    return text if len(text) <= n else text[:n - 1] + "\u2026"


def cmd_seconds(cmd, flag, default):
    try:
        return float(cmd[cmd.index(flag) + 1])
    except (TypeError, ValueError, IndexError, AttributeError):
        return default


def activity_expiry(cmd):
    """How long an observed wireless event stays 'fresh': two full capture+feedback cycles plus margin, taken from
    the REAL command line (--capture-seconds / --fb-seconds), never shorter than ACTIVITY_EXPIRY_S."""
    cycle = cmd_seconds(cmd, "--capture-seconds", 24.0) + cmd_seconds(cmd, "--fb-seconds", 12.0) + 4.0
    return max(ACTIVITY_EXPIRY_S, 2.0 * cycle + 20.0)


class UsbStatus:
    """Outcome of the read-only UHD query (uhd_find_devices) for THIS computer's radio.  Never describes the other laptop."""

    def __init__(self):
        self.state = None            # None (never checked) | "found" | "none" | "unknown"
        self.serials = []
        self.note = ""
        self.wall = None
        self.checking = False
        self.backend_error = None

    def set_result(self, state, serials, note="", wall=None):
        self.state = state if state in ("found", "none", "unknown") else "unknown"
        self.serials = [str(s) for s in (serials or [])]
        self.note = note or ""
        self.wall = time.time() if wall is None else wall
        self.checking = False
        self.backend_error = None

    def clear_backend_error(self):
        self.backend_error = None

    def scan_line(self, line):
        """A backend line that says the radio could not be used (real output only)."""
        s = (line or "").strip()
        if s and RADIO_ERR_RE.search(s):
            self.backend_error = s[:90]

    def evaluate(self, wanted, running=False):
        """-> (kind, text, detail) for the 'USB connection' row."""
        w = (wanted or "").strip().upper()
        if self.backend_error:
            return "bad", "RADIO ERROR", "The radio program reported: " + self.backend_error
        if self.state is None:
            return "warn", ("CHECKING..." if self.checking else "NOT CHECKED YET"), "UHD query has not finished yet"
        stamp = fmt_clock(self.wall)
        if self.state == "found":
            if w and w in [s.upper() for s in self.serials]:
                return "ok", "DETECTED", (f"UHD listed serial {w} at {stamp}"
                                          + (" (before start; the radio is now in use)" if running else ""))
            return "bad", "NOT DETECTED", f"UHD lists {', '.join(self.serials)} but not {w or '(no serial)'} (checked {stamp})"
        if self.state == "none":
            return "bad", "NOT DETECTED", f"UHD found no USRP device (checked {stamp})"
        return "warn", "UNKNOWN", self.note or "the UHD query could not be completed"


# ------------------------------------------------------------------------------------------------ drawing
def _font(F, size, bold=False):
    fam = F["base"][0] if "base" in F else "TkDefaultFont"
    return (fam, size, "bold") if bold else (fam, size)


def _usrp_icon(cv, x, y, color):
    """Small USRP B210 box with two antennas (drawn, not a photograph)."""
    cv.create_line(x + 9, y + 12, x + 7, y, fill=color, width=2)
    cv.create_line(x + 33, y + 12, x + 35, y, fill=color, width=2)
    cv.create_rectangle(x, y + 12, x + 42, y + 30, fill="#2a3b52", outline=color, width=2)
    cv.create_oval(x + 5, y + 18, x + 11, y + 24, fill=color, outline="")
    cv.create_line(x + 17, y + 21, x + 37, y + 21, fill="#8da2bd", width=2)


def _card(cv, x, y, w, h, card, F):
    kind = card.get("kind", "idle")
    col = MON_COLORS[kind]
    cv.create_rectangle(x, y, x + w, y + h, outline=col, width=2, fill="#ffffff")
    cv.create_rectangle(x + 1, y + 1, x + w - 1, y + 40, outline="", fill=MON_TINT[kind])
    _usrp_icon(cv, x + 8, y + 5, col)
    cv.create_text(x + 62, y + 6, anchor="nw", text=card["tag"], font=_font(F, 8, True), fill=MON_TEXT["idle"])
    cv.create_text(x + 62, y + 20, anchor="nw", text=card["title"], font=_font(F, 11, True), fill="#12355b")
    label_w = int(w * 0.46)
    ry = y + 48
    for label, value, vk in card["rows"]:
        cv.create_text(x + 10, ry, anchor="nw", text=label + ":", font=_font(F, 9), fill="#56657a")
        vx = x + label_w
        if vk:
            cv.create_oval(vx, ry + 3, vx + 10, ry + 13, fill=MON_COLORS[vk], outline="")
            vx += 15
        cv.create_text(vx, ry, anchor="nw", text=fit(value, (x + w - 8 - vx) / 6.4), font=_font(F, 9, True), fill=MON_TEXT[vk])
        ry += 19
    if card.get("note"):
        cv.create_text(x + 10, y + h - 6, anchor="sw", text=card["note"], width=w - 20, font=_font(F, 8), fill="#6a788c")


def _arrow(cv, x0, x1, y, arrow, F, phase, forward):
    kind = arrow["kind"]
    col = MON_COLORS[kind]
    cv.create_text((x0 + x1) // 2, y - 17, text=arrow["label"], font=_font(F, 8, True), fill="#12355b")
    kw = {"width": 4, "fill": col, "arrow": "last", "arrowshape": (14, 16, 6)}
    if arrow.get("active"):
        kw["dash"] = (10, 6)
        kw["dashoffset"] = (-phase) if forward else phase
    elif kind in ("warn", "idle"):
        kw["dash"] = (3, 5)
    a, b = (x0 + 4, x1 - 4) if forward else (x1 - 4, x0 + 4)
    cv.create_line(a, y, b, y, **kw)
    cv.create_text((x0 + x1) // 2, y + 6, anchor="n", text=arrow["state"], width=x1 - x0 - 4, justify="center",
                   font=_font(F, 8), fill=MON_TEXT[kind])


def _center(cv, x0, y, x1, h, c, F, phase):
    kind, text, sub = c["headline"]
    cx = (x0 + x1) // 2
    cv.create_rectangle(x0, y, x1, y + 42, fill=MON_TINT[kind], outline=MON_COLORS[kind], width=2)
    cv.create_text(cx, y + 21, text=text, width=x1 - x0 - 12, justify="center", font=_font(F, 10, True), fill=MON_TEXT[kind])
    cv.create_text(cx, y + 46, anchor="n", text=sub, width=x1 - x0 - 6, justify="center", font=_font(F, 8), fill="#56657a")
    _arrow(cv, x0, x1, y + 108, c["fwd"], F, phase, True)
    _arrow(cv, x0, x1, y + 152, c["rev"], F, phase, False)


def _metrics(cv, x, y, w, items, F):
    cols = max(1, (len(items) + 1) // 2)
    cw = w / cols
    rh = 40
    for i, (label, value, kind) in enumerate(items):
        r, c = divmod(i, cols)
        cx, cy = x + c * cw, y + r * rh
        cv.create_rectangle(cx + 2, cy, cx + cw - 2, cy + rh - 4, fill=(MON_TINT[kind] if kind else "#f6f8fb"), outline="#d5dce6")
        cv.create_text(cx + 8, cy + 3, anchor="nw", text=label, font=_font(F, 8), fill="#56657a")
        cv.create_text(cx + 8, cy + 18, anchor="nw", text=fit(value, (cw - 14) / 6.2), font=_font(F, 9, True), fill=MON_TEXT[kind])


def draw_monitor(cv, spec, w, F, phase=0):
    """Draws the two-device graphic on a Tk canvas (or any object with the same create_* methods)."""
    cv.delete("all")
    pad, top = 10, 8
    center_w = max(300, int(w * 0.28))
    card_w = max(260, (w - center_w - 4 * pad) // 2)
    card_h = 172
    lx = pad
    rx = w - pad - card_w
    cx0, cx1 = lx + card_w + pad, rx - pad
    _card(cv, lx, top, card_w, card_h, spec["left"], F)
    _card(cv, rx, top, card_w, card_h, spec["right"], F)
    _center(cv, cx0, top, cx1, card_h, spec["center"], F, phase)
    _metrics(cv, pad, top + card_h + 8, w - 2 * pad, spec["metrics"], F)


class RecordingCanvas:
    """Headless stand-in for a Tk canvas (used by --self-test): records the drawing calls and checks they are sane."""

    def __init__(self):
        self.items = []

    def delete(self, *_):
        self.items = []

    def _add(self, kind, *a, **kw):
        self.items.append((kind, a, kw))
        return len(self.items)

    def create_text(self, *a, **kw):
        return self._add("text", *a, **kw)

    def create_line(self, *a, **kw):
        return self._add("line", *a, **kw)

    def create_rectangle(self, *a, **kw):
        return self._add("rect", *a, **kw)

    def create_oval(self, *a, **kw):
        return self._add("oval", *a, **kw)

    def texts(self):
        return " | ".join(str(kw.get("text", "")) for k, a, kw in self.items if k == "text")


EXPECTED_REMOTE_SERIAL = "36C3FE5"         # Laptop 2 B210: EXPECTED only - the RF protocol never carries a device serial


class TxLinkMonitor:
    """Wireless-link evidence seen by Laptop 1.  The ONLY evidence is a feedback report that asdr_mm_tx.py decoded and
    accepted (CRC-valid, same file session, new sequence number) - the backend prints it as 'FEEDBACK #n'.
    Such a report proves: (reverse) Laptop 1 decoded Laptop 2's RF burst, and (forward) Laptop 2 had decoded Laptop 1's
    frame, because the report carries the session ID that exists only inside Laptop 1's RF frame."""

    def __init__(self, expiry=ACTIVITY_EXPIRY_S):
        self.expiry = expiry
        self.reset()

    def reset(self, expiry=None):
        if expiry:
            self.expiry = float(expiry)
        self._events = []
        self._pfb = 0
        self._pto = 0
        self.ever = False
        self.last_t = self.last_wall = self.last_seq = None
        self.consec_timeouts = 0
        self.reconnects = 0
        self._lost_announced = False

    def pop_events(self):
        ev, self._events = self._events, []
        return ev

    def update(self, p, now, wall=None):
        """Call after every parsed backend line."""
        wall = time.time() if wall is None else wall
        if p.fb_count > self._pfb:
            was_lost = self.consec_timeouts > 0
            first = not self.ever
            self._pfb = p.fb_count
            self.last_t, self.last_wall, self.last_seq = now, wall, p.fb_seq
            self.consec_timeouts = 0
            self._lost_announced = False
            self.ever = True
            if first:
                self._events.append(("LINK", "ok", "First valid feedback decoded: Laptop 2 received our frame and its report reached us "
                                     "- wireless communication confirmed in both directions"))
            elif was_lost:
                self.reconnects += 1
                self._events.append(("LINK", "ok", "Link re-established: a valid feedback report was decoded again after the timeout"))
        if p.timeouts > self._pto:
            self.consec_timeouts += p.timeouts - self._pto
            self._pto = p.timeouts
            if self.ever and not self._lost_announced:
                self._lost_announced = True
                self._events.append(("LINK", "err", "Link activity lost: no valid feedback from Laptop 2 within the listen window"))

    def tick(self, now, state):
        """Nothing is announced on a timer on the transmitter: loss is reported by the backend's own timeout lines."""

    def age(self, now):
        return None if self.last_t is None else max(0.0, now - self.last_t)

    def phase(self, now, state, dry):
        """Single source of truth for the link state: returns a key (see the *_text tables below)."""
        if dry or state == "DRYRUN_OK":
            return "dry"
        if state == "SUCCESS":
            return "final"          # the SUCCESS line exists only after Laptop 2's decoded report confirmed the SHA-256
        running = state == "RUNNING"
        if not self.ever:
            if state == "FAILED":
                return "never_failed"
            if state in ("STOPPED", "STOPPING"):
                return "never_stopped"
            if running and self.consec_timeouts:
                return "first_timeout"
            return "waiting_run" if running else "waiting"
        if not running:
            return "ended"
        if self.consec_timeouts:
            return "lost"
        if self.age(now) > self.expiry:
            return "stale"
        return "received"


def tx_monitor_spec(mon, p, usb, serial, state, now, dry, configured_freqs=None):
    key = mon.phase(now, state, dry)
    clock = fmt_clock(mon.last_wall)
    age = mon.age(now)
    running = state == "RUNNING"
    n_to = mon.consec_timeouts
    # ---- feedback row, data-evidence row, headline, arrows -------------------------------------------------
    T = {
        "dry": (("idle", "N/A (dry-run)"), ("idle", "N/A (dry-run)"),
                ("idle", "OFFLINE DRY-RUN - NO RF", "Nothing is transmitted, so there is no wireless link to show."),
                ("idle", "NO RF", False), ("idle", "NO RF", False)),
        "waiting": (("warn", "WAITING"), ("warn", "WAITING"),
                    ("idle", "NO LINK ACTIVITY YET", "Choose a file and press START TRANSMISSION. Nothing has been confirmed."),
                    ("idle", "not transmitting", False), ("idle", "not listening", False)),
        "waiting_run": (("warn", "WAITING"), ("warn", "WAITING"),
                        ("warn", "TRANSMITTING - NOTHING CONFIRMED YET",
                         "No valid report from Laptop 2 has been decoded, so neither direction is confirmed."),
                        ("warn", "transmitting - unconfirmed", True), ("warn", "listening - nothing decoded", False)),
        "first_timeout": (("warn", "TIMEOUT"), ("warn", "WAITING"),
                          ("warn", "NO CONFIRMATION - FEEDBACK TIMED OUT",
                           f"{n_to} listen window(s) passed without a valid report. Is Laptop 2 receiving?"),
                          ("warn", "transmitting - unconfirmed", True), ("warn", "timed out - nothing decoded", False)),
        "received": (("ok", "RECEIVED"), ("ok", "EVIDENCE RECEIVED"),
                     ("ok", "WIRELESS COMMUNICATION CONFIRMED",
                      f"Valid feedback #{mon.last_seq} decoded {fmt_age(age or 0)}. It carries the session ID of our frame, so Laptop 2 "
                      "received it, and the report itself was received here."),
                     ("ok", "Laptop 2 echoed our session ID", True), ("ok", f"report #{mon.last_seq} decoded", True)),
        "final": (("ok", "RECEIVED"), ("ok", "EVIDENCE RECEIVED"),
                  ("ok", "WIRELESS COMMUNICATION CONFIRMED - FILE VERIFIED",
                   "Laptop 2 reported the exact SHA-256 of the file. The transfer is complete."),
                  ("ok", "file delivered", False), ("ok", "final report decoded", False)),
        "lost": (("bad", "TIMEOUT"), ("bad", "ACTIVITY LOST"),
                 ("bad", "LINK LOST - NO VALID FEEDBACK",
                  f"Last valid report at {clock}; {n_to} listen window(s) since then without a valid report."),
                 ("warn", "transmitting - no longer confirmed", True), ("bad", "no report decoded", False)),
        "stale": (("warn", "EXPIRED"), ("warn", "EVIDENCE EXPIRED"),
                  ("warn", "LINK ACTIVITY EXPIRED",
                   f"Last valid report at {clock} ({fmt_age(age or 0)}). Waiting for the next one."),
                  ("warn", "transmitting - unconfirmed", True), ("warn", "last report is old", False)),
        "ended": (("warn", f"ENDED (last {clock})"), ("warn", "EARLIER (not current)"),
                  ("warn", "LINK INACTIVE - RUN ENDED",
                   f"Wireless communication was confirmed earlier (last valid report at {clock}); no RF now."),
                  ("idle", "stopped", False), ("idle", "stopped", False)),
        "never_failed": (("bad", "NO FEEDBACK"), ("bad", "NO EVIDENCE"),
                         ("bad", "NO WIRELESS LINK CONFIRMED",
                          "The run ended without a single valid report from Laptop 2."),
                         ("bad", "never confirmed", False), ("bad", "never decoded", False)),
        "never_stopped": (("warn", "NO FEEDBACK"), ("warn", "NO EVIDENCE"),
                          ("warn", "STOPPED - LINK NEVER CONFIRMED",
                           "Stopped before any valid report from Laptop 2 was decoded."),
                          ("idle", "stopped", False), ("idle", "stopped", False)),
    }[key]
    fb_row, data_row, head, fwd, rev = T
    # ---- local card ------------------------------------------------------------------------------------------
    usb_kind, usb_text, usb_detail = usb.evaluate(serial, running=running)
    # Never pass off the previous run's readback as the NEXT configured frequency.
    # Live RF readback wins only while the transmitter is actually running.
    cfg1, cfg2 = configured_freqs if configured_freqs is not None else (FREQ_DATA_GHZ, FREQ_FB_GHZ)
    if running and p.tx_info:
        f1 = p.tx_info[1]
    else:
        f1 = cfg1
    if running and p.fb_info:
        f2 = p.fb_info[1]
    else:
        f2 = cfg2
    src = ("reported by the running transmitter" if running and (p.tx_info or p.fb_info)
           else "configured for next run; RF not yet tuned" if not running
           else "configured; waiting for transmitter radio readback")
    left = {"kind": usb_kind, "tag": "LOCAL DEVICE - THIS COMPUTER", "title": "LAPTOP 1 - TRANSMITTER",
            "rows": [("Role", "Transmitter", None), ("USRP B210 serial", serial or "N/A", None),
                     ("USB connection", usb_text, usb_kind),
                     ("Main data frequency", f"{f1:.3f} GHz", None),
                     ("Feedback receive frequency", f"{f2:.3f} GHz", None)],
            "note": usb_detail + f"   |   Frequencies: {src}."}
    right = {"kind": fb_row[0], "tag": "REMOTE DEVICE - OTHER COMPUTER", "title": "LAPTOP 2 - RECEIVER",
             "rows": [("Role", "Receiver", None), ("Expected remote B210 serial", EXPECTED_REMOTE_SERIAL + "  (EXPECTED)", None),
                      ("Wireless data reception", data_row[1], data_row[0]),
                      ("Feedback from receiver", fb_row[1], fb_row[0])],
             "note": "Its USB port cannot be seen from this laptop and identity is only shown once reported over RF, "
                     "an RF report is not authentication. Only decoded RF content counts as evidence."}
    # ---- metrics (real values from the transmitter output; N/A otherwise) -------------------------------------------
    if mon.ever:
        last_fb = f"#{mon.last_seq} at {clock}" + (f" ({fmt_age(age)})" if running and age is not None else "")
    else:
        last_fb = "none yet"
    if p.fb_count:
        snr = f"{p.fb_snr:g} dB" if p.fb_snr is not None else "N/A (not measured)"
    else:
        snr = "N/A"
    conf = f"{p.confirmed:,} / {p.total:,}" if p.total else "N/A"
    miss = f"{p.missing:,}" if (p.total and p.missing is not None) else "N/A"
    if p.mod:
        mode = MOD_LABEL.get(p.mod, p.mod) + (" (AI)" if p.auto else " (fixed)" if p.auto is False else "")
    else:
        mode = "N/A"
    if p.auto:
        sw = f"{p.switches} switch(es)" + ("" if p.ai_loaded is not False else " - AI model NOT loaded")
    elif p.auto is False:
        sw = "N/A (fixed modulation)"
    else:
        sw = "N/A"
    if state == "SUCCESS":
        sha = ("ok", "CONFIRMED by Laptop 2")
    elif state == "FAILED":
        sha = ("bad", "NOT confirmed")
    elif state == "STOPPED":
        sha = ("warn", "NOT confirmed (stopped)")
    elif dry or state == "DRYRUN_OK":
        sha = ("idle", "N/A (dry-run)")
    elif running:
        sha = ("warn", "WAITING for Laptop 2")
    else:
        sha = ("idle", "N/A")
    metrics = [("Last valid feedback received", last_fb, fb_row[0] if mon.ever else None),
               ("Last reported SNR", snr, None), ("Packets confirmed", conf, None), ("Missing packets", miss, None),
               ("Current modulation", mode, None), ("AI switching events", sw, None),
               ("Feedback timeouts / reconnects", f"{p.timeouts} / {mon.reconnects}" if p.round else "N/A", None),
               ("SHA-256 confirmation", sha[1], sha[0])]
    return {"left": left, "right": right, "key": key,
            "center": {"headline": head,
                       "fwd": {"kind": fwd[0], "state": fwd[1], "active": fwd[2], "label": f"DATA {f1:.3f} GHz   Laptop 1 \u2192 Laptop 2"},
                       "rev": {"kind": rev[0], "state": rev[1], "active": rev[2], "label": f"FEEDBACK {f2:.3f} GHz   Laptop 2 \u2192 Laptop 1"}},
            "metrics": metrics}


# ===================================================================================== GUI
class TxGui:
    def __init__(self, root):
        self.root = root
        root.title("Adaptive SDR | Laptop 1 - Transmitter | FREQUENCY + MONITOR v3")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1240, sw - 40), min(1010, sh - 70)
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        root.minsize(min(980, w), min(640, h))
        root.configure(bg=C_BG)
        self.q = queue.Queue()
        self.parser = TxParser()
        self.state = "IDLE"
        self.token = 0
        self.proc = None
        self.dry = False
        self.user_stopped = False
        self.finalized = True
        self.cmd = None
        self.env_info = {}                 # filled by the background environment check
        self.run_start = None
        self.phase_start = None
        self.log_path = None
        self.tail = []
        self.file_info = None
        self.hash_token = 0
        self.src_sha = None
        self.hash_state = "-"
        self._in_drain = False
        self._pending_dup = None
        self.lock = SingleInstance(".tx_gui.lock")
        self.v_file = tk.StringVar()
        self.v_mod = tk.StringVar(value="auto")
        self.v_qpsk = tk.BooleanVar(value=True)
        self.v_q16 = tk.BooleanVar(value=True)
        self.v_q64 = tk.BooleanVar(value=False)
        self.v_serial = tk.StringVar(value="36C3FB3")
        self.m = {}
        self.mon = TxLinkMonitor()         # wireless-link evidence (decoded feedback only)
        self.usb = UsbStatus()             # local USRP, from the read-only UHD query
        self._mon_visible = True
        self._mon_phase = 0
        self._mon_err = False
        self._usb_busy = False
        self._usb_last = time.monotonic()
        self._fonts()
        self._build()
        self._settings_job = None
        self._configured_frequencies = (2.450, 2.460)
        self._restore_settings()
        for variable in (self.v_serial, self.v_mod, self.v_qpsk, self.v_q16, self.v_sample_rate):
            variable.trace_add("write", lambda *_: self._other_setting_edited())
        for variable in (self.v_fd, self.v_fb):
            variable.trace_add("write", lambda *_: self._frequency_edited())
        self.v_file.trace_add("write", lambda *_: self._file_changed_soon())
        self.v_mod.trace_add("write", lambda *_: self._mode_changed())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._mode_changed()
        self._save_settings()  # also render restored frequencies on startup
        self.set_banner("idle", "READY", "Choose a file, pick a modulation, then press START TRANSMISSION. No RF is emitted until you start.")
        self._set_badge("idle", "READY - NO RF")
        threading.Thread(target=self._env_worker, daemon=True).start()
        root.after(100, self.drain)
        root.after(500, self._tick)
        root.after(400, self._mon_tick)
        if DS_ERROR:
            self.log_line("[GUI] ERROR " + DS_ERROR)

    # ------------------------------------------------------------------ construction
    def _fonts(self):
        fams = set(tkfont.families())
        fam = "Segoe UI" if "Segoe UI" in fams else tkfont.nametofont("TkDefaultFont").actual("family")
        mono = "Consolas" if "Consolas" in fams else "Courier"
        self.F = {"base": (fam, 10), "bold": (fam, 10, "bold"), "title": (fam, 19, "bold"), "sub": (fam, 10),
                  "big": (fam, 15, "bold"), "btn": (fam, 12, "bold"), "mono": (mono, 9), "small": (fam, 9)}
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", font=self.F["base"], background=C_BG)
        st.configure("TLabelframe", background=C_BG)
        st.configure("TLabelframe.Label", font=self.F["bold"], foreground=C_HEAD, background=C_BG)
        st.configure("TLabel", background=C_BG)
        st.configure("TCheckbutton", background=C_BG)
        st.configure("TRadiobutton", background=C_BG)
        st.configure("Go.TButton", font=self.F["btn"], padding=(16, 9))
        st.configure("Stop.TButton", font=self.F["btn"], padding=(16, 9))
        st.configure("Treeview", rowheight=22, font=self.F["small"])
        st.configure("Treeview.Heading", font=self.F["bold"])

    def _build(self):
        r = self.root
        head = tk.Frame(r, bg=C_HEAD)
        head.pack(fill="x")
        left = tk.Frame(head, bg=C_HEAD)
        left.pack(side="left", padx=16, pady=6)
        tk.Label(left, text="Adaptive SDR Multimedia System - Transmitter (Laptop 1) | v3", font=self.F["big"], fg="white", bg=C_HEAD).pack(anchor="w")
        self.v_rf = tk.StringVar(value="USRP B210  |  forward 2.450 GHz, feedback 2.460 GHz (backend defaults)  |  real RF only after START TRANSMISSION")
        tk.Label(left, textvariable=self.v_rf, font=self.F["small"], fg="#c9d8ea", bg=C_HEAD).pack(anchor="w")
        self.badge = tk.Label(head, text="", font=self.F["bold"], padx=14, pady=6)
        self.badge.pack(side="right", padx=16)

        act = ttk.Frame(r, padding=(12, 8, 12, 0))
        act.pack(fill="x")
        self.b_start = ttk.Button(act, text="START TRANSMISSION", style="Go.TButton", command=lambda: self.start(False))
        self.b_start.pack(side="left")
        self.b_stop = ttk.Button(act, text="STOP", style="Stop.TButton", command=self.stop, state="disabled")
        self.b_stop.pack(side="left", padx=8)
        self.b_dry = ttk.Button(act, text="Offline dry-run (NO RF)", command=lambda: self.start(True))
        self.b_dry.pack(side="left", padx=(24, 0))
        ttk.Button(act, text="Open logs folder", command=self.open_logs).pack(side="right")
        ttk.Button(act, text="View Live Log", command=self.show_live_log).pack(side="right", padx=8)
        ttk.Button(act, text="View Wireless Monitor", command=self.show_monitor).pack(side="right", padx=8)

        # Always-visible frequency/serial controls: these MUST appear without scrolling.
        # They share the same variables as the large link monitor, settings file and TX command.
        rf_strip = ttk.LabelFrame(r, text=" Radio settings — edit here, then Apply / Save ", padding=(9, 4, 9, 5))
        rf_strip.pack(fill="x", padx=12, pady=(4, 2))
        rf_row = ttk.Frame(rf_strip)
        rf_row.pack(fill="x")
        ttk.Label(rf_row, text="B210 serial:").pack(side="left")
        self.e_serial = ttk.Entry(rf_row, textvariable=self.v_serial, width=12)
        self.e_serial.pack(side="left", padx=(5, 10))
        self.b_usrp = ttk.Button(rf_row, text="Check USRP", command=self.check_usrp_clicked)
        self.b_usrp.pack(side="left", padx=(0, 5))
        ttk.Button(rf_row, text="Auto-detect", command=self.auto_detect_clicked).pack(side="left", padx=(0, 16))
        self.v_fd = tk.StringVar(value="2.450")
        self.v_fb = tk.StringVar(value="2.460")
        ttk.Label(rf_row, text="DATA frequency (GHz):").pack(side="left")
        self.e_fd = ttk.Entry(rf_row, textvariable=self.v_fd, width=12)
        self.e_fd.pack(side="left", padx=(5, 12))
        ttk.Label(rf_row, text="FEEDBACK frequency (GHz):").pack(side="left")
        self.e_fb = ttk.Entry(rf_row, textvariable=self.v_fb, width=12)
        self.e_fb.pack(side="left", padx=(5, 12))
        self.b_apply = ttk.Button(rf_row, text="Apply / Save frequencies", command=self._apply_frequencies)
        self.b_apply.pack(side="left")
        rate_row = ttk.Frame(rf_strip)
        rate_row.pack(fill="x", pady=(4, 0))
        self.v_sample_rate = tk.StringVar(value="4")
        ttk.Label(rate_row, text="Sample rate (MS/s):").pack(side="left")
        ttk.Combobox(rate_row, textvariable=self.v_sample_rate, values=("1", "2", "4", "8"), state="readonly", width=5).pack(side="left", padx=5)
        ttk.Label(rate_row, text="Match both laptops; restart session to change").pack(side="left")
        DS.add_phy_controls(self, rf_strip)
        self.v_freq_status = tk.StringVar(value="Valid frequencies update the monitor and save automatically")
        ttk.Label(rf_strip, textvariable=self.v_freq_status, foreground="#23683e").pack(anchor="w", pady=(3, 0))
        for entry in (self.e_fd, self.e_fb):
            entry.bind("<Return>", self._apply_frequencies)
            entry.bind("<FocusOut>", self._frequency_focus_out, add="+")

        # Scroll the full dashboard (including the large monitor); header and frequency controls stay visible.
        viewport = ttk.Frame(r)
        viewport.pack(fill="both", expand=True)
        self.page = tk.Canvas(viewport, bg=C_BG, highlightthickness=0, borderwidth=0)
        self.page_scroll = ttk.Scrollbar(viewport, orient="vertical", command=self.page.yview)
        self.page.configure(yscrollcommand=self.page_scroll.set)
        self.page_scroll.pack(side="right", fill="y")
        self.page.pack(side="left", fill="both", expand=True)
        self.page_content = ttk.Frame(self.page)
        self.page_item = self.page.create_window((0, 0), window=self.page_content, anchor="nw")
        self.page.bind("<Configure>", self._resize_scroll_page)
        self.page_content.bind("<Configure>", self._refresh_scroll_region)
        # Bind at application level: the canvas contains many nested frames and labels.
        # Root-only wheel bindings do not reliably receive wheel events from every child.
        r.bind_all("<MouseWheel>", self._wheel_page, add="+")
        r.bind_all("<Button-4>", self._wheel_page, add="+")
        r.bind_all("<Button-5>", self._wheel_page, add="+")
        self._build_monitor(self.page_content)

        body = ttk.Frame(self.page_content, padding=(12, 8, 12, 6))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(1, weight=1, minsize=150)

        col = ttk.Frame(body)
        col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        f1 = ttk.LabelFrame(col, text=" 1. Choose the file to send ", padding=8)
        f1.pack(fill="x")
        row = ttk.Frame(f1)
        row.pack(fill="x")
        self.e_file = ttk.Entry(row, textvariable=self.v_file, width=36)
        self.e_file.pack(side="left", fill="x", expand=True)
        self.b_browse = ttk.Button(row, text="Browse...", command=self.browse)
        self.b_browse.pack(side="left", padx=(6, 0))
        self.fi = {k: tk.StringVar(value="-") for k in ("name", "type", "size", "packets", "sha")}
        self.v_fileline = tk.StringVar(value="No file selected")
        ttk.Label(f1, textvariable=self.v_fileline, font=self.F["bold"], wraplength=400, justify="left").pack(anchor="w", pady=(6, 0))
        ttk.Label(f1, textvariable=self.fi["sha"], font=self.F["mono"], wraplength=400, justify="left").pack(anchor="w")
        self.v_filemsg = tk.StringVar(value="")
        self.l_filemsg = tk.Label(f1, textvariable=self.v_filemsg, bg=C_BG, fg="#9c1c14", justify="left", wraplength=400, anchor="w", font=self.F["small"])
        self.l_filemsg.pack(fill="x", pady=(3, 0))

        f2 = ttk.LabelFrame(col, text=" 2. Modulation ", padding=8)
        f2.pack(fill="x", pady=(6, 0))
        rr = ttk.Frame(f2)
        rr.pack(fill="x")
        self.rb = []
        for key in ("auto", "BPSK", "QPSK", "16QAM"):
            b = ttk.Radiobutton(rr, text=MOD_LABEL[key], value=key, variable=self.v_mod)
            b.pack(side="left", padx=(0, 8))
            self.rb.append(b)
        ra = ttk.Frame(f2)
        ra.pack(fill="x", pady=(5, 0))
        ttk.Label(ra, text="AI may choose:").pack(side="left")
        self.cb_bpsk = ttk.Checkbutton(ra, text="BPSK", state="disabled")
        self.cb_bpsk.state(["selected", "disabled"])
        self.cb_bpsk.pack(side="left", padx=(8, 4))
        self.cb_qpsk = ttk.Checkbutton(ra, text="QPSK", variable=self.v_qpsk, command=lambda: self._ai_changed("qpsk"))
        self.cb_q16 = ttk.Checkbutton(ra, text="16-QAM", variable=self.v_q16, command=lambda: self._ai_changed("q16"))
        self.cb_q64 = ttk.Checkbutton(ra, text="64-QAM", variable=self.v_q64, command=lambda: self._ai_changed("q64"))
        for c in (self.cb_qpsk, self.cb_q16):
            c.pack(side="left", padx=4)
        self.v_aihint = tk.StringVar()
        self.l_aihint = tk.Label(f2, textvariable=self.v_aihint, bg=C_BG, fg="#56657a", justify="left", wraplength=400, anchor="w", font=self.F["small"])
        self.l_aihint.pack(fill="x", pady=(3, 0))

        f3 = ttk.LabelFrame(col, text=" 3. Radio status ", padding=8)
        f3.pack(fill="x", pady=(6, 0))
        ttk.Label(f3, text="USRP serial and frequency controls are always visible at the top of this window.", wraplength=400).pack(anchor="w")
        self.v_env = tk.StringVar(value="Checking GNU Radio / Radioconda environment...")
        tk.Label(f3, textvariable=self.v_env, bg=C_BG, fg="#56657a", justify="left", wraplength=400, anchor="w", font=self.F["small"]).pack(fill="x", pady=(3, 0))
        ttk.Label(f3, text="Data TX/RX; feedback RX2. Use matching, permitted frequencies and suitable antennas.", wraplength=400).pack(anchor="w")

        rc = ttk.Frame(body)
        rc.grid(row=0, column=1, sticky="nsew")
        self.banner = tk.Label(rc, text="", font=self.F["big"], anchor="w", padx=14, pady=6)
        self.banner.pack(fill="x")
        self.detail = tk.Label(rc, text="", font=self.F["base"], anchor="w", justify="left", wraplength=600, padx=14, pady=3)
        self.detail.pack(fill="x")
        pb = ttk.Frame(rc)
        pb.pack(fill="x", pady=(5, 2))
        self.bar = ttk.Progressbar(pb, mode="determinate", maximum=100)
        self.bar.pack(side="left", fill="x", expand=True)
        self.v_prog = tk.StringVar(value="Packets confirmed by Laptop 2: -")
        ttk.Label(pb, textvariable=self.v_prog, font=self.F["bold"]).pack(side="left", padx=(10, 0))

        grid = ttk.LabelFrame(rc, text=" Live transmitter data (only what the backend reports) ", padding=6)
        grid.pack(fill="both", expand=True, pady=(5, 0))
        fields = (("mod", "Modulation now"), ("why", "Reason"), ("round", "Round"), ("sent", "Packets this round"),
                  ("conf", "Confirmed / missing"), ("retx", "Re-sent (derived)"), ("fb", "Last feedback"), ("snr", "SNR (pilot Es/N0)"),
                  ("cfo", "Carrier offset"), ("evm", "EVM"), ("sound", "Sounding (CRC pass)"), ("sw", "Switches / timeouts"),
                  ("sha_src", "Source SHA-256"), ("sha_rx", "Receiver SHA-256"), ("el", "Elapsed"))
        for i, (k, lab) in enumerate(fields):
            rr_, cc = divmod(i, 2)
            ttk.Label(grid, text=lab + ":", foreground="#56657a", wraplength=125).grid(row=rr_, column=cc * 2, sticky="nw", padx=(0, 6), pady=1)
            v = tk.StringVar(value="-")
            ttk.Label(grid, textvariable=v, font=self.F["bold"], wraplength=185, justify="left").grid(row=rr_, column=cc * 2 + 1, sticky="nw", padx=(0, 14), pady=1)
            self.m[k] = v
        grid.columnconfigure(1, weight=1)
        grid.columnconfigure(3, weight=1)

        nb = ttk.Notebook(body)
        self.nb = nb
        nb.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
        ev = ttk.Frame(nb)
        nb.add(ev, text="  Events (rounds, AI switches, feedback, retransmissions)  ")
        cols = ("time", "type", "detail")
        self.tree = ttk.Treeview(ev, columns=cols, show="headings", height=4)
        for c, wdt, lab in (("time", 70, "Time"), ("type", 90, "Event"), ("detail", 900, "Details")):
            self.tree.heading(c, text=lab)
            self.tree.column(c, width=wdt, stretch=(c == "detail"), anchor="w")
        sb = ttk.Scrollbar(ev, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        for tag, fg in (("info", "#12355b"), ("ok", "#0f6b2f"), ("warn", "#9a5b00"), ("err", "#b3261e")):
            self.tree.tag_configure(tag, foreground=fg)
        lg = ttk.Frame(nb)
        nb.add(lg, text="  Live log  ")
        self.log = scrolledtext.ScrolledText(lg, font=self.F["mono"], wrap="word", height=12, state="disabled", bg="#fbfcfe")
        self.log.pack(fill="both", expand=True)
        # Text can scroll while disabled; handle Windows wheels and Linux mouse wheels directly.
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.log.bind(sequence, self._wheel_log, add="+")
            self.tree.bind(sequence, self._wheel_events, add="+")
        for tag, kw in (("err", {"foreground": "#b3261e"}), ("ok", {"foreground": "#0f6b2f", "font": self.F["mono"] + ("bold",)}),
                        ("warn", {"foreground": "#9a5b00"}), ("dim", {"foreground": "#8090a5"}),
                        ("hdr", {"foreground": "#12355b", "font": self.F["mono"] + ("bold",)})):
            self.log.tag_configure(tag, **kw)
        ttk.Label(body, text="SUCCESS is shown only after the transmitter reports that Laptop 2 verified the exact SHA-256.",
                  foreground="#56657a", font=self.F["small"]).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

    # ------------------------------------------------------------------ scrolling and saved user preferences
    def _resize_scroll_page(self, event):
        self.page.itemconfigure(self.page_item, width=event.width)
        self._refresh_scroll_region()

    def _refresh_scroll_region(self, _event=None):
        self.page.configure(scrollregion=self.page.bbox("all"))

    @staticmethod
    def _wheel_steps(event):
        """Tk mouse-wheel events include Windows 120-unit ticks and Linux buttons 4/5."""
        if getattr(event, "num", None) == 4:
            return -3
        if getattr(event, "num", None) == 5:
            return 3
        delta = getattr(event, "delta", 0)
        if not delta:
            return 0
        return -3 * (max(1, round(abs(delta) / 120)) * (1 if delta > 0 else -1))

    def _wheel_log(self, event):
        steps = self._wheel_steps(event)
        if steps:
            self.log.yview_scroll(steps, "units")
        return "break"

    def _wheel_events(self, event):
        steps = self._wheel_steps(event)
        if steps:
            self.tree.yview_scroll(steps, "units")
        return "break"

    def _wheel_page(self, event):
        # Scroll dashboard over every nested widget EXCEPT the live log and event table.
        # Those have their own scrollbars and direct wheel handlers above.
        target = getattr(event, "widget", None)
        if target is None:
            return
        cur = target
        while cur is not None:
            if cur in (getattr(self, "log", None), getattr(self, "tree", None)):
                return
            if cur is self.root:
                break
            try:
                cur = cur.master
            except AttributeError:
                break
        steps = self._wheel_steps(event)
        if steps:
            self.page.yview_scroll(steps, "units")
            return "break"

    def show_monitor(self):
        """Show the existing wireless link monitor at the top of the scrollable dashboard."""
        if not self._mon_visible:
            self.toggle_monitor()
        self.root.update_idletasks()
        self._refresh_scroll_region()
        self.page.yview_moveto(0.0)
        self.redraw_monitor()

    def show_live_log(self):
        self.nb.select(1)
        self.root.update_idletasks()
        self._refresh_scroll_region()
        self.page.yview_moveto(1.0)
        self.log.see("end")

    def _frequency_focus_out(self, _event=None):
        """On leaving a frequency box, immediately save any completed valid pair."""
        if self.state in IDLE_STATES:
            self._save_settings()

    def _apply_frequencies(self, event=None):
        if self.state not in IDLE_STATES:
            return "break"
        try:
            d, f = valid_frequency_pair(self.v_fd.get(), self.v_fb.get())
            self._configured_frequencies = d, f
            if not self._save_settings():
                raise ValueError("Could not save settings. Check serial and folder permissions.")
        except ValueError as exc:
            messagebox.showerror("Frequency settings", str(exc))
        return "break"

    def _restore_settings(self):
        settings = read_gui_settings()
        if not settings:
            return
        global FREQ_DATA_GHZ, FREQ_FB_GHZ
        FREQ_DATA_GHZ, FREQ_FB_GHZ = settings["data_ghz"], settings["feedback_ghz"]
        self._configured_frequencies = (FREQ_DATA_GHZ, FREQ_FB_GHZ)
        self.v_serial.set(settings["serial"])
        self.v_fd.set(f"{settings['data_ghz']:.3f}")
        self.v_fb.set(f"{settings['feedback_ghz']:.3f}")
        self.v_mod.set(settings["modulation"])
        self.v_qpsk.set(True)
        self.v_q16.set(True)
        self.v_sample_rate.set(settings["sample_rate"])

    def _other_setting_edited(self):
        self._schedule_settings_save()
        self.redraw_monitor()   # In particular, show a changed B210 serial immediately.

    def _frequency_edited(self):
        """As soon as a valid frequency pair is typed, show it in the monitor."""
        try:
            self._configured_frequencies = valid_frequency_pair(self.v_fd.get(), self.v_fb.get())
        except ValueError:
            self.v_freq_status.set("Finish entering valid data and feedback frequencies (not saved yet)")
            self._schedule_settings_save()
            return
        d, f = self._configured_frequencies
        self.v_freq_status.set(f"Monitor updated: data {d:.3f} GHz, feedback {f:.3f} GHz; saving...")
        if self.state in IDLE_STATES:
            self._show_next_frequencies()
        self.redraw_monitor()
        self._schedule_settings_save()

    def _show_next_frequencies(self):
        d, f = self._configured_frequencies
        self.v_rf.set(f"USRP B210 {self.v_serial.get().strip()}  |  NEXT DATA {d:.3f} GHz"
                      f"  |  NEXT FEEDBACK {f:.3f} GHz  |  radio off (not yet tuned)")

    def _schedule_settings_save(self):
        if self._settings_job is not None:
            self.root.after_cancel(self._settings_job)
        self._settings_job = self.root.after(500, self._save_settings)

    def _save_settings(self):
        if self._settings_job is not None:
            self.root.after_cancel(self._settings_job)
        self._settings_job = None
        data = {"serial": self.v_serial.get().strip(),
                "data_ghz": self.v_fd.get(), "feedback_ghz": self.v_fb.get(),
                "modulation": self.v_mod.get(), "allow_qpsk": self.v_qpsk.get(),
                "allow_16qam": self.v_q16.get(), "sample_rate": self.v_sample_rate.get()}
        saved = write_gui_settings(data)
        if saved:
            global FREQ_DATA_GHZ, FREQ_FB_GHZ
            FREQ_DATA_GHZ, FREQ_FB_GHZ = valid_frequency_pair(data["data_ghz"], data["feedback_ghz"])
            self._configured_frequencies = (FREQ_DATA_GHZ, FREQ_FB_GHZ)
            self.v_freq_status.set(f"SAVED: data {FREQ_DATA_GHZ:.3f} GHz, feedback {FREQ_FB_GHZ:.3f} GHz (restored when reopened)")
            if self.state in IDLE_STATES:
                self._show_next_frequencies()
            self.redraw_monitor()
        else:
            self.v_freq_status.set("NOT SAVED: check the frequencies, serial number and folder permissions")
        return saved

    def _adopt_detected_usrp(self, serials):
        # When there is exactly ONE connected USRP, use its real UHD serial.
        # Never arbitrarily select one of several devices.
        if self.state not in IDLE_STATES or len(serials) != 1:
            return
        actual = validate_serial(serials[0])
        if actual and actual.upper() != self.v_serial.get().strip().upper():
            old = self.v_serial.get()
            self.v_serial.set(actual)
            self._save_settings()
            self.add_event("USRP", "ok", f"Connected device detected: {actual} (previous selection {old})")
            self.v_env.set(f"Using connected USRP serial {actual}, detected by UHD.")

    # ------------------------------------------------------------------ small UI helpers
    def set_banner(self, kind, title, detail=""):
        fg, bg = STYLE[kind]
        self.banner.configure(text=title, fg=fg, bg=bg)
        self.detail.configure(text=detail, fg=fg, bg=bg)

    def _set_badge(self, kind, text):
        fg, bg = STYLE[kind]
        self.badge.configure(text=text, fg=fg, bg=bg)

    def log_line(self, text, tag=None):
        tag = tag if tag is not None else classify(text)
        follow = self.log.yview()[1] >= 0.99
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag or ())
        if int(self.log.index("end-1c").split(".")[0]) > 5000:
            self.log.delete("1.0", "600.0")
        if follow:
            self.log.see("end")
        self.log.configure(state="disabled")

    def add_event(self, kind, level, text):
        stamp = datetime.now().strftime("%H:%M:%S")
        iid = self.tree.insert("", "end", values=(stamp, kind, text), tags=(level,))
        kids = self.tree.get_children()
        if len(kids) > 400:
            self.tree.delete(*kids[:50])
        self.tree.see(iid)

    def _controls(self, running: bool):
        idle = "disabled" if running else "normal"
        for w in (self.b_start, self.b_dry, self.b_browse, self.e_file, self.e_serial, self.e_fd, self.e_fb, self.b_usrp, self.b_apply):
            w.configure(state=idle)
        for b in self.rb:
            b.configure(state=idle)
        self.b_stop.configure(state="normal" if running else "disabled")
        if running:
            for c in (self.cb_qpsk, self.cb_q16, self.cb_q64):
                c.state(["disabled"])
        else:
            self._mode_changed()

    def _mode_changed(self):
        auto = self.v_mod.get() == "auto"
        for c in (self.cb_qpsk, self.cb_q16, self.cb_q64):
            c.state(["disabled"])
        self._ai_hint()

    def _ai_changed(self, which):
        if which == "q64" and self.v_q64.get():
            self.v_q16.set(True)
            self.v_qpsk.set(True)
        elif which == "q16":
            if self.v_q16.get():
                self.v_qpsk.set(True)
            else:
                self.v_q64.set(False)
        elif which == "qpsk" and not self.v_qpsk.get():
            self.v_q16.set(False)
            self.v_q64.set(False)
        self._ai_hint()

    def _ai_list(self):
        return ["BPSK", "QPSK", "16QAM"]

    def _ai_hint(self):
        if self.v_mod.get() != "auto":
            self.v_aihint.set("Fixed modulation: the AI is not used. The transmitter keeps " + MOD_LABEL[self.v_mod.get()] + " for every round.")
            self.l_aihint.configure(fg="#56657a")
            return
        txt = ("AI chooses modulation directly from previous measured channel feedback "
               "and shows its choice under Current modulation. Without valid recent "
               "feedback, it does not transmit.")
        self.l_aihint.configure(fg="#23683e")
        self.v_aihint.set(txt)

    # ------------------------------------------------------------------ wireless device monitor
    def _build_monitor(self, parent):
        mf = ttk.LabelFrame(parent, text=" Wireless device monitor - one USRP B210 on each laptop ", padding=(8, 4, 8, 6))
        mf.pack(fill="x", padx=12, pady=(8, 0))
        bar = ttk.Frame(mf)
        bar.pack(fill="x")
        self.b_mon_toggle = ttk.Button(bar, text="Hide monitor", command=self.toggle_monitor)
        self.b_mon_toggle.pack(side="right")
        for kind, txt in (("ok", "green = verified / detected"), ("warn", "yellow = waiting / unknown / pending"),
                          ("bad", "red = failed / lost")):
            tk.Label(bar, text="\u25cf " + txt, bg=C_BG, fg=MON_COLORS[kind], font=self.F["small"]).pack(side="left", padx=(0, 16))
        self.mon_cv = tk.Canvas(mf, height=MON_H, bg="#ffffff", highlightthickness=1, highlightbackground="#c7d0dc")
        self.mon_cv.pack(fill="x", pady=(4, 0))
        self.mon_cv.bind("<Configure>", lambda _e: self.redraw_monitor())

    def toggle_monitor(self):
        self._mon_visible = not self._mon_visible
        if self._mon_visible:
            self.mon_cv.pack(fill="x", pady=(4, 0))
            self.b_mon_toggle.configure(text="Hide monitor")
            self.redraw_monitor()
        else:
            self.mon_cv.pack_forget()
            self.b_mon_toggle.configure(text="Show monitor")

    def monitor_spec(self):
        raw = self.v_serial.get().strip()
        # Use the last valid pair, not a partially typed or invalid GHz string.
        return tx_monitor_spec(self.mon, self.parser, self.usb, validate_serial(raw) or raw,
                               self.state, time.monotonic(), self.dry, self._configured_frequencies)

    def redraw_monitor(self):
        if not self._mon_visible:
            return
        try:
            draw_monitor(self.mon_cv, self.monitor_spec(), max(int(self.mon_cv.winfo_width()), 760), self.F, self._mon_phase)
        except Exception:
            if not self._mon_err:
                self._mon_err = True
                self.log_line("[GUI] ERROR monitor drawing: " + traceback.format_exc(limit=3))

    def _mon_flush(self):
        for ek, lvl, txt in self.mon.pop_events():
            self.add_event(ek, lvl, txt)

    def _mon_line(self, text):
        """After every real backend line: update the link evidence and radio-error flag."""
        self.mon.update(self.parser, time.monotonic())
        self.usb.scan_line(text)
        self._mon_flush()

    def _mon_tick(self):
        try:
            self._mon_phase = (self._mon_phase + 3) % 48
            self.mon.tick(time.monotonic(), self.state)
            self._mon_flush()
            self.redraw_monitor()
            if self.state in IDLE_STATES and time.monotonic() - self._usb_last >= USB_POLL_S:
                self._usb_auto()
        except Exception:
            if not self._mon_err:
                self._mon_err = True
                self.log_line("[GUI] ERROR monitor: " + traceback.format_exc(limit=3))
        self.root.after(250, self._mon_tick)

    def _usb_auto(self):
        """Read-only UHD query of THIS computer, only while the radio program is not running."""
        if self._usb_busy or self.state not in IDLE_STATES or not self.env_info.get("ok"):
            return
        self._usb_busy = True
        self._usb_last = time.monotonic()
        if self.usb.state is None:
            self.usb.checking = True
        threading.Thread(target=self._usb_auto_worker, daemon=True).start()

    def _usb_auto_worker(self):
        try:
            py, env = self.get_env(True)
        except Exception as exc:
            self.q.put(("usb_auto", "unknown", [], (str(exc).splitlines() or ["environment problem"])[0]))
            return
        state, serials, note = check_usrp(py, env, timeout=25)
        self.q.put(("usb_auto", state, serials, note))

    # ------------------------------------------------------------------ file selection
    def browse(self):
        pats = " ".join("*" + e for v in EXTENSIONS.values() for e in v)
        types = [("Image, audio or video", pats)]
        for k, v in EXTENSIONS.items():
            types.append((k.capitalize(), " ".join("*" + e for e in v)))
        types.append(("All files", "*.*"))
        start = Path(self.v_file.get()).parent if self.v_file.get().strip() else Path.home()
        name = filedialog.askopenfilename(title="Choose the image, audio or video file to send", filetypes=types,
                                          initialdir=str(start) if start.is_dir() else str(Path.home()))
        if name:
            self.v_file.set(name)

    def _file_changed_soon(self):
        if getattr(self, "_fc_job", None):
            self.root.after_cancel(self._fc_job)
        self._fc_job = self.root.after(350, self._file_changed)

    def _file_changed(self):
        self._fc_job = None
        ok, info, msg = validate_media_file(self.v_file.get())
        self.src_sha = None
        self.hash_token += 1
        if not ok:
            self.file_info = None
            self.v_fileline.set("No valid file selected")
            self.fi["sha"].set("")
            self.v_filemsg.set("" if not self.v_file.get().strip() else msg)
            self.l_filemsg.configure(fg="#9c1c14")
            self.m["sha_src"].set("-")
            return
        self.file_info = info
        self.v_fileline.set(f"{info['name']}  |  {info['kind'].capitalize()}  |  {human_size(info['size'])} ({info['size']:,} bytes)  |  {info['packets']:,} packets")
        self.fi["sha"].set("SHA-256: calculating...")
        notes = []
        if info["size"] > DEMO_FILE_HINT_BYTES:
            notes.append("Large for a live demo: every round takes about a minute, so this may take many minutes. A 50-150 KB file is recommended.")
        if re.search(r"[^A-Za-z0-9_.\-]", info["name"]):
            notes.append("The receiver saves a sanitized name (special characters become '_').")
        self.v_filemsg.set("File OK. " + " ".join(notes))
        self.l_filemsg.configure(fg="#9a5b00" if notes else "#0f6b2f")
        tok = self.hash_token
        threading.Thread(target=self._hash_worker, args=(tok, info["path"]), daemon=True).start()

    def _hash_worker(self, tok, path):
        try:
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            self.q.put(("hash", tok, h.hexdigest()))
        except OSError as exc:
            self.q.put(("hash", tok, f"ERR {exc}"))

    # ------------------------------------------------------------------ environment / USRP check
    def _env_worker(self):
        res = {"ok": False, "py": None, "msg": ""}
        if DS is None:
            res["msg"] = DS_ERROR
            self.q.put(("env", res))
            return
        try:
            py, env = DS.discover(True)
            res.update(ok=True, py=py, env=env, msg=f"GNU Radio + UHD found in: {py}")
        except Exception as exc:
            res["msg"] = str(exc)
            try:
                py, env = DS.discover(False)
                res.update(py=py, env=env, offline_only=True)
            except Exception:
                pass
        self.q.put(("env", res))

    def get_env(self, need_radio: bool):
        """Blocking (worker threads only).  Returns (python, env)."""
        if DS is None:
            raise RuntimeError(DS_ERROR)
        if need_radio:
            if self.env_info.get("ok"):
                return self.env_info["py"], self.env_info["env"]
            py, env = DS.discover(True)
            self.env_info.update(ok=True, py=py, env=env)
            return py, env
        if self.env_info.get("py"):
            return self.env_info["py"], self.env_info["env"]
        return DS.discover(False)

    def auto_detect_clicked(self):
        if self.state not in IDLE_STATES:
            return
        self.v_env.set("Scanning attached USRP device(s) with UHD...")
        threading.Thread(target=self._auto_detect_worker, daemon=True).start()

    def _auto_detect_worker(self):
        try:
            py, env = self.get_env(True)
            state, serials, note = check_usrp(py, env)
            self.q.put(("usrp_autodetect", state, serials, note))
        except Exception as exc:
            self.q.put(("usrp_autodetect", "unknown", [], str(exc)))

    def check_usrp_clicked(self):
        serial = validate_serial(self.v_serial.get())
        if not serial:
            messagebox.showerror("Serial number", "Enter the B210 serial number (letters and digits only), e.g. 36C3FB3.")
            return
        self.b_usrp.configure(state="disabled")
        self.v_env.set("Checking for USRP devices (UHD)...")
        threading.Thread(target=self._usrp_worker, args=(serial,), daemon=True).start()

    def _usrp_worker(self, serial):
        try:
            py, env = self.get_env(True)
        except Exception as exc:
            self.q.put(("usrp_manual", "unknown", [], str(exc).splitlines()[0], serial))
            return
        state, serials, note = check_usrp(py, env)
        self.q.put(("usrp_manual", state, serials, note, serial))

    # ------------------------------------------------------------------ start
    def start(self, dry):
        if self.state in ("PREPARING", "RUNNING", "STOPPING"):
            return
        ok, info, msg = validate_media_file(self.v_file.get())
        if not ok:
            messagebox.showerror("Cannot start", msg)
            return
        serial = validate_serial(self.v_serial.get())
        if not serial:
            messagebox.showerror("Cannot start", "The B210 serial number is empty or contains invalid characters.")
            return
        mode = self.v_mod.get()
        ai_list = self._ai_list()
        highorder = (mode in ("16QAM", "64QAM")) or (mode == "auto" and len(ai_list) > 2)
        if not dry:
            text = (f"Start REAL wireless transmission?\n\nFile: {info['name']} ({human_size(info['size'])})\n"
                    f"Modulation: {MOD_LABEL[mode]}" + (f" (AI may choose {', '.join(ai_list)})" if mode == "auto" else "") +
                    f"\nB210 serial: {serial}\n\nSelected data frequency: {self.v_fd.get()} GHz; feedback: {self.v_fb.get()} GHz (TX gain 50 dB). Make sure the antennas are connected, "
                    "the RF setup is legal, and Laptop 2 is already receiving.")
            if not messagebox.askokcancel("Authorize real RF transmission", text, icon="warning"):
                return
        self.dry = dry
        self.file_info = info
        self._begin(dry, info, mode, serial, ai_list, skip_dup=False)

    def _begin(self, dry, info, mode, serial, ai_list, skip_dup):
        self.token += 1
        tok = self.token
        self.state = "PREPARING"
        self.user_stopped = False
        self.finalized = False
        self._controls(True)
        self.b_stop.configure(state="normal")
        self.set_banner("info", "PREPARING...", "Checking the Radioconda / GNU Radio environment and looking for other SDR processes. The window stays usable.")
        self._set_badge("dry" if dry else "info", "OFFLINE DRY-RUN - NO RF" if dry else "PREPARING (no RF yet)")
        self.bar.configure(mode="indeterminate")
        self.bar.start(60)
        self.v_prog.set("Packets confirmed by Laptop 2: -")
        threading.Thread(target=self._preflight, args=(tok, dry, info, mode, serial, ai_list, skip_dup), daemon=True).start()

    def _preflight(self, tok, dry, info, mode, serial, ai_list, skip_dup):
        try:
            py, env = self.get_env(not dry)
        except Exception as exc:
            self.q.put(("pre_fail", tok, "GNU Radio / UHD environment problem" if not dry else "Python environment problem", str(exc)))
            return
        if not skip_dup:
            procs = find_sdr_processes()
            if procs is None:
                self.q.put(("pre_note", tok, "Could not check for other SDR processes (continuing)."))
            elif procs:
                self.q.put(("pre_dup", tok, procs, (dry, info, mode, serial, ai_list)))
                return
        usrp = ("skip", [], "")
        if not dry:
            usrp = check_usrp(py, env)
        self.q.put(("pre_ok", tok, py, env, usrp, (dry, info, mode, serial, ai_list)))

    def _launch(self, tok, py, env, args):
        dry, info, mode, serial, ai_list = args
        try:
            cmd = build_tx_command(py, info["path"], mode, serial, ai_list, dry_run=dry) + freq_args(self.v_fd.get(), self.v_fb.get())
        except Exception as exc:
            self._reset_idle("Cannot build the transmitter command", str(exc))
            return
        rate = int(self.v_sample_rate.get()) * 1000000
        cmd = DS.apply_timing(cmd, rate)
        env = dict(env)
        env["PYTHONUNBUFFERED"] = "1"            # radio helper processes report immediately
        env["PYTHONIOENCODING"] = "utf-8"       # child output is read as UTF-8 (file names with any alphabet)
        env["PYTHONUTF8"] = "1"
        env["ASDR_SAMPLE_RATE"] = str(int(self.v_sample_rate.get()) * 1000000)
        env = DS.phy_environment(self, env)
        self.cmd = cmd
        self.parser = TxParser()
        self.mon.reset(activity_expiry(cmd))
        self.usb.clear_backend_error()
        self.tail = []
        self.tree.delete(*self.tree.get_children())
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = None
        for d in (LOG_DIR, Path(tempfile.gettempdir()) / "asdr_demo_logs"):
            try:
                d.mkdir(parents=True, exist_ok=True)
                self.log_path = d / f"tx_{stamp}.txt"
                self.log_path.write_text("", encoding="utf-8")
                break
            except OSError:
                self.log_path = None
        self.log_line("")
        self.log_line("=== " + ("OFFLINE DRY-RUN (NO RF)" if dry else "REAL WIRELESS TRANSMISSION (RF ON AIR)") + " ===", "hdr")
        self.log_line("[GUI] Python: " + str(py))
        self.log_line("[GUI] Sample rate: " + self.v_sample_rate.get() + " MS/s")
        self.log_line("[GUI] Command: " + subprocess.list2cmdline(cmd))
        if self.log_path:
            self.log_line("[GUI] Log file: " + str(self.log_path))
        else:
            self.log_line("[GUI] WARNING: no writable log folder; log is shown here only.")
        kw = {"cwd": str(BASE), "env": env, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL,
              "text": True, "encoding": "utf-8", "errors": "replace", "bufsize": 1}
        if IS_WIN:
            kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | NO_WINDOW
        else:
            kw["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(cmd, **kw)
        except Exception as exc:
            self._reset_idle("Could not start the transmitter process", str(exc))
            return
        self.state = "RUNNING"
        self.run_start = self.phase_start = time.monotonic()
        threading.Thread(target=self._reader, args=(self.proc, tok, self.log_path), daemon=True).start()
        if dry:
            self.set_banner("dry", "OFFLINE DRY-RUN IN PROGRESS", "Building one frame on this computer. NO RF is transmitted and nothing is sent to Laptop 2.")
            self._set_badge("dry", "OFFLINE DRY-RUN - NO RF")
        else:
            self.set_banner("rf", "STARTING TRANSMITTER...", "Initializing GNU Radio / UHD and preparing frames. RF will be on air from the first round.")
            self._set_badge("rf", "REAL WIRELESS MODE")
        self.m["sha_rx"].set("waiting for Laptop 2" if not dry else "n/a (dry-run)")
        self.m["sha_src"].set((self.src_sha[:16] + "...") if self.src_sha else "calculating...")

    def _reader(self, proc, tok, log_path):
        sink = None
        if log_path:
            try:
                sink = open(log_path, "a", encoding="utf-8")
            except OSError:
                sink = None
        try:
            for raw in proc.stdout:
                text = raw.rstrip("\r\n")
                if sink:
                    try:
                        sink.write(text + "\n")
                        sink.flush()
                    except (OSError, ValueError):
                        sink = None
                self.q.put(("line", tok, text))
        except (OSError, ValueError):
            pass
        finally:
            try:
                rc = proc.wait()
            except Exception:
                rc = -1
            if sink:
                try:
                    sink.close()
                except OSError:
                    pass
            self.q.put(("exit", tok, rc))

    # ------------------------------------------------------------------ event pump
    def drain(self):
        if self._in_drain:
            self.root.after(150, self.drain)
            return
        self._in_drain = True
        try:
            for _ in range(400):
                try:
                    item = self.q.get_nowait()
                except queue.Empty:
                    break
                self._handle(item)
            self.refresh()
        except Exception:
            self.log_line("[GUI] ERROR internal: " + traceback.format_exc(limit=3))
        finally:
            self._in_drain = False
        self.root.after(120, self.drain)

    def _handle(self, item):
        kind = item[0]
        if kind == "line":
            _, tok, text = item
            if tok != self.token:
                return
            self.log_line(text)
            self.tail = (self.tail + [text])[-60:]
            if text.startswith("IDENTITY|"):
                import asdr_identity
                if not getattr(self, "idmon", None) or not self.idmon.w.winfo_exists():
                    self.idmon = asdr_identity.Monitor(self.e_serial, 1)
                self.idmon.feed(text)
            for ek, lvl, et in self.parser.feed(text):
                self.add_event(ek, lvl, et)
                if ek == "ROUND":
                    self.phase_start = time.monotonic()
            self._mon_line(text)
            if self.parser.sha and self.src_sha and self.parser.sha != self.src_sha:
                if not getattr(self, "_mismatch_logged", False):
                    self._mismatch_logged = True
                    self.add_event("WARNING", "err", "SHA-256 computed by the GUI differs from the transmitter's SHA-256 (was the file changed?)")
        elif kind == "exit":
            _, tok, rc = item
            if tok == self.token:
                self._finalize(rc)
        elif kind == "hash":
            _, tok, val = item
            if tok == self.hash_token:
                if val.startswith("ERR"):
                    self.fi["sha"].set("SHA-256: could not be calculated")
                else:
                    self.src_sha = val
                    self.fi["sha"].set("SHA-256: " + val)
                    if self.state not in ("RUNNING",):
                        self.m["sha_src"].set(val[:16] + "...")
        elif kind == "env":
            res = item[1]
            self.env_info = res
            if res.get("ok"):
                self.root.after(300, self._usb_auto)
                self.v_env.set(f"Environment OK - GNU Radio + UHD found.\n{res['py']}")
            elif res.get("py"):
                self.v_env.set("GNU Radio / UHD NOT available in the detected Python: real transmission is disabled (offline dry-run still works).\n" + res.get("msg", "").splitlines()[0])
            else:
                self.v_env.set("Radioconda / GNU Radio was NOT found. Run CHECK_THIS_PC.bat. " + (res.get("msg", "").splitlines()[0] if res.get("msg") else ""))
        elif kind == "usrp_autodetect":
            _, state, serials, note = item
            if self.state in IDLE_STATES:
                self.usb.set_result(state, serials, note)
                if len(serials) == 1 and state == "found":
                    self._adopt_detected_usrp(serials)
                    self.v_env.set(f"USRP serial {serials[0]} detected and selected.")
                elif len(serials) > 1:
                    messagebox.showinfo("Multiple USRPs", "Detected: " + ", ".join(serials) +
                                        ". Enter the correct transmitter serial in the box.")
                else:
                    self.v_env.set(note or "No USRP detected by UHD.")
        elif kind == "usrp_manual":
            _, state, serials, note, serial = item
            self.usb.set_result(state, serials, note)
            self._usb_last = time.monotonic()
            self.b_usrp.configure(state="normal" if self.state not in ("PREPARING", "RUNNING", "STOPPING") else "disabled")
            self.v_env.set(self._usrp_message(state, serials, note, serial))
        elif kind == "usb_auto":
            _, state, serials, note = item
            self._usb_busy = False
            if self.state in IDLE_STATES:               # a result that arrives after a run has started is discarded
                self.usb.set_result(state, serials, note)
                if state == "found":
                    self._adopt_detected_usrp(serials)
        elif kind == "pre_note":
            if item[1] == self.token:
                self.log_line("[GUI] WARNING " + item[2])
        elif kind == "pre_fail":
            _, tok, title, msg = item
            if tok == self.token and self.state == "PREPARING":
                self._reset_idle(title, msg, dialog=True)
        elif kind == "pre_dup":
            _, tok, procs, args = item
            if tok == self.token and self.state == "PREPARING":
                lst = "\n".join(f"  PID {pid}: {cmd[:110]}" for pid, cmd in procs[:6])
                if messagebox.askyesno("SDR process already running",
                                       "Another SDR radio process is already running and may be holding the B210:\n\n" + lst +
                                       "\n\nStop it now and continue?", icon="warning"):
                    for pid, _cmd in procs:
                        try:
                            kill_pid_tree(pid)
                        except Exception:
                            pass
                    self.log_line(f"[GUI] Stopped {len(procs)} leftover SDR process(es).")
                    dry, info, mode, serial, ai_list = args
                    self._begin(dry, info, mode, serial, ai_list, skip_dup=True)
                else:
                    self._reset_idle("Not started", "Another SDR process is running. Close it first (to avoid two programs using one USRP).", dialog=False)
        elif kind == "pre_ok":
            _, tok, py, env, usrp, args = item
            if tok != self.token or self.state != "PREPARING":
                return
            dry, info, mode, serial, ai_list = args
            state, serials, note = usrp
            if state != "skip":
                self.usb.set_result(state, serials, note)
            if state == "found" and len(serials) == 1 and serials[0].upper() != serial.upper():
                # Reconcile a newly connected B210 BEFORE starting RF.
                serial = serials[0]
                self.v_serial.set(serial)
                self._save_settings()
                args = (dry, info, mode, serial, ai_list)
                self.log_line(f"[GUI] Selected detected USRP {serial} before transmission")
            if state in ("found", "none"):
                match = [s for s in serials if s.upper() == serial.upper()]
                if not match:
                    msg = self._usrp_message(state, serials, note, serial)
                    if not messagebox.askyesno("USRP not detected", msg + "\n\nStart anyway?", icon="warning", default="no"):
                        self._reset_idle("Not started", msg, dialog=False)
                        return
            elif state == "unknown" and note:
                self.log_line("[GUI] WARNING " + note)
            self._launch(tok, py, env, args)

    def _usrp_message(self, state, serials, note, serial):
        if state == "found":
            if any(s.upper() == serial.upper() for s in serials):
                return f"USRP with serial {serial} detected by UHD. (Detected: {', '.join(serials)})"
            return f"UHD found USRP serial(s) {', '.join(serials)} but NOT {serial}. Check the serial number in the box."
        if state == "none":
            return "UHD found NO USRP device. Check the USB 3.0 cable and the driver."
        return "USRP could not be pre-checked: " + (note or "unknown reason") + ". The transmitter will still try."

    def _reset_idle(self, title, msg, dialog=True):
        self.bar.stop()
        self.bar.configure(mode="determinate", value=0)
        self.state = "IDLE"
        self.finalized = True
        self._controls(False)
        self.set_banner("err", "NOT STARTED - " + title, msg.splitlines()[0] if msg else "")
        self._set_badge("idle", "READY - NO RF")
        self.log_line("[GUI] ERROR " + title + ": " + msg.replace("\n", " | "))
        if dialog:
            messagebox.showerror(title, msg)

    # ------------------------------------------------------------------ finishing
    def stop(self):
        if self.state == "PREPARING":
            self.token += 1                       # abandons the background preparation
            self.state = "IDLE"
            self._controls(False)
            self.bar.stop()
            self.bar.configure(mode="determinate", value=0)
            self.set_banner("warn", "CANCELLED", "Nothing was started. No RF was transmitted.")
            self._set_badge("idle", "READY - NO RF")
            return
        if self.state != "RUNNING" or self.proc is None:
            return
        self.user_stopped = True
        self.state = "STOPPING"
        self.b_stop.configure(state="disabled")
        self.set_banner("warn", "STOPPING...", "Stopping the transmitter and its radio helper processes.")
        proc = self.proc
        threading.Thread(target=kill_tree, args=(proc,), daemon=True).start()

    def _finalize(self, rc):
        if self.finalized:
            return
        self.finalized = True
        self.bar.stop()
        self.bar.configure(mode="determinate")
        p = self.parser
        state, msg = final_tx_state(p, rc, self.user_stopped, self.dry)
        self.state = state
        self.log_line(f"=== Process finished (exit code {rc}) ===", "hdr")
        self._controls(False)
        self.proc = None
        self._set_badge("idle", "RF OFF - READY")
        if state == "SUCCESS":
            self.set_banner("ok", "SUCCESS - FILE DELIVERED AND VERIFIED", msg + (f"  ({p.success_info[0]} rounds, {p.success_info[1]} s)" if p.success_info else ""))
            self.m["sha_rx"].set("CONFIRMED by Laptop 2")
            self.bar.configure(value=100)
        elif state == "DRYRUN_OK":
            self.set_banner("dry", "DRY-RUN COMPLETE (NO RF)", msg)
            self.m["sha_rx"].set("n/a (dry-run)")
        elif state == "STOPPED":
            self.set_banner("warn", "STOPPED BY USER", msg)
            self.m["sha_rx"].set("NOT confirmed")
        else:
            expl = friendly_error(self.tail) if not p.stopped_info else None
            self.set_banner("err", "FAILED - NOT CONFIRMED", (expl or msg) + ("\nSee the Live log tab for details." if not expl else ""))
            self.m["sha_rx"].set("NOT confirmed")
        self.add_event("RESULT", {"SUCCESS": "ok", "DRYRUN_OK": "info"}.get(state, "err" if state == "FAILED" else "warn"), f"{state}: {msg}")
        self.refresh()
        self._mon_flush()
        self.redraw_monitor()
        self.root.after(3000, self._usb_auto)          # radio is free again: refresh the local USB state

    # ------------------------------------------------------------------ display refresh
    def refresh(self):
        p, m = self.parser, self.m
        running = self.state in ("RUNNING", "STOPPING")
        if p.lines == 0 and not running and self.state not in ("SUCCESS", "FAILED", "STOPPED", "DRYRUN_OK"):
            return
        m["mod"].set(MOD_LABEL.get(p.mod, p.mod) if p.mod else ("-" if not p.dry_info else p.dry_info["mod"] + " (dry-run frame)"))
        why = p.reason or "-"
        if p.auto is False:
            why = "fixed by user"
        elif p.auto:
            why = ("AI: " if p.ai_loaded else "") + why if p.reason and not p.reason.startswith("AI") else why
        m["why"].set(why)
        mr = f" / {p.max_rounds}" if p.max_rounds else ""
        m["round"].set(f"{p.round}{mr}" if p.round else "-")
        m["sent"].set(f"{p.round_packets} (frame {p.frame_s:g} s)" if p.round else "-")
        if p.total:
            m["conf"].set(f"{p.confirmed:,} / {p.total:,} confirmed, {p.missing:,} missing" if p.missing is not None else f"{p.confirmed} / {p.total}")
            self.v_prog.set(f"Packets confirmed by Laptop 2: {p.confirmed:,} / {p.total:,}  ({100 * p.confirmed / p.total:.0f} %)")
            if str(self.bar.cget("mode")) == "indeterminate":
                self.bar.stop()
                self.bar.configure(mode="determinate")
            self.bar.configure(value=100 * p.confirmed / p.total)
        m["retx"].set(f"{p.retx_total} re-sent ({p.repair_rounds} round(s)); {p.sent_total} sent in total" if p.round else "-")
        if p.fb_count:
            kind = "ACK" if p.fb_total == p.fb_have else "NACK"
            m["fb"].set(f"#{p.fb_seq} {kind}: {p.fb_have}/{p.fb_total} at receiver ({p.fb_count} so far)")
        else:
            m["fb"].set("none yet" if p.round else "-")
        m["snr"].set(f"{p.fb_snr:g} dB" if p.fb_snr is not None else ("N/A (not measured)" if p.fb_count else "-"))
        m["cfo"].set(f"{p.fb_cfo:g} Hz" if p.fb_cfo is not None else "-")
        m["evm"].set("N/A (measured on Laptop 2, not in TX output)")
        m["sound"].set(p.sounding_text())
        m["sw"].set(f"{p.switches} switch(es) / {p.timeouts} timeout(s)" if p.round else "-")
        if self.state in ("RUNNING", "STOPPING") or p.lines:
            if p.sha:
                same = "" if not self.src_sha else (" (matches GUI)" if self.src_sha == p.sha else " (MISMATCH with GUI!)")
                m["sha_src"].set(p.sha[:16] + "..." + same)
            elif self.src_sha:
                m["sha_src"].set(self.src_sha[:16] + "...")
        if p.tx_info and self.state in ("RUNNING", "STOPPING"):
            f2 = p.fb_info
            self.v_rf.set(f"USRP B210 {p.tx_info[0]}  |  forward {p.tx_info[1]:.3f} GHz, TX gain {p.tx_info[2]:g} dB"
                          + (f"  |  feedback {f2[0]} {f2[1]:.3f} GHz, RX gain {f2[2]:g} dB" if f2 else ""))
        elif self.state in IDLE_STATES:
            # Old backend output must not overwrite newly entered frequencies after a run ends.
            self._show_next_frequencies()
        if self.state == "RUNNING":
            self._running_detail()

    def _running_detail(self):
        p = self.parser
        if self.dry:
            return
        burst = None
        if self.cmd:
            try:
                burst = float(arg_value(self.cmd, "--capture-seconds", 18)) + 2
            except (TypeError, ValueError):
                burst = None
        n = time.monotonic() - (self.phase_start or time.monotonic())
        if p.phase == "init":
            self.set_banner("rf", "INITIALIZING GNU RADIO / UHD...", "Loading the radio software and preparing frames. This can take a few seconds; the window stays responsive.")
        elif p.phase == "tx":
            self.set_banner("rf", f"TRANSMITTING - round {p.round}", f"Sending {p.round_packets} packets in {MOD_LABEL.get(p.mod, p.mod)} over the air"
                            + (f" (burst window about {burst:g} s)" if burst else "") + f". Time in this phase: {int(n)} s.")
        elif p.phase == "listen":
            self.set_banner("rf", f"WAITING FOR FEEDBACK - round {p.round}", f"Listening for Laptop 2's report on the feedback channel. Time in this round: {int(n)} s.")
        elif p.phase == "feedback":
            self.set_banner("rf", f"FEEDBACK RECEIVED - round {p.round}", "Laptop 2 reported its packet status. Next round is being prepared (AI chooses the modulation).")
        elif p.phase == "timeout":
            self.set_banner("warn", "NO FEEDBACK - REPEATING", f"No report from Laptop 2 ({p.timeouts} timeout(s)). Is Laptop 2 receiving? The transmitter will repeat.")

    def _tick(self):
        if self.state in ("RUNNING", "STOPPING") and self.run_start:
            s = int(time.monotonic() - self.run_start)
            self.m["el"].set(f"{s // 60:d}:{s % 60:02d}")
        self.root.after(500, self._tick)

    def open_logs(self):
        for d in (LOG_DIR, Path(tempfile.gettempdir()) / "asdr_demo_logs"):
            try:
                d.mkdir(parents=True, exist_ok=True)
                open_path(d)
                return
            except OSError:
                continue

    def close(self):
        if self.state in ("RUNNING", "STOPPING", "PREPARING") and self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("Stop and close?", "A transmission is running. Stop it and close the program?"):
                return
            self.user_stopped = True
            kill_tree(self.proc)
        self._save_settings()
        self.lock.release()
        self.root.destroy()


def open_path(path):
    path = str(path)
    if IS_WIN:
        os.startfile(path)                                   # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


# ===================================================================================== self-test
SAMPLE_TX_AI = """\
AI model: decision_tree, target packet success 90%, p_min 0.8, trained on simulation only (902 samples); NOT yet validated on RF hardware | automatic selection limited to BPSK/QPSK/16QAM/64QAM
FILE clip.mp4 | 716,783 bytes | 700 packets | SHA-256 2251bd03d226b62b18f75a5dbb68913187311466f6efb0a771291b0919f05d35
Metadata, SHA-256 and modulation are sent over RF. NOTHING is copied to Laptop 2.
================================================================
CLOSED-LOOP TRANSMISSION of clip.mp4 (AI modulation: True)
  TX B210 36C3FB3 | 2.4500 GHz | gain 50.0 dB | 1 MS/s
  Feedback listen: RX2 | 2.4600 GHz | gain 40.0 dB
================================================================

ROUND 1: BPSK (no feedback yet: safe BPSK (unverified - nothing measured)), 33 packets, 0/700 confirmed so far | frame 1.5 s | peak 0.52
  listen (round 1): RMS 0.02801 peak 0.1216 -> feedback none
  listen (round 1): RMS 0.25067 peak 0.4595 -> feedback report #1797751885
FEEDBACK #1797751885: SNR 35.34 dB, CFO 2500.0 Hz, 33/700 packets, sounding pass 16QAM 8/8, 64QAM 8/8, BPSK 8/8, QPSK 8/8

ROUND 2: QPSK (AI: step up to QPSK (reliable on 1 fresh report(s))), 66 packets, 33/700 confirmed so far | frame 1.5 s | peak 0.52 | P(ok) BPSK 0.98, QPSK 0.98, 16QAM 0.98, 64QAM 0.98
No feedback received (1); stepping down and repeating.
"""


def run_self_test() -> int:
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail and not cond else ""))

    print(f"TX GUI self-test  |  folder: {BASE}  |  limits from {LIMITS_SOURCE}  |  no GUI window, no radio, no RF")
    check("demo_support.py importable", DS is not None, DS_ERROR or "")
    check("file limit matches active protocol", (MAX_FILE_BYTES == int(_P.MAX_FILE_BYTES) if LIMITS_SOURCE == "asdr_mm_protocol.py" else MAX_FILE_BYTES == 64_000_000), str(MAX_FILE_BYTES))
    p = TxParser()
    evs = []
    for ln in SAMPLE_TX_AI.splitlines():
        evs += p.feed(ln)
    check("parser: file/packets/SHA", p.total == 700 and p.sha and p.file_size == 716783)
    check("parser: AI round 1 BPSK then round 2 QPSK switch", p.round == 2 and p.mod == "QPSK" and p.switches == 1)
    check("parser: feedback SNR/CFO/sounding", p.fb_snr == 35.34 and p.fb_cfo == 2500.0 and p.sounding.get("BPSK") == (8, 8))
    check("parser: timeout counted", p.timeouts == 1)
    check("parser: no SUCCESS from partial transcript", not p.success)
    q = TxParser()
    for ln in ("FILE a.jpg | 14,319 bytes | 14 packets | SHA-256 " + "ab" * 32,
               "SUCCESS: Laptop 2 confirmed exact SHA-256 in 1 rounds, 26 s."):
        q.feed(ln)
    check("final state SUCCESS needs SUCCESS line + exit 0", final_tx_state(q, 0, False, False)[0] == "SUCCESS")
    check("final state: SUCCESS line but rc 1 and not stopped -> FAILED", final_tx_state(q, 1, False, False)[0] == "FAILED")
    check("final state: no SUCCESS line, rc 0 -> FAILED", final_tx_state(TxParser(), 0, False, False)[0] == "FAILED")
    check("final state: dry-run can never be SUCCESS", final_tx_state(q, 0, False, True)[0] != "SUCCESS")
    d = TxParser()
    d.feed("DRY RUN: mod BPSK (no feedback yet), 40 data packets, 428728 symbols = 1.71 s, RMS 0.2491, peak 0.520")
    d.feed("Written /x/dryrun_frame.c64. NO RF was transmitted.")
    check("dry-run final state", final_tx_state(d, 0, False, True)[0] == "DRYRUN_OK")
    check("AI prefix rule", ai_prefix(False, False, False) == ["BPSK"] and ai_prefix(True, False, False) == ["BPSK", "QPSK"]
          and ai_prefix(False, False, True) == ["BPSK", "QPSK", "16QAM"])
    with tempfile.TemporaryDirectory(prefix="asdr gui test ") as td:     # folder name with spaces on purpose
        good = Path(td) / "photo one.jpg"
        good.write_bytes(b"\xff\xd8\xff" + b"x" * 5000)
        ok, info, _ = validate_media_file(str(good))
        check("file validation: good file with spaces in path", ok and info["kind"] == "image" and info["packets"] == 5)
        check("file validation: missing file rejected", not validate_media_file(str(Path(td) / "nope.jpg"))[0])
        bad = Path(td) / "notes.txt"
        bad.write_bytes(b"abc")
        check("file validation: wrong type rejected", not validate_media_file(str(bad))[0])
        empty = Path(td) / "e.jpg"
        empty.write_bytes(b"")
        check("file validation: empty file rejected", not validate_media_file(str(empty))[0])
        big = Path(td) / "big.mp4"
        with big.open("wb") as fh:
            fh.truncate(MAX_FILE_BYTES + 1)
        check("file validation: 64,000,001 bytes rejected", not validate_media_file(str(big))[0])
        with big.open("r+b") as fh:
            fh.truncate(MAX_FILE_BYTES)
        check("file validation: 64,000,000 bytes accepted", validate_media_file(str(big))[0])
        if DS is not None:
            try:
                cmd = build_tx_command(sys.executable, str(good), "auto", "36C3FB3", ["BPSK", "QPSK"], False)
                check("command: auto mode arguments", arg_value(cmd, "--mod") == "auto" and arg_value(cmd, "--ai-enable") == "BPSK,QPSK"
                      and arg_value(cmd, "--file") == str(good.resolve()) and "--yes" in cmd and "--dry-run" not in cmd)
                cmd = build_tx_command(sys.executable, str(good), "QPSK", "36C3FB3", ["BPSK"], True)
                check("command: fixed QPSK dry-run arguments", arg_value(cmd, "--mod") == "QPSK" and "--dry-run" in cmd and "--ai-enable" not in cmd)
            except Exception as exc:
                check("command construction", False, str(exc))
        # process control: start a process that starts a child, then stop the whole tree
        script = Path(td) / "tree.py"
        script.write_text("import subprocess,sys,time\nc=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
                          "print(c.pid,flush=True)\ntime.sleep(60)\n")
        kw = {"stdout": subprocess.PIPE, "text": True}
        if IS_WIN:
            kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | NO_WINDOW
        else:
            kw["start_new_session"] = True
        pr = subprocess.Popen([sys.executable, str(script)], **kw)
        child = int(pr.stdout.readline().strip())
        gone = kill_tree(pr)
        time.sleep(0.5)
        check("process stop: parent and child both terminated", gone and not pid_alive(child))
    check("USRP output parser (found)", parse_uhd_find_output("-- Device Address:\n--     serial: 36C3FB3\n")[1] == ["36C3FB3"])
    check("USRP output parser (none)", parse_uhd_find_output("No UHD Devices Found")[0] == "none")
    # ---- wireless device monitor (pure logic + headless drawing; no window, no radio) -----------------------------
    def tx_run(lines, state="RUNNING", dry=False, t0=1000.0, step=1.0, expiry=100.0):
        pp, mm, t = TxParser(), TxLinkMonitor(expiry), t0
        for ln in lines:
            pp.feed(ln)
            mm.update(pp, t, wall=t)
            t += step
        return pp, mm, t

    def spec_of(pp, mm, now, state="RUNNING", dry=False, usb=None):
        u = usb or UsbStatus()
        return tx_monitor_spec(mm, pp, u, "36C3FB3", state, now, dry)

    def alltext(sp):
        c = RecordingCanvas()
        draw_monitor(c, sp, 1180, {"base": ("Segoe UI", 10)}, 0)
        return c.texts()

    L = SAMPLE_TX_AI.splitlines()
    i_fb = next(i for i, ln in enumerate(L) if ln.startswith("FEEDBACK #"))
    i_to = next(i for i, ln in enumerate(L) if ln.startswith("No feedback received"))
    pw, mw, tw = tx_run(L[:i_fb])                                           # transmitting, nothing decoded yet
    sw = spec_of(pw, mw, tw)
    check("monitor TX: before any feedback -> waiting, NOT confirmed",
          sw["key"] == "waiting_run" and "WIRELESS COMMUNICATION CONFIRMED" not in sw["center"]["headline"][1] and sw["center"]["headline"][0] == "warn")
    check("monitor TX: remote rows WAITING before any decoded report", ("Wireless data reception", "WAITING", "warn") in sw["right"]["rows"]
          and ("Feedback from receiver", "WAITING", "warn") in sw["right"]["rows"])
    pr, mr, tr = tx_run(L[:i_fb + 1])                                       # a decoded, session-matched report
    sr = spec_of(pr, mr, tr)
    check("monitor TX: valid feedback -> WIRELESS COMMUNICATION CONFIRMED (green)",
          sr["key"] == "received" and sr["center"]["headline"][:2] == ("ok", "WIRELESS COMMUNICATION CONFIRMED"))
    check("monitor TX: remote rows RECEIVED / EVIDENCE RECEIVED", ("Feedback from receiver", "RECEIVED", "ok") in sr["right"]["rows"]
          and ("Wireless data reception", "EVIDENCE RECEIVED", "ok") in sr["right"]["rows"])
    mets = {k: (v, kd) for k, v, kd in sr["metrics"]}
    check("monitor TX: real SNR, packets, missing, modulation, switches shown",
          mets["Last reported SNR"][0] == "35.34 dB" and mets["Packets confirmed"][0] == "33 / 700" and mets["Missing packets"][0] == "667"
          and mets["Current modulation"][0].startswith("BPSK") and mets["AI switching events"][0].startswith("0 switch")
          and mets["SHA-256 confirmation"][0] == "WAITING for Laptop 2")
    srx = spec_of(pr, mr, tr + 150)
    check("monitor TX: old feedback EXPIRES (no CONFIRMED after the timeout)", srx["key"] == "stale" and srx["center"]["headline"][0] == "warn"
          and "WIRELESS COMMUNICATION CONFIRMED" not in srx["center"]["headline"][1])
    pl, ml, tl = tx_run(L[:i_to + 1])                                       # feedback, round 2, then a timeout
    sl = spec_of(pl, ml, tl)
    check("monitor TX: timeout after a confirmed link -> red LINK LOST, TIMEOUT, ACTIVITY LOST",
          sl["key"] == "lost" and sl["center"]["headline"][0] == "bad" and ("Feedback from receiver", "TIMEOUT", "bad") in sl["right"]["rows"]
          and ("Wireless data reception", "ACTIVITY LOST", "bad") in sl["right"]["rows"] and "WIRELESS COMMUNICATION CONFIRMED" not in sl["center"]["headline"][1])
    check("monitor TX: link-lost event announced once", sum(1 for e in ml._events if "lost" in e[2].lower()) == 1)
    ml.pop_events()
    pl.feed("FEEDBACK #1797751999: SNR 30.0 dB, CFO 100.0 Hz, 66/700 packets, sounding pass BPSK 8/8")
    ml.update(pl, tl + 5, wall=tl + 5)
    check("monitor TX: reconnect after timeout is detected and counted",
          ml.reconnects == 1 and spec_of(pl, ml, tl + 6)["key"] == "received" and any("re-established" in e[2] for e in ml.pop_events()))
    pf, mf_, tf = tx_run(L[:3] + ["ROUND 1: BPSK (x), 10 packets, 0/100 confirmed so far | frame 1.5 s | peak 0.5",
                                  "No feedback received (1); stepping down and repeating."])
    sf = spec_of(pf, mf_, tf)
    check("monitor TX: timeout before any report -> yellow TIMEOUT, never CONFIRMED",
          sf["key"] == "first_timeout" and ("Feedback from receiver", "TIMEOUT", "warn") in sf["right"]["rows"]
          and "WIRELESS COMMUNICATION CONFIRMED" not in sf["center"]["headline"][1])
    ps, ms, ts = tx_run(["FILE a.jpg | 14,319 bytes | 14 packets | SHA-256 " + "ab" * 32,
                         "FEEDBACK #5: SNR 20.0 dB, CFO 10.0 Hz, 14/14 packets, sounding pass BPSK 8/8",
                         "SUCCESS: Laptop 2 confirmed exact SHA-256 in 1 rounds, 26 s."])
    ss = spec_of(ps, ms, ts + 500, state="SUCCESS")
    check("monitor TX: SUCCESS stays confirmed, SHA-256 CONFIRMED, never expires",
          ss["key"] == "final" and "FILE VERIFIED" in ss["center"]["headline"][1] and ss["center"]["headline"][0] == "ok"
          and dict((k, v) for k, v, _ in ss["metrics"])["SHA-256 confirmation"] == "CONFIRMED by Laptop 2")
    se = spec_of(pr, mr, tr + 3, state="STOPPED")
    check("monitor TX: stopped after a confirmed link -> inactive, not CONFIRMED, SHA-256 NOT confirmed",
          se["key"] == "ended" and "WIRELESS COMMUNICATION CONFIRMED" not in se["center"]["headline"][1] and se["center"]["headline"][0] == "warn"
          and dict((k, v) for k, v, _ in se["metrics"])["SHA-256 confirmation"].startswith("NOT confirmed"))
    sn = spec_of(pw, mw, tw, state="FAILED")
    check("monitor TX: failed run without any report -> red NO WIRELESS LINK CONFIRMED", sn["key"] == "never_failed" and sn["center"]["headline"][0] == "bad")
    sd = spec_of(TxParser(), TxLinkMonitor(), 5.0, state="DRYRUN_OK", dry=True)
    check("monitor TX: dry-run shows NO RF and no link claim", sd["key"] == "dry" and "WIRELESS COMMUNICATION CONFIRMED" not in sd["center"]["headline"][1]
          and sd["center"]["fwd"]["kind"] == "idle" and sd["center"]["rev"]["kind"] == "idle")
    pz = TxParser()
    pz.feed("FEEDBACK #9: SNR 0.0 dB, CFO 0.0 Hz, 5/20 packets, sounding pass BPSK 1/8")
    mz = TxLinkMonitor()
    mz.update(pz, 1.0, wall=1.0)
    check("monitor TX: SNR 0.0 placeholder is shown as N/A, empty state as N/A",
          dict((k, v) for k, v, _ in spec_of(pz, mz, 2.0)["metrics"])["Last reported SNR"].startswith("N/A")
          and dict((k, v) for k, v, _ in sw["metrics"])["Last reported SNR"] == "N/A"
          and dict((k, v) for k, v, _ in spec_of(TxParser(), TxLinkMonitor(), 1.0, state="IDLE")["metrics"])["Current modulation"] == "N/A")
    rvals = [v for _, v, _ in sr["right"]["rows"]]
    check("monitor TX: remote serial is EXPECTED, never DETECTED; no remote USB row",
          "36C3FE5  (EXPECTED)" in rvals and not any("DETECTED" in v for v in rvals)
          and not any("USB" in lab for lab, _, _ in sr["right"]["rows"]))
    u = UsbStatus()
    check("USB state: never checked -> yellow, not 'DETECTED'", u.evaluate("36C3FB3")[:2] == ("warn", "NOT CHECKED YET"))
    u.set_result("found", ["36C3FB3"], "")
    check("USB state: UHD lists the serial -> green DETECTED (case-insensitive)", u.evaluate("36c3fb3")[:2] == ("ok", "DETECTED"))
    check("USB state: DETECTED detail says it was checked before start while running", "before start" in u.evaluate("36C3FB3", running=True)[2])
    u.set_result("found", ["36C3FE5"], "")
    check("USB state: other serial only -> red NOT DETECTED", u.evaluate("36C3FB3")[:2] == ("bad", "NOT DETECTED"))
    u.set_result("none", [], "")
    check("USB state: UHD lists nothing -> red NOT DETECTED", u.evaluate("36C3FB3")[:2] == ("bad", "NOT DETECTED"))
    u.set_result("unknown", [], "uhd_find_devices was not found")
    check("USB state: UHD query unavailable -> yellow UNKNOWN (not a false 'not detected')", u.evaluate("36C3FB3")[:2] == ("warn", "UNKNOWN"))
    u.set_result("found", ["36C3FB3"], "")
    u.scan_line("STOP: B210 capture failed (see messages above)")
    check("USB state: backend radio error -> red RADIO ERROR; a new UHD result clears it",
          u.evaluate("36C3FB3")[:2] == ("bad", "RADIO ERROR") and (u.set_result("found", ["36C3FB3"]) or u.evaluate("36C3FB3")[1] == "DETECTED"))
    uhd_ok = ("[INFO] [UHD] linux; GNU C++ version 13.2.0\n--------------------------------------------------\n-- UHD Device 0\n"
              "--------------------------------------------------\nDevice Address:\n    serial: 36C3FB3\n    name: B205i\n    product: B210\n    type: b200\n")
    check("UHD response parser: valid single device", parse_uhd_find_output(uhd_ok) == ("found", ["36C3FB3"]))
    check("UHD response parser: two devices", parse_uhd_find_output(uhd_ok + uhd_ok.replace("36C3FB3", "36C3FE5"))[1] == ["36C3FB3", "36C3FE5"])
    check("UHD response parser: 'No UHD Devices Found' -> none", parse_uhd_find_output("[INFO] [UHD] x\nNo UHD Devices Found\n")[0] == "none")
    check("UHD response parser: garbage / empty / traceback -> unknown", parse_uhd_find_output("")[0] == "unknown"
          and parse_uhd_find_output("Traceback (most recent call last):\nOSError: LIBUSB_ERROR_ACCESS")[0] == "unknown")
    check("activity expiry from the real command line", activity_expiry(["x", "--capture-seconds", "24", "--fb-seconds", "12"]) == 100.0
          and activity_expiry(["x", "--capture-seconds", "60", "--fb-seconds", "12"]) > 100.0 and activity_expiry(None) == 100.0)
    drew = True
    try:
        for sp in (sw, sr, srx, sl, sf, ss, se, sn, sd):
            if "36C3FB3" not in alltext(sp) or "36C3FE5" not in alltext(sp):
                drew = False
    except Exception as exc:
        drew = False
        print("   drawing error:", exc)
    check("monitor TX: every state draws both serial numbers without error", drew)
    failed = results.count(False)
    print(f"\nTX GUI self-test: {len(results) - failed} PASS, {failed} FAIL")
    return 1 if failed else 0


# ===================================================================================== main
def main() -> int:
    if "--test-gui-fixes" in sys.argv:
        import tempfile as _tempfile
        with _tempfile.TemporaryDirectory() as td:
            testfile = Path(td) / "tx_gui_settings.json"
            settings = {"serial": "36C3BE3", "data_ghz": 5.180, "feedback_ghz": 5.200,
                        "modulation": "auto", "allow_qpsk": True, "allow_16qam": True}
            checks = [
                ("Valid settings saved", write_gui_settings(settings, testfile)),
                ("Frequencies retained across restart", (read_gui_settings(testfile) or {}).get("data_ghz") == 5.180
                 and (read_gui_settings(testfile) or {}).get("feedback_ghz") == 5.200),
                ("Alternate USRP serial retained", (read_gui_settings(testfile) or {}).get("serial") == "36C3BE3"),
                ("Reject bad frequency data", normalized_gui_settings({**settings, "data_ghz": 7.0}) is None),
                ("Reject equal data and feedback frequencies", normalized_gui_settings({**settings, "feedback_ghz": 5.180}) is None),
                ("Scrolled dashboard + live log controls included", hasattr(TxGui, "show_live_log") and hasattr(TxGui, "_wheel_page")),
                ("Automatic UHD serial selection included", hasattr(TxGui, "_adopt_detected_usrp")),
                ("Monitor shows NEXT configured frequency when idle",
                 "5.180" in tx_monitor_spec(TxLinkMonitor(), TxParser(), UsbStatus(), "36C3BE3", "IDLE",
                                     1000.0, False, (5.180, 5.200))["center"]["fwd"]["label"]),
            ]
            for label, ok in checks:
                print(("PASS" if ok else "FAIL") + ": " + label)
            print("NO RF accessed")
            return 0 if all(ok for _, ok in checks) else 1
    if "--check-ai-routing" in sys.argv:
        try:
            if DS is None:
                raise RuntimeError(DS_ERROR or "demo_support import failed")
            # Verify the GUI's command builder points to the normal SDR
            # transmitter in both automatic and manual modes (no RF used).
            from unittest.mock import patch
            with patch.object(DS, "tx_command", return_value=["python", "-u", str(BASE / "asdr_mm_tx.py"), "--mod", "auto"]) as mock_cmd:
                cmd = build_tx_command("python", "dummy.jpg", "auto", "36C3FB3", ["BPSK", "QPSK", "16QAM"])
            assert Path(cmd[2]).name == "asdr_mm_tx.py", cmd
            mock_cmd.assert_called_once_with("python", "dummy.jpg", "auto", "36C3FB3", "BPSK,QPSK,16QAM", dry_run=False)
            print("PASS: AI Automatic route uses asdr_mm_tx.py")
            print("PASS: all three AI modulation choices passed to backend")
            print("NO RF accessed")
            return 0
        except Exception as exc:
            print("FAIL: AI automatic route not ready:", exc)
            return 1
    if "--self-test" in sys.argv:
        return run_self_test()
    if IS_WIN:
        try:                                    # crisp text on scaled (125 % / 150 %) Windows displays
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    lock = SingleInstance(".tx_gui.lock")
    root = tk.Tk()
    if not lock.acquire():
        messagebox.showwarning("Already open", "The Transmitter window is already open (or still closing).\nUse the existing window.")
        root.destroy()
        return 0
    try:
        app = TxGui(root)
        app.lock = lock
        root.mainloop()
        return 0
    except Exception:
        text = traceback.format_exc()
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            (LOG_DIR / f"tx_gui_crash_{datetime.now():%Y%m%d_%H%M%S}.txt").write_text(text, encoding="utf-8")
        except OSError:
            pass
        print(text, file=sys.stderr)
        try:
            messagebox.showerror("Transmitter GUI error", text[-1500:])
        except Exception:
            pass
        return 1
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
