#!/usr/bin/env python3
"""Adaptive SDR Multimedia System - LAPTOP 2 (Receiver) demonstration GUI.

GUI ONLY.  This program never touches RF itself: it launches the existing, unmodified
asdr_mm_rx.py as a child process (exactly as the original GUI did, through demo_support.rx_command),
reads its real console output, and shows what that output says.  Nothing on the screen is invented:
a value the backend does not print is shown as "N/A" or "-".

SUCCESS is shown ONLY when asdr_mm_rx.py itself prints
    "SUCCESS: EXACT FILE RECOVERED, SHA-256 verified -> <file>"
(the receiver writes the file only after every packet is present and the SHA-256 matches).
After that the receiver keeps repeating its confirmation to Laptop 1 for about 170 s; pressing STOP
during that period keeps the SUCCESS result, because the file is already saved and verified.

WIRELESS DEVICE MONITOR (display only): two USRP B210 cards with a link graphic.  The local USB state comes from the
read-only UHD query (uhd_find_devices) of THIS computer; the remote serial is EXPECTED until an RF-reported identity arrives; wireless activity is shown
only from valid frames that asdr_mm_rx.py decoded.  Delivery of this laptop's feedback to Laptop 1 cannot be observed
here, so the link is never presented as two-way on this screen.

Run through START_SDR.bat (double-click).  Useful switches:
    python RX_GUI.py --self-test      no GUI window, no radio, no RF: checks parser/process code
"""
from __future__ import annotations

import hashlib
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import json
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
import tkinter.font as tkfont

try:                                   # existing project mechanism: radioconda lookup + command builder
    import demo_support as DS
    DS_ERROR = None
except Exception as _exc:              # pragma: no cover - only when the folder is incomplete
    DS = None
    DS_ERROR = f"demo_support.py could not be imported: {_exc}"

try:
    import asdr_mm_protocol as _P
    MODS = tuple(m for m in _P.MODS if m in ("BPSK", "QPSK", "16QAM"))
except Exception:
    MODS = ("BPSK", "QPSK", "16QAM")

IS_WIN = os.name == "nt"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOG_DIR = BASE / "demo_logs"
RECEIVED_DIR = BASE / "received"       # the backend's default --out-dir (HERE / "received")
LINGER_DEFAULT = 170                   # backend --linger-seconds default

C_BG = "#f3f5f8"
C_HEAD = "#12355b"
STYLE = {  # kind -> (foreground, background)
    "idle": ("#44546a", "#e9edf3"), "info": ("#12355b", "#e3eefb"), "ok": ("#0f6b2f", "#dff3e5"),
    "err": ("#9c1c14", "#fde5e2"), "warn": ("#7a4b00", "#fff1cc"), "rf": ("#8a1c00", "#ffe3d6"),
}

def validate_serial(text: str):
    s = (text or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", s):
        return None
    return s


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


def open_path(path):
    path = str(path)
    if IS_WIN:
        os.startfile(path)                                   # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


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
    if "b210 capture failed" in low:
        return "The B210 capture failed. Check the USB 3.0 connection, the serial number and the messages in the Live log."
    if "usb" in low and ("error" in low or "fail" in low):
        return "USB/USRP communication error. Re-plug the B210 on a USB 3.0 port and try again."
    if "winerror 32" in low or "being used by another process" in low:
        return "A file needed by the radio software is in use by another process. Close other SDR programs and retry."
    if "feedback tx failed" in low:
        return "The feedback transmission failed. Check the B210 TX/RX port, antenna and the messages in the Live log."
    return None


# ===================================================================================== parser
RE_CAP = re.compile(r"^CAPTURE (\d+): listening (\d+) s at ([\d.]+) GHz")
RE_FRAME = re.compile(r"^frame found: (.+) mod=(\w+) slots=(\d+) seq=(\d+)\s*$")
RE_ACQ = re.compile(r"^pilot acquired via ([\w-]+): CFO=([+-]?[\d.]+) Hz, coherence=([\d.]+)")
RE_PROV = re.compile(r"^\s*provenance: (\d+)/(\d+) packets received over RF in this receiver run, (\d+) from previous cache")
RE_SNR = re.compile(r"^\s*(?:pilot Es/N0 (-?[\d.]+) dB|pilot Es/N0 UNAVAILABLE) \| CFO (-?[\d.]+) Hz \| peak ([\d.]+)"
                    r"(?: \| level (-?[\d.]+) dBFS rms, clipped ([\d.]+) %)?( CLIPPING - lower RX gain)? \| packets (\d+)/(\d+)\s*$")
RE_SOUND = re.compile(r"^\s*sounding CRC pass: (.*)$")
RE_SOUND_ITEM = re.compile(r"(\w+) (\d+)/(\d+) \(detected (\S+), EVM-SNR (n/a|-?[\d.]+)(?: dB)?\)")
RE_UNMEAS = re.compile(r"^\s*sounding NOT measured for: (.*)$")
RE_DATA = re.compile(r"^\s*data frame (\w+): (\d+)/(\d+) packet slots passed CRC")
RE_SEND = re.compile(r"^\s*sending (new|repeated(?: \((\d+)\))?) feedback #(\d+) for (\d+) s on ([\d.]+) GHz")
RE_FBFAIL = re.compile(r"^\s*FEEDBACK TX FAILED \(burst exit code (-?\d+)\)")
RE_NOTTOLD = re.compile(r"Laptop 1 was NOT told it is complete")
RE_NOFRAME = re.compile(r"^\s*no valid frame in this capture")
RE_SUCCESS = re.compile(r"^SUCCESS: EXACT FILE RECOVERED, SHA-256 verified -> (.+?)\s*$")
RE_SUCCESS_EARLY = re.compile(r"^SUCCESS \(confirmed earlier\): exact SHA-256 verified file saved -> (.+?)\s*$")
RE_STAY = re.compile(r"^\s*Staying up (\d+) s to repeat the confirmation")
RE_INTERRUPT_OK = re.compile(r"^Interrupted\. The verified file is saved: (.+?)\s*$")
RE_STOPERR = re.compile(r"^STOP: (.*)$")
RE_ARGERR = re.compile(r"asdr_mm_rx\.py: error: (.*)$")
RE_SAVED_NAME = re.compile(r"^received_([0-9a-f]{12})_(.+)$")


def split_saved_path(text: str):
    """Path text printed by the backend -> Path (works for Windows or POSIX style text)."""
    return Path(text.strip().strip('"'))


class RxParser:
    """Turns real asdr_mm_rx.py console lines into display state.  Pure Python (no Tk): unit-testable."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.lines = 0
        self.capture_n = 0
        self.capture_secs = None
        self.capture_freq = None
        self.phase = "init"
        self.frame_name = self.frame_mod = self.frame_slots = self.frame_seq = None
        self.seqs = []
        self.acq = None
        self.snr = None
        self.snr_seen = False
        self.cfo = self.peak = self.rms_dbfs = self.clip_pct = None
        self.clipping = False
        self.have = self.total = None
        self.prev_have = 0
        self.new_pkts = None
        self.sounding = {}
        self.unmeasured = []
        self.data = None
        self.air = self.cached = None
        self.fb_last = None
        self.fb_sent = 0
        self.fb_failed = 0
        self.frames_total = 0            # valid frames decoded ("frame found"), repeats included
        self.ack_sent = self.nack_sent = 0       # feedback by content: all packets present = ACK, else NACK
        self.new_sent = self.repeat_sent = 0     # new reports vs. repeated reports
        self.fb_failed_done = False
        self.no_frame = 0
        self.success = False
        self.saved_path = None
        self.success_late = False
        self.linger_secs = None
        self.success_t = None
        self.confirm_bursts = 0
        self.confirm_failed = False
        self.stop_error = None
        self.arg_error = None
        self.max_captures_stop = False
        self.traceback = False
        self._last_send_failed = False

    def feed(self, line: str):
        ev = []
        self.lines += 1
        s = line.rstrip()
        if s.startswith("Traceback (most recent call last)"):
            self.traceback = True
            return ev
        m = RE_CAP.match(s)
        if m:
            self.capture_n, self.capture_secs, self.capture_freq = int(m.group(1)), int(m.group(2)), float(m.group(3))
            self.phase = "capture" if not self.success else "linger"
            self.clipping = False
            ev.append(("CAPTURE", "info", f"Capture {self.capture_n}: listening {self.capture_secs} s at {self.capture_freq:.4f} GHz"))
            return ev
        m = RE_ACQ.match(s)
        if m:
            self.acq = (m.group(1), float(m.group(2)), float(m.group(3)))
            return ev
        m = RE_FRAME.match(s)
        if m:
            self.frame_name, self.frame_mod = m.group(1), m.group(2)
            self.frame_slots, self.frame_seq = int(m.group(3)), int(m.group(4))
            self.frames_total += 1
            if self.frame_seq not in self.seqs:
                self.seqs.append(self.frame_seq)
            self.phase = "decode"
            ev.append(("FRAME", "info", f"Frame detected: {self.frame_name}, {self.frame_mod}, {self.frame_slots} packet slots, TX frame #{self.frame_seq}"))
            return ev
        m = RE_PROV.match(s)
        if m:
            self.air, self.cached = int(m.group(1)), int(m.group(3))
            return ev
        m = RE_SNR.match(s)
        if m:
            self.snr_seen = True
            self.snr = float(m.group(1)) if m.group(1) is not None else None
            self.cfo, self.peak = float(m.group(2)), float(m.group(3))
            self.rms_dbfs = float(m.group(4)) if m.group(4) is not None else None
            self.clip_pct = float(m.group(5)) if m.group(5) is not None else None
            self.clipping = bool(m.group(6))
            self.new_pkts = int(m.group(7)) - self.prev_have
            self.have, self.total = int(m.group(7)), int(m.group(8))
            self.prev_have = self.have
            miss = self.total - self.have
            snr_txt = f"pilot Es/N0 {self.snr:g} dB" if self.snr is not None else "pilot Es/N0 unavailable"
            ev.append(("PACKETS", "info", f"Receiver has {self.have}/{self.total} packets ({self.new_pkts:+d} this capture), "
                       f"{miss} missing; {snr_txt}, CFO {self.cfo:g} Hz"))
            if self.clipping:
                ev.append(("LEVEL", "warn", "Receiver input is clipping - lower the RX gain"))
            return ev
        m = RE_SOUND.match(s)
        if m:
            self.sounding = {}
            for mod, ok, n, det, evm in RE_SOUND_ITEM.findall(m.group(1)):
                self.sounding[mod] = (int(ok), int(n), None if evm == "n/a" else float(evm))
            return ev
        m = RE_UNMEAS.match(s)
        if m:
            self.unmeasured = [x.strip() for x in m.group(1).split(",") if x.strip()]
            return ev
        m = RE_DATA.match(s)
        if m:
            self.data = (m.group(1), int(m.group(2)), int(m.group(3)))
            return ev
        m = RE_SEND.match(s)
        if m:
            kind = "repeated" if m.group(1).startswith("repeated") else "new"
            self.fb_last = {"seq": int(m.group(3)), "kind": kind, "secs": int(m.group(4)), "freq": float(m.group(5)), "failed": False}
            self.fb_sent += 1
            if kind == "repeated":
                self.repeat_sent += 1
            else:
                self.new_sent += 1
            if self.total:                                   # the report describes the packet state printed just before it
                if self.have is not None and self.have >= self.total:
                    self.ack_sent += 1
                else:
                    self.nack_sent += 1
            self.phase = "feedback" if not self.success else "linger"
            self._last_send_failed = False
            if self.success:
                self.confirm_bursts += 1
            txt = (f"Transmitting feedback #{m.group(3)} to Laptop 1 for {m.group(4)} s on {float(m.group(5)):.4f} GHz"
                   if kind == "new" else
                   f"Repeating feedback #{m.group(3)} ({m.group(2) or '?'}) - no newer frame arrived, Laptop 1 may have missed it")
            ev.append(("FEEDBACK", "info", txt))
            return ev
        m = RE_FBFAIL.match(s)
        if m:
            self.fb_failed += 1
            self._last_send_failed = True
            if self.fb_last:
                self.fb_last["failed"] = True
            ev.append(("FEEDBACK", "err", f"Feedback transmission FAILED (burst exit code {m.group(1)}): Laptop 1 did not get this report"))
            return ev
        if RE_NOTTOLD.search(s):
            self.confirm_failed = True
            self.fb_failed_done = True
            ev.append(("FEEDBACK", "err", "Laptop 1 was NOT told the file is complete - stop Laptop 1 manually"))
            return ev
        if RE_NOFRAME.match(s):
            self.no_frame += 1
            ev.append(("CAPTURE", "warn", f"No valid frame in capture {self.capture_n}: is Laptop 1 transmitting?"))
            return ev
        m = RE_SUCCESS.match(s) or RE_SUCCESS_EARLY.match(s)
        if m:
            first = not self.success
            self.success = True
            self.success_late = RE_SUCCESS_EARLY.match(s) is not None
            self.saved_path = m.group(1)
            if first:
                self.success_t = time.monotonic()
                if self.fb_last and not self._last_send_failed and not self.success_late:
                    self.confirm_bursts = 1       # the final report (done=True) was sent just before this line
            if self.total:
                self.have = self.total
            self.phase = "linger"
            if first:
                ev.append(("RESULT", "ok", "EXACT FILE RECOVERED - SHA-256 verified by the receiver"))
            return ev
        m = RE_STAY.match(s)
        if m:
            self.linger_secs = int(m.group(1))
            return ev
        m = RE_INTERRUPT_OK.match(s)
        if m:
            self.success = True
            self.saved_path = self.saved_path or m.group(1)
            return ev
        m = RE_STOPERR.match(s)
        if m:
            if m.group(1).startswith("max captures"):
                self.max_captures_stop = True
            self.stop_error = m.group(1)
            ev.append(("ERROR", "err", m.group(1)))
            return ev
        if s.startswith("STOPPED: max captures"):
            self.max_captures_stop = True
            self.stop_error = s[len("STOPPED: "):]
            ev.append(("RESULT", "err", s))
            return ev
        m = RE_ARGERR.search(s)
        if m:
            self.arg_error = m.group(1)
            ev.append(("ERROR", "err", m.group(1)))
        return ev

    def sounding_text(self):
        if not self.sounding:
            return "-"
        parts = []
        for mod in MODS:
            if mod in self.sounding:
                ok, n, evm = self.sounding[mod]
                parts.append(f"{mod} {ok}/{n} ({'EVM-SNR ' + format(evm, 'g') + ' dB' if evm is not None else 'EVM N/A'})")
        return "   |   ".join(parts)


def final_rx_state(parser: RxParser, rc, user_stopped: bool):
    """The ONLY place that decides the final state of a receiver run.  Returns (state, message)."""
    if parser.success:
        note = ""
        if user_stopped:
            note = " Receiver stopped by user during the confirmation period; the file was already saved and verified."
            if parser.confirm_bursts == 0 or parser.confirm_failed:
                note += " Laptop 1 may not have received the final confirmation - stop it manually if it keeps transmitting."
        elif rc not in (0, None):
            note = f" (receiver process ended with exit code {rc} after recovering the file)"
        return "SUCCESS", "Exact file recovered and SHA-256 verified." + note
    if user_stopped:
        return "STOPPED", "Stopped by user before a complete, SHA-256 verified file was received. Nothing was recovered."
    if parser.max_captures_stop:
        return "FAILED", "Receiver ended: maximum captures reached without a complete verified file."
    if parser.stop_error:
        return "FAILED", parser.stop_error
    if parser.arg_error:
        return "FAILED", parser.arg_error
    return "FAILED", f"The receiver ended without recovering a verified file (exit code {rc})."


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
FREQ_SETTINGS = BASE / "rx_gui_frequency.json"
FREQ_DATA_GHZ, FREQ_FB_GHZ = 2.450, 2.460  # backend defaults (asdr_mm_tx.py --freq / --fb-freq); the backend's own report wins


def freq_args(data_text, fb_text):
    """Validate GHz entries; return backend arguments (B210 tunes 70 MHz to 6 GHz)."""
    global FREQ_DATA_GHZ, FREQ_FB_GHZ
    try:
        d, f = float(data_text), float(fb_text)
    except ValueError:
        raise ValueError("Frequencies must be numbers in GHz, e.g. 2.450")
    if not (0.07 <= d <= 6.0 and 0.07 <= f <= 6.0):
        raise ValueError("Frequencies must be between 0.07 and 6.0 GHz")
    if abs(d - f) < 0.005:
        raise ValueError("Data and feedback frequencies must differ by at least 5 MHz")
    FREQ_DATA_GHZ, FREQ_FB_GHZ = d, f
    return ["--freq", str(round(d * 1e9)), "--fb-freq", str(round(f * 1e9))]


def load_frequency():
    try:
        cfg = json.loads(FREQ_SETTINGS.read_text(encoding="utf-8"))
        return freq_args(cfg["data_ghz"], cfg["feedback_ghz"])
    except (OSError, ValueError, KeyError, TypeError):
        return freq_args("2.450", "2.460")


def save_frequency():
    tmp = FREQ_SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps({"data_ghz": FREQ_DATA_GHZ, "feedback_ghz": FREQ_FB_GHZ}), encoding="utf-8")
    tmp.replace(FREQ_SETTINGS)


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


EXPECTED_REMOTE_SERIAL = "36C3FB3"         # Laptop 1 B210: EXPECTED only - the RF protocol never carries a device serial


class RxLinkMonitor:
    """Wireless-link evidence seen by Laptop 2.  The ONLY forward evidence is a valid frame that asdr_mm_rx.py decoded
    (pilot + CRC-valid metadata; the backend prints 'frame found: ...').  What Laptop 2 can NOT observe is whether its own
    feedback bursts were received by Laptop 1, so the reverse direction is never shown as confirmed here."""

    def __init__(self, expiry=ACTIVITY_EXPIRY_S):
        self.expiry = expiry
        self.reset()

    def reset(self, expiry=None):
        if expiry:
            self.expiry = float(expiry)
        self._events = []
        self._pf = 0
        self._pn = 0
        self.ever = False
        self.last_t = self.last_wall = self.last_seq = None
        self.consec_miss = 0
        self.reconnects = 0
        self._lost_announced = False

    def pop_events(self):
        ev, self._events = self._events, []
        return ev

    def update(self, p, now, wall=None):
        """Call after every parsed backend line."""
        wall = time.time() if wall is None else wall
        if p.frames_total > self._pf:
            first = not self.ever
            was_lost = self._lost_announced
            self._pf = p.frames_total
            self.last_t, self.last_wall, self.last_seq = now, wall, p.frame_seq
            self.consec_miss = 0
            self._lost_announced = False
            self.ever = True
            if first:
                self._events.append(("LINK", "ok", "First valid frame from Laptop 1 decoded - forward wireless path confirmed"))
            elif was_lost:
                self.reconnects += 1
                self._events.append(("LINK", "ok", "Link re-established: a valid frame from Laptop 1 was decoded again"))
        if p.no_frame > self._pn:
            self.consec_miss += p.no_frame - self._pn
            self._pn = p.no_frame

    def tick(self, now, state, success=False):
        """Expiry check (called by the GUI timer): announces ONE 'activity lost' event when the last frame is too old."""
        if state == "RUNNING" and self.ever and not success and not self._lost_announced and self.age(now) > self.expiry:
            self._lost_announced = True
            self._events.append(("LINK", "err", f"Link activity lost: no valid frame from Laptop 1 for {int(self.age(now))} s"))

    def age(self, now):
        return None if self.last_t is None else max(0.0, now - self.last_t)

    def phase(self, now, state, success, disk_ok):
        if success:
            return "file_problem" if disk_ok is False else "recovered"
        running = state == "RUNNING"
        if not self.ever:
            if state == "FAILED":
                return "never_failed"
            if state in ("STOPPED", "STOPPING"):
                return "never_stopped"
            return "waiting_run" if running else "waiting"
        if not running:
            return "ended"
        if self.age(now) > self.expiry:
            return "lost"
        if self.consec_miss:
            return "missed"
        return "received"


def rx_monitor_spec(mon, p, usb, serial, state, now, disk_ok=None, saved_name=None):
    success = bool(p.success)
    key = mon.phase(now, state, success, disk_ok)
    clock = fmt_clock(mon.last_wall)
    age = mon.age(now)
    running = state == "RUNNING"
    miss = mon.consec_miss
    sent_txt = (f"{p.fb_sent} feedback burst(s) transmitted" if p.fb_sent else "no feedback transmitted yet")
    rev_note = "delivery to Laptop 1 is not observable on this laptop"
    T = {
        "waiting": (("warn", "WAITING"),
                    ("idle", "NOT RECEIVING", "Press START RECEIVING, then start the transmitter on Laptop 1."),
                    ("idle", "no frames", False)),
        "waiting_run": (("warn", "WAITING"),
                        ("warn", "WAITING FOR A VALID FRAME FROM LAPTOP 1",
                         f"{miss} capture(s) without a valid frame. Is Laptop 1 transmitting?" if miss else "Listening for the first valid frame."),
                        ("warn", "listening - nothing decoded", False)),
        "received": (("ok", "VALID FRAME RECEIVED"),
                     ("ok", "FORWARD LINK CONFIRMED",
                      f"Valid frame decoded {fmt_age(age or 0)}. Feedback: {sent_txt}; {rev_note}."),
                     ("ok", f"valid frames, last {clock}", True)),
        "missed": (("warn", f"LAST FRAME {clock}"),
                   ("warn", "NO VALID FRAME IN LATEST CAPTURE",
                    f"{miss} capture(s) without a valid frame since {clock} ({fmt_age(age or 0)}). Waiting."),
                   ("warn", "last frame is getting old", False)),
        "lost": (("bad", "ACTIVITY LOST"),
                 ("bad", "LINK ACTIVITY LOST",
                  f"No valid frame since {clock} ({fmt_age(age or 0)}). Is Laptop 1 still transmitting?"),
                 ("bad", "no valid frame", False)),
        "recovered": (("ok", "VALID FRAME RECEIVED" if mon.ever else "FILE VERIFIED"),
                      ("ok", "FILE RECOVERED - SHA-256 VERIFIED",
                       "The verified file proves the forward wireless path. Whether Laptop 1 got the confirmation is shown on Laptop 1."),
                      ("ok", "file received intact", False)),
        "file_problem": (("ok" if mon.ever else "warn", "VALID FRAME RECEIVED" if mon.ever else "UNKNOWN"),
                         ("bad", "CHECK THE SAVED FILE", "The receiver reported success but the saved file could not be verified on disk."),
                         ("warn", "see the received folder", False)),
        "ended": (("warn", f"EARLIER (last {clock})"),
                  ("warn", "RECEIVER STOPPED - NO FILE", f"A valid frame was decoded earlier (last at {clock}), but no verified file was recovered."),
                  ("idle", "stopped", False)),
        "never_failed": (("bad", "NO VALID FRAME"),
                         ("bad", "NO WIRELESS ACTIVITY SEEN", "The run ended without decoding a single valid frame from Laptop 1."),
                         ("bad", "never decoded a frame", False)),
        "never_stopped": (("warn", "NO VALID FRAME"),
                          ("warn", "STOPPED - NOTHING RECEIVED", "Stopped before a valid frame from Laptop 1 was decoded."),
                          ("idle", "stopped", False)),
    }[key]
    act_row, head, fwd = T
    # ---- reverse direction: only what THIS laptop can know -------------------------------------------------------
    if p.fb_sent and p.fb_last and p.fb_last.get("failed"):
        rev = ("bad", "feedback burst FAILED to transmit", False)
    elif p.fb_sent:
        rev = ("warn", f"{p.fb_sent} sent - {rev_note}", running and not success)
    else:
        rev = ("idle", "no feedback sent yet", False)
    f_rx = p.capture_freq if running and p.capture_freq else FREQ_DATA_GHZ
    f_tx = p.fb_last["freq"] if running and p.fb_last else FREQ_FB_GHZ
    src = "reported by the receiver" if running and (p.capture_freq or p.fb_last) else "selected settings, not hardware-confirmed"
    usb_kind, usb_text, usb_detail = usb.evaluate(serial, running=running)
    left = {"kind": act_row[0], "tag": "REMOTE DEVICE - OTHER COMPUTER", "title": "LAPTOP 1 - TRANSMITTER",
            "rows": [("Role", "Transmitter", None), __import__("asdr_identity").remote_row(EXPECTED_REMOTE_SERIAL),
                     ("Wireless data activity", act_row[1], act_row[0]),
                     ("Last valid frame", (f"TX frame #{mon.last_seq} at {clock}" if mon.ever else "none yet"), None)],
            "note": "Its USB port cannot be seen from this laptop and identity is only shown once reported over RF, "
                    "an RF report is not authentication. Only decoded frames count as activity."}
    right = {"kind": usb_kind, "tag": "LOCAL DEVICE - THIS COMPUTER", "title": "LAPTOP 2 - RECEIVER",
             "rows": [("Role", "Receiver", None), ("USRP B210 serial", serial or "N/A", None),
                      ("USB connection", usb_text, usb_kind),
                      ("Data receive frequency", f"{f_rx:.3f} GHz", None),
                      ("Feedback transmit frequency", f"{f_tx:.3f} GHz", None)],
             "note": usb_detail + f"   |   Frequencies: {src}."}
    # ---- metrics -----------------------------------------------------------------------------------------------
    frames = (f"{p.frames_total} valid, last {clock}" + (f" ({fmt_age(age)})" if running and age is not None else "")) if mon.ever else "none yet"
    mod = p.frame_mod if p.frame_mod else "N/A"
    snr = (f"{p.snr:g} dB" if p.snr is not None else "N/A (unavailable)") if p.snr_seen else "N/A"
    evm = "N/A"
    if p.frame_mod and p.frame_mod in p.sounding and p.sounding[p.frame_mod][2] is not None:
        evm = f"{p.sounding[p.frame_mod][2]:g} dB ({p.frame_mod} sounding)"
    pk = f"{p.have:,} / {p.total:,} received, {p.total - p.have:,} missing" if p.total else "N/A"
    fbtx = (f"{p.ack_sent} ACK / {p.nack_sent} NACK" + (f", {p.fb_failed} failed" if p.fb_failed else "")) if p.fb_sent else "none sent"
    rep = f"{p.repeat_sent} repeated ({p.new_sent} new)" if p.fb_sent else "N/A"
    if success:
        sha = ("ok", "VERIFIED by receiver") if disk_ok is not False else ("bad", "reported, file check FAILED")
    elif state == "FAILED":
        sha = ("bad", "NOT verified")
    elif state == "STOPPED":
        sha = ("warn", "NOT verified (stopped)")
    elif running:
        sha = ("warn", "WAITING")
    else:
        sha = ("idle", "N/A")
    metrics = [("Actual frame reception", frames, act_row[0] if mon.ever else None),
               ("Received modulation", mod, None), ("SNR (pilot Es/N0)", snr, None), ("EVM-based SNR (sounding)", evm, None),
               ("Packets received / missing", pk, None), ("ACK / NACK feedback transmitted", fbtx, None),
               ("Repeated feedback events", rep, None), ("SHA-256 verification", sha[1], sha[0]),
               ("Recovered file", saved_name or "-", "ok" if (saved_name and success and disk_ok) else None)]
    return {"left": left, "right": right, "key": key,
            "center": {"headline": head,
                       "fwd": {"kind": fwd[0], "state": fwd[1], "active": fwd[2], "label": f"DATA {f_rx:.3f} GHz   Laptop 1 \u2192 Laptop 2"},
                       "rev": {"kind": rev[0], "state": rev[1], "active": rev[2], "label": f"FEEDBACK {f_tx:.3f} GHz   Laptop 2 \u2192 Laptop 1"}},
            "metrics": metrics}


# ===================================================================================== GUI
class RxGui:
    def __init__(self, root):
        self.root = root
        root.title("Adaptive SDR | Laptop 2 - Receiver | Scroll Fix")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1240, sw - 40), min(1010, sh - 70)
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        root.minsize(min(980, w), min(640, h))
        root.configure(bg=C_BG)
        self.q = queue.Queue()
        self.parser = RxParser()
        self.state = "IDLE"
        self.token = 0
        self.proc = None
        self.user_stopped = False
        self.finalized = True
        self.cmd = None
        self.env_info = {}
        self.run_start = None
        self.log_path = None
        self.tail = []
        self.saved_file = None             # Path of the verified recovered file (after disk check)
        self.disk_ok = None
        self.disk_sha = None
        self._in_drain = False
        self.lock = SingleInstance(".rx_gui.lock")
        self.v_serial = tk.StringVar(value="36C3FE5")
        self.m = {}
        self.mon = RxLinkMonitor()         # wireless-link evidence (valid frames only)
        self.usb = UsbStatus()             # local USRP, from the read-only UHD query
        self._mon_visible = True
        self._mon_phase = 0
        self._mon_err = False
        self._mon_open_state = None
        self._usb_busy = False
        self._usb_last = time.monotonic()
        self.selected_freq_args = load_frequency()
        self._fonts()
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.set_banner("idle", "READY", "Press START RECEIVING, then start the transmitter on Laptop 1. No RF is emitted until you start.")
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
        self.F = {"base": (fam, 10), "bold": (fam, 10, "bold"), "big": (fam, 15, "bold"), "btn": (fam, 12, "bold"),
                  "mono": (mono, 9), "small": (fam, 9)}
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", font=self.F["base"], background=C_BG)
        st.configure("TLabelframe", background=C_BG)
        st.configure("TLabelframe.Label", font=self.F["bold"], foreground=C_HEAD, background=C_BG)
        st.configure("TLabel", background=C_BG)
        st.configure("Go.TButton", font=self.F["btn"], padding=(16, 9))
        st.configure("Stop.TButton", font=self.F["btn"], padding=(16, 9))
        st.configure("Open.TButton", font=self.F["btn"], padding=(16, 9))
        st.configure("Treeview", rowheight=22, font=self.F["small"])
        st.configure("Treeview.Heading", font=self.F["bold"])

    def _build(self):
        outer = ttk.Frame(self.root)
        outer.pack(fill="both", expand=True)
        self.page_canvas = tk.Canvas(outer, bg=C_BG, highlightthickness=0)
        page_scroll = ttk.Scrollbar(outer, orient="vertical", command=self.page_canvas.yview)
        page_scroll.pack(side="right", fill="y")
        self.page_canvas.pack(side="left", fill="both", expand=True)
        self.page_canvas.configure(yscrollcommand=page_scroll.set)
        r = ttk.Frame(self.page_canvas)
        self.page_frame = r
        page_window = self.page_canvas.create_window((0, 0), window=r, anchor="nw")
        r.bind("<Configure>", lambda e: self.page_canvas.configure(scrollregion=self.page_canvas.bbox("all")))
        self.page_canvas.bind("<Configure>", lambda e: self.page_canvas.itemconfigure(page_window, width=e.width))
        self.root.bind_all("<MouseWheel>", self._page_wheel, add="+")
        self.root.bind_all("<Button-4>", self._page_wheel, add="+")
        self.root.bind_all("<Button-5>", self._page_wheel, add="+")
        self.page_canvas.configure(yscrollincrement=24)
        head = tk.Frame(r, bg=C_HEAD)
        head.pack(fill="x")
        left = tk.Frame(head, bg=C_HEAD)
        left.pack(side="left", padx=16, pady=6)
        tk.Label(left, text="Adaptive SDR Multimedia System - Receiver (Laptop 2)", font=self.F["big"], fg="white", bg=C_HEAD).pack(anchor="w")
        self.v_rf = tk.StringVar(value=f"Selected: receive {FREQ_DATA_GHZ:.4f} GHz | feedback {FREQ_FB_GHZ:.4f} GHz (applies on Start Receiving)")
        tk.Label(left, textvariable=self.v_rf, font=self.F["small"], fg="#c9d8ea", bg=C_HEAD).pack(anchor="w")
        self.badge = tk.Label(head, text="", font=self.F["bold"], padx=14, pady=6)
        self.badge.pack(side="right", padx=16)

        act = ttk.Frame(r, padding=(12, 8, 12, 0))
        act.pack(fill="x")
        self.b_start = ttk.Button(act, text="START RECEIVING", style="Go.TButton", command=self.start)
        self.b_start.pack(side="left")
        self.b_stop = ttk.Button(act, text="STOP", style="Stop.TButton", command=self.stop, state="disabled")
        self.b_stop.pack(side="left", padx=8)
        self.b_open = ttk.Button(act, text="OPEN RECEIVED FILE", style="Open.TButton", command=self.open_file, state="disabled")
        self.b_open.pack(side="left", padx=(24, 0))
        ttk.Button(act, text="Open logs folder", command=self.open_logs).pack(side="right")
        ttk.Button(act, text="Open received folder", command=self.open_folder).pack(side="right", padx=8)
        self._build_monitor()

        body = ttk.Frame(r, padding=(12, 8, 12, 6))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(1, weight=1, minsize=150)

        col = ttk.Frame(body)
        col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        f1 = ttk.LabelFrame(col, text=" 1. Radio ", padding=8)
        f1.pack(fill="x")
        rs = ttk.Frame(f1)
        rs.pack(fill="x")
        ttk.Label(rs, text="B210 serial:").pack(side="left")
        self.v_fd = tk.StringVar(value=str(FREQ_DATA_GHZ))
        self.v_fb = tk.StringVar(value=str(FREQ_FB_GHZ))
        rq = ttk.Frame(f1)
        rq.pack(fill="x", pady=(4, 0))
        ttk.Label(rq, text="Data GHz:").pack(side="left")
        self.e_fd = ttk.Entry(rq, textvariable=self.v_fd, width=7)
        self.e_fd.pack(side="left", padx=(2, 8))
        ttk.Label(rq, text="Feedback GHz:").pack(side="left")
        self.e_fb = ttk.Entry(rq, textvariable=self.v_fb, width=7)
        self.e_fb.pack(side="left", padx=2)
        self.b_apply_freq = ttk.Button(rq, text="Apply", command=self.apply_frequency)
        self.b_apply_freq.pack(side="left", padx=4)
        for entry in (self.e_fd, self.e_fb):
            entry.bind("<Return>", lambda event: self.apply_frequency())
        ttk.Label(f1, text="Stop receiving before changing frequency. Apply, then Start Receiving.", wraplength=400).pack(anchor="w")
        ttk.Label(f1, text="Ports: data in RX2, feedback TX/RX. Same values on both laptops. Use only antenna-rated, legally permitted frequencies.", wraplength=400).pack(anchor="w")
        self.e_serial = ttk.Entry(rs, textvariable=self.v_serial, width=14)
        self.e_serial.pack(side="left", padx=8)
        self.b_usrp = ttk.Button(rs, text="Auto Detect USRP", command=self.check_usrp_clicked)
        self.b_usrp.pack(side="left")
        self.v_env = tk.StringVar(value="Checking GNU Radio / Radioconda environment...")
        tk.Label(f1, textvariable=self.v_env, bg=C_BG, fg="#56657a", justify="left", wraplength=400, anchor="w", font=self.F["small"]).pack(fill="x", pady=(3, 0))
        tk.Label(f1, text="Every run starts a fresh session: old cached packets are ignored, so a result is a genuine new wireless transfer. "
                 "While receiving, this laptop transmits short feedback bursts (ACK/NACK + missing packets) to Laptop 1.",
                 bg=C_BG, fg="#56657a", justify="left", wraplength=400, anchor="w", font=self.F["small"]).pack(fill="x", pady=(3, 0))

        f3 = ttk.LabelFrame(col, text=" 2. Recovered file ", padding=8)
        f3.pack(fill="x", pady=(6, 0))
        self.rf = {}
        g = ttk.Frame(f3)
        g.pack(fill="x")
        for i, (key, lab) in enumerate((("name", "File name"), ("where", "Saved in"), ("size", "Size"), ("sha", "SHA-256"), ("check", "Disk check"))):
            ttk.Label(g, text=lab + ":", foreground="#56657a").grid(row=i, column=0, sticky="nw", padx=(0, 8))
            v = tk.StringVar(value="-")
            ttk.Label(g, textvariable=v, wraplength=300, justify="left", font=self.F["mono"] if key in ("sha", "where") else self.F["bold"]).grid(row=i, column=1, sticky="w")
            self.rf[key] = v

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
        self.v_prog = tk.StringVar(value="Packets received: -")
        ttk.Label(pb, textvariable=self.v_prog, font=self.F["bold"]).pack(side="left", padx=(10, 0))

        grid = ttk.LabelFrame(rc, text=" Live receiver data (only what the backend reports) ", padding=6)
        grid.pack(fill="both", expand=True, pady=(5, 0))
        fields = (("cap", "Capture"), ("frame", "Frame / modulation"), ("pk", "Packets / missing"), ("new", "New this capture"),
                  ("later", "Later (repair) frames"), ("snr", "SNR (pilot Es/N0)"), ("cfo", "Carrier offset"), ("lvl", "Input level"),
                  ("data", "Data frame CRC"), ("fb", "Feedback to Laptop 1"),
                  ("fbn", "Feedback sent / failed"), ("prov", "Packets over RF"), ("sha", "SHA-256 check"), ("el", "Elapsed"))
        for i, (k, lab) in enumerate(fields):
            rr_, cc = divmod(i, 2)
            ttk.Label(grid, text=lab + ":", foreground="#56657a", wraplength=125).grid(row=rr_, column=cc * 2, sticky="nw", padx=(0, 6), pady=1)
            v = tk.StringVar(value="-")
            ttk.Label(grid, textvariable=v, font=self.F["bold"], wraplength=185, justify="left").grid(row=rr_, column=cc * 2 + 1, sticky="nw", padx=(0, 14), pady=1)
            self.m[k] = v
        srow = (len(fields) + 1) // 2
        ttk.Label(grid, text="Sounding (CRC pass, EVM-SNR):", foreground="#56657a", wraplength=125).grid(row=srow, column=0, sticky="nw", padx=(0, 6), pady=1)
        vs = tk.StringVar(value="-")
        ttk.Label(grid, textvariable=vs, font=self.F["bold"], wraplength=520, justify="left").grid(row=srow, column=1, columnspan=3, sticky="nw", pady=1)
        self.m["sound"] = vs
        grid.columnconfigure(1, weight=1)
        grid.columnconfigure(3, weight=1)

        nb = ttk.Notebook(body)
        nb.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
        ev = ttk.Frame(nb)
        nb.add(ev, text="  Events (captures, frames, packets, feedback)  ")
        self.tree = ttk.Treeview(ev, columns=("time", "type", "detail"), show="headings", height=4)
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
        nb.select(lg)
        self.log = scrolledtext.ScrolledText(lg, font=self.F["mono"], wrap="word", height=12, state="disabled", bg="#fbfcfe")
        self.log.pack(fill="both", expand=True)
        self.log.bind("<MouseWheel>", self._page_wheel)
        self.log.bind("<Button-4>", self._page_wheel)
        self.log.bind("<Button-5>", self._page_wheel)
        self.tree.bind("<MouseWheel>", self._page_wheel)
        self.tree.bind("<Button-4>", self._page_wheel)
        self.tree.bind("<Button-5>", self._page_wheel)
        for tag, kw in (("err", {"foreground": "#b3261e"}), ("ok", {"foreground": "#0f6b2f", "font": self.F["mono"] + ("bold",)}),
                        ("warn", {"foreground": "#9a5b00"}), ("dim", {"foreground": "#8090a5"}),
                        ("hdr", {"foreground": "#12355b", "font": self.F["mono"] + ("bold",)})):
            self.log.tag_configure(tag, **kw)
        ttk.Label(body, text="A file is accepted only when the receiver itself reports the exact SHA-256 match.",
                  foreground="#56657a", font=self.F["small"]).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def _page_wheel(self, event):
        delta = getattr(event, "delta", 0)
        direction = -1 if delta > 0 or getattr(event, "num", 0) == 4 else 1
        steps = direction * max(1, abs(int(delta / 120))) * 3
        widget = event.widget
        if isinstance(widget, (tk.Text, ttk.Treeview)):
            lo, hi = widget.yview()
            if (direction < 0 and lo > 0) or (direction > 0 and hi < 1):
                widget.yview_scroll(steps, "units")
                return "break"
        self.page_canvas.yview_scroll(steps, "units")
        return "break"

    # ------------------------------------------------------------------ wireless device monitor
    def _build_monitor(self):
        mf = ttk.LabelFrame(self.page_frame, text=" Wireless device monitor - one USRP B210 on each laptop ", padding=(8, 4, 8, 6))
        mf.pack(fill="x", padx=12, pady=(8, 0))
        bar = ttk.Frame(mf)
        bar.pack(fill="x")
        self.b_mon_toggle = ttk.Button(bar, text="Hide monitor", command=self.toggle_monitor)
        self.b_mon_toggle.pack(side="right")
        self.b_mon_open = ttk.Button(bar, text="OPEN RECOVERED FILE", command=self.open_file, state="disabled")
        self.b_mon_open.pack(side="right", padx=8)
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
        p = self.parser
        saved = None
        if self.saved_file:
            saved = self.saved_file.name
        elif p.success and p.saved_path:
            saved = split_saved_path(p.saved_path).name
        return rx_monitor_spec(self.mon, p, self.usb, validate_serial(raw) or raw, self.state, time.monotonic(), self.disk_ok, saved)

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
            self.mon.tick(time.monotonic(), self.state, self.parser.success)
            self._mon_flush()
            want = "normal" if (self.saved_file and self.disk_ok) else "disabled"
            if want != self._mon_open_state:
                self._mon_open_state = want
                self.b_mon_open.configure(state=want)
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
            py, env = self.get_env()
        except Exception as exc:
            self.q.put(("usb_auto", "unknown", [], (str(exc).splitlines() or ["environment problem"])[0]))
            return
        state, serials, note = check_usrp(py, env, timeout=25)
        self.q.put(("usb_auto", state, serials, note))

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
        follow = self.log.yview()[1] >= 0.999
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag or ())
        if int(self.log.index("end-1c").split(".")[0]) > 5000:
            self.log.delete("1.0", "600.0")
        if follow:
            self.log.see("end")
        self.log.configure(state="disabled")

    def add_event(self, kind, level, text):
        stamp = datetime.now().strftime("%H:%M:%S")
        follow = self.tree.yview()[1] >= 0.999
        iid = self.tree.insert("", "end", values=(stamp, kind, text), tags=(level,))
        kids = self.tree.get_children()
        if len(kids) > 400:
            self.tree.delete(*kids[:50])
        if follow:
            self.tree.see(iid)

    def _controls(self, running: bool):
        idle = "disabled" if running else "normal"
        for w in (self.b_start, self.e_serial, self.e_fd, self.e_fb, self.b_usrp, self.b_apply_freq):
            w.configure(state=idle)
        self.b_stop.configure(state="normal" if running else "disabled")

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
        self.q.put(("env", res))

    def get_env(self):
        """Blocking (worker threads only).  Returns (python, env)."""
        if DS is None:
            raise RuntimeError(DS_ERROR)
        if self.env_info.get("ok"):
            return self.env_info["py"], self.env_info["env"]
        py, env = DS.discover(True)
        self.env_info.update(ok=True, py=py, env=env)
        return py, env

    def check_usrp_clicked(self):
        if self.state not in IDLE_STATES:
            return
        if self._usb_busy:
            self.v_env.set("USRP detection already in progress. Please wait.")
            return
        serial = self.v_serial.get().strip()
        self._usb_busy = True
        self.b_start.configure(state="disabled")
        self.b_usrp.configure(state="disabled")
        self.v_env.set("Checking for USRP devices (UHD)...")
        threading.Thread(target=self._usrp_worker, args=(serial,), daemon=True).start()

    def _usrp_worker(self, serial):
        try:
            py, env = self.get_env()
        except Exception as exc:
            self.q.put(("usrp_manual", "unknown", [], str(exc).splitlines()[0], serial))
            return
        state, serials, note = check_usrp(py, env)
        self.q.put(("usrp_manual", state, serials, note, serial))

    # ------------------------------------------------------------------ start
    def apply_frequency(self):
        if self.state in ("PREPARING", "RUNNING", "STOPPING"):
            return
        try:
            self.selected_freq_args = freq_args(self.v_fd.get(), self.v_fb.get())
            save_frequency()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Invalid frequency", str(exc))
            return
        self.v_rf.set(f"Selected: receive {FREQ_DATA_GHZ:.4f} GHz | feedback {FREQ_FB_GHZ:.4f} GHz (applies on Start Receiving)")
        self.redraw_monitor()

    def start(self):
        if self.state in ("PREPARING", "RUNNING", "STOPPING"):
            return
        serial = validate_serial(self.v_serial.get())
        if not serial:
            messagebox.showerror("Cannot start", "The B210 serial number is empty or contains invalid characters.")
            return
        try:
            self.selected_freq_args = freq_args(self.v_fd.get(), self.v_fb.get())
            save_frequency()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Invalid frequency", str(exc))
            return
        if not messagebox.askokcancel("Authorize feedback RF",
                                      f"Start receiving at {FREQ_DATA_GHZ:.3f} GHz (B210 {serial}) and transmit short feedback bursts at {FREQ_FB_GHZ:.3f} GHz, gain 40 dB?\n\n"
                                      "Make sure the RX2 and TX/RX antennas are connected and the RF setup is legal.", icon="warning"):
            return
        self._begin(serial, skip_dup=False)

    def _begin(self, serial, skip_dup):
        self.token += 1
        tok = self.token
        self.state = "PREPARING"
        self.user_stopped = False
        self.finalized = False
        self._controls(True)
        self.set_banner("info", "PREPARING...", "Checking the Radioconda / GNU Radio environment and looking for other SDR processes. The window stays usable.")
        self._set_badge("info", "PREPARING (no RF yet)")
        self.bar.configure(mode="indeterminate")
        self.bar.start(60)
        threading.Thread(target=self._preflight, args=(tok, serial, skip_dup), daemon=True).start()

    def _preflight(self, tok, serial, skip_dup):
        try:
            py, env = self.get_env()
        except Exception as exc:
            self.q.put(("pre_fail", tok, "GNU Radio / UHD environment problem", str(exc)))
            return
        if not skip_dup:
            procs = find_sdr_processes()
            if procs is None:
                self.q.put(("pre_note", tok, "Could not check for other SDR processes (continuing)."))
            elif procs:
                self.q.put(("pre_dup", tok, procs, serial))
                return
        usrp = check_usrp(py, env)
        self.q.put(("pre_ok", tok, py, env, usrp, serial))

    def _launch(self, tok, py, env, serial):
        try:
            if DS is None:
                raise RuntimeError(DS_ERROR)
            cmd = list(DS.rx_command(py, serial=serial))
            for flag in ("--freq", "--fb-freq"):
                while flag in cmd:
                    i = cmd.index(flag)
                    del cmd[i:i+2]
                cmd = [arg for arg in cmd if not arg.startswith(flag + "=")]
            cmd += self.selected_freq_args
        except Exception as exc:
            self._reset_idle("Cannot build the receiver command", str(exc))
            return
        env = dict(env)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        self.v_rf.set(f"USRP B210 | receive {FREQ_DATA_GHZ:.3f} GHz (RX2), feedback transmit {FREQ_FB_GHZ:.3f} GHz")
        self.cmd = cmd
        self.parser = RxParser()
        self.mon.reset(activity_expiry(cmd))
        self.usb.clear_backend_error()
        self.tail = []
        self.saved_file = self.disk_ok = self.disk_sha = None
        self.tree.delete(*self.tree.get_children())
        for k in self.rf:
            self.rf[k].set("-")
        self.b_open.configure(state="disabled")
        for k in self.m:
            self.m[k].set("-")
        self.bar.stop()
        self.bar.configure(mode="indeterminate")
        self.bar.start(60)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = None
        for d in (LOG_DIR, Path(tempfile.gettempdir()) / "asdr_demo_logs"):
            try:
                d.mkdir(parents=True, exist_ok=True)
                self.log_path = d / f"rx_{stamp}.txt"
                self.log_path.write_text("", encoding="utf-8")
                break
            except OSError:
                self.log_path = None
        self.log_line("")
        self.log_line("=== REAL RECEIVER (RF receive + feedback transmit) ===", "hdr")
        self.log_line("[GUI] Python: " + str(py))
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
            self._reset_idle("Could not start the receiver process", str(exc))
            return
        self.state = "RUNNING"
        self.run_start = time.monotonic()
        threading.Thread(target=self._reader, args=(self.proc, tok, self.log_path), daemon=True).start()
        self.set_banner("rf", "STARTING RECEIVER...", "Initializing GNU Radio / UHD. The first capture starts in a moment; the window stays responsive.")
        self._set_badge("rf", "RECEIVING (feedback RF enabled)")
        self.m["sha"].set("not yet verified")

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
            was = self.parser.success
            if text.startswith("IDENTITY|"):
                import asdr_identity
                if not getattr(self, "idmon", None) or not self.idmon.w.winfo_exists():
                    self.idmon = asdr_identity.Monitor(self.e_serial, 2)
                self.idmon.feed(text)
            for ek, lvl, et in self.parser.feed(text):
                self.add_event(ek, lvl, et)
            self._mon_line(text)
            if self.parser.success and not was:
                self._on_success()
        elif kind == "exit":
            _, tok, rc = item
            if tok == self.token:
                self._finalize(rc)
        elif kind == "disk":
            _, tok, path, ok, sha, size, msg = item
            if tok == self.token:
                self._disk_result(path, ok, sha, size, msg)
        elif kind == "env":
            res = item[1]
            self.env_info = res
            if res.get("ok"):
                self.root.after(300, self._usb_auto)
                self.v_env.set(f"Environment OK - GNU Radio + UHD found.\n{res['py']}")
            else:
                self.v_env.set("GNU Radio / UHD NOT found: receiving is disabled. Run CHECK_THIS_PC.bat. "
                               + (res.get("msg", "").splitlines()[0] if res.get("msg") else ""))
        elif kind == "usrp_manual":
            _, state, serials, note, serial = item
            self._usb_busy = False
            if self.state not in IDLE_STATES:
                return
            self.usb.set_result(state, serials, note)
            self._usb_last = time.monotonic()
            self.b_start.configure(state="normal")
            self.b_usrp.configure(state="normal" if self.state not in ("PREPARING", "RUNNING", "STOPPING") else "disabled")
            if state == "found" and len(serials) == 1:
                self.v_serial.set(serials[0])
                serial = serials[0]
            if state == "found" and len(serials) > 1:
                self.v_env.set("Multiple USRPs detected: " + ", ".join(serials) + ". Enter the desired serial.")
            else:
                self.v_env.set(self._usrp_message(state, serials, note, serial))
            self.redraw_monitor()
        elif kind == "usb_auto":
            _, state, serials, note = item
            self._usb_busy = False
            if self.state in IDLE_STATES:               # a result that arrives after a run has started is discarded
                self.usb.set_result(state, serials, note)
                if state == "found" and len(serials) == 1:
                    self.v_serial.set(serials[0])
                self.v_env.set(self._usrp_message(state, serials, note, self.v_serial.get().strip()))
        elif kind == "pre_note":
            if item[1] == self.token:
                self.log_line("[GUI] WARNING " + item[2])
        elif kind == "pre_fail":
            _, tok, title, msg = item
            if tok == self.token and self.state == "PREPARING":
                self._reset_idle(title, msg, dialog=True)
        elif kind == "pre_dup":
            _, tok, procs, serial = item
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
                    self._begin(serial, skip_dup=True)
                else:
                    self._reset_idle("Not started", "Another SDR process is running. Close it first (to avoid two programs using one USRP).", dialog=False)
        elif kind == "pre_ok":
            _, tok, py, env, usrp, serial = item
            if tok != self.token or self.state != "PREPARING":
                return
            state, serials, note = usrp
            self.usb.set_result(state, serials, note)
            if state in ("found", "none"):
                if not [s for s in serials if s.upper() == serial.upper()]:
                    msg = self._usrp_message(state, serials, note, serial)
                    if not messagebox.askyesno("USRP not detected", msg + "\n\nStart anyway?", icon="warning", default="no"):
                        self._reset_idle("Not started", msg, dialog=False)
                        return
            elif state == "unknown" and note:
                self.log_line("[GUI] WARNING " + note)
            self._launch(tok, py, env, serial)

    def _usrp_message(self, state, serials, note, serial):
        if state == "found":
            if any(s.upper() == serial.upper() for s in serials):
                return f"USRP with serial {serial} detected by UHD. (Detected: {', '.join(serials)})"
            return f"UHD found USRP serial(s) {', '.join(serials)} but NOT {serial}. Check the serial number in the box."
        if state == "none":
            return "UHD found NO USRP device. Check the USB 3.0 cable and the driver."
        return "USRP could not be pre-checked: " + (note or "unknown reason") + ". The receiver will still try."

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

    # ------------------------------------------------------------------ success handling
    def _on_success(self):
        """Backend printed the SHA-256 success line: check the saved file on disk (in a thread)."""
        p = self.parser
        self.m["sha"].set("VERIFIED by receiver")
        self.bar.stop()
        self.bar.configure(mode="determinate", value=100)
        self.set_banner("ok", "SUCCESS - EXACT FILE RECOVERED", "The receiver verified the exact SHA-256. Checking the saved file...")
        path = split_saved_path(p.saved_path or "")
        self.rf["name"].set(path.name or "-")
        self.rf["where"].set(str(path.parent))
        threading.Thread(target=self._disk_worker, args=(self.token, path), daemon=True).start()

    def _disk_worker(self, tok, path):
        try:
            if not path.is_file():
                self.q.put(("disk", tok, path, False, None, 0, "File not found at the reported location."))
                return
            h = hashlib.sha256()
            size = 0
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
                    size += len(chunk)
            self.q.put(("disk", tok, path, True, h.hexdigest(), size, ""))
        except OSError as exc:
            self.q.put(("disk", tok, path, False, None, 0, f"Could not read the saved file: {exc}"))

    def _disk_result(self, path, ok, sha, size, msg):
        self.disk_ok = ok
        self.disk_sha = sha
        if not ok:
            self.rf["check"].set("PROBLEM: " + msg)
            self.add_event("RESULT", "err", f"Receiver reported success but: {msg} ({path})")
            self.set_banner("err", "CHECK THE SAVED FILE", f"The receiver reported success, but: {msg}\n{path}")
            return
        self.saved_file = path
        self.rf["name"].set(path.name)
        self.rf["where"].set(str(path.parent))
        self.rf["size"].set(f"{size:,} bytes")
        self.rf["sha"].set(sha)
        mm = RE_SAVED_NAME.match(path.name)
        if mm:
            same = sha.startswith(mm.group(1))
            self.rf["check"].set("File exists; SHA-256 matches the session ID in the file name" if same else "File exists but its SHA-256 does NOT match the file name's session ID!")
            self.rf["name"].set(f"{path.name}\n(original name: {mm.group(2)})")
            if not same:
                self.add_event("WARNING", "err", "Saved file's SHA-256 does not match the session ID in its name")
        else:
            self.rf["check"].set("File exists on disk")
        self.b_open.configure(state="normal")
        self.add_event("RESULT", "ok", f"Recovered file saved: {path.name} ({size:,} bytes)")
        if self.state in ("RUNNING", "STOPPING"):
            self._linger_banner()

    # ------------------------------------------------------------------ stop / finish
    def stop(self):
        if self.state == "PREPARING":
            self.token += 1
            self.state = "IDLE"
            self.finalized = True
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
        if self.parser.success:
            self.set_banner("ok", "SUCCESS - EXACT FILE RECOVERED", "Stopping the receiver. The recovered file is already saved and verified.")
        else:
            self.set_banner("warn", "STOPPING...", "Stopping the receiver and its radio helper processes.")
        threading.Thread(target=kill_tree, args=(self.proc,), daemon=True).start()

    def _finalize(self, rc):
        if self.finalized:
            return
        self.finalized = True
        self.bar.stop()
        self.bar.configure(mode="determinate")
        p = self.parser
        state, msg = final_rx_state(p, rc, self.user_stopped)
        if state == "SUCCESS" and self.disk_ok is None:       # background file check not finished yet: check now
            try:
                self.disk_ok = split_saved_path(p.saved_path or "").is_file()
            except OSError:
                self.disk_ok = False
        if state == "SUCCESS" and self.disk_ok is False:
            state, msg = "FAILED", "The receiver reported success but the saved file could not be found or read. Check the 'received' folder."
        self.state = state
        self.log_line(f"=== Process finished (exit code {rc}) ===", "hdr")
        self._controls(False)
        self.proc = None
        self._set_badge("idle", "RF OFF - READY")
        if state == "SUCCESS":
            self.set_banner("ok", "SUCCESS - EXACT FILE RECOVERED", msg)
            self.bar.configure(value=100)
            self.m["sha"].set("VERIFIED by receiver")
        elif state == "STOPPED":
            self.set_banner("warn", "STOPPED BY USER", msg)
        else:
            expl = friendly_error(self.tail)
            self.set_banner("err", "FAILED - NO VERIFIED FILE", (expl or msg) + ("\nSee the Live log tab for details." if not expl else ""))
        self.add_event("RESULT", {"SUCCESS": "ok", "STOPPED": "warn"}.get(state, "err"), f"{state}: {msg}")
        self.refresh()
        self._mon_flush()
        self.redraw_monitor()
        self.root.after(3000, self._usb_auto)          # radio is free again: refresh the local USB state

    # ------------------------------------------------------------------ display refresh
    def refresh(self):
        p, m = self.parser, self.m
        if p.lines == 0:
            return
        m["cap"].set(f"#{p.capture_n} ({p.capture_secs} s window)" if p.capture_n else "-")
        if p.frame_name:
            m["frame"].set(f"{p.frame_name} ({p.frame_mod}, {p.frame_slots} slots, TX frame #{p.frame_seq})")
        else:
            m["frame"].set("no frame detected yet" if p.capture_n else "-")
        if p.total:
            miss = p.total - p.have
            m["pk"].set(f"{p.have:,} / {p.total:,} received, {miss:,} missing")
            self.v_prog.set(f"Packets received: {p.have:,} / {p.total:,}  ({100 * p.have / p.total:.0f} %)")
            if str(self.bar.cget("mode")) == "indeterminate":
                self.bar.stop()
                self.bar.configure(mode="determinate")
            self.bar.configure(value=100 * p.have / p.total)
            m["new"].set(f"{p.new_pkts:+d} packet(s)" if p.new_pkts is not None else "-")
        m["later"].set(f"{max(0, len(p.seqs) - 1)} (frame #s seen: {', '.join(map(str, p.seqs[-6:]))})" if p.seqs else "-")
        if p.snr_seen:
            m["snr"].set(f"{p.snr:g} dB" if p.snr is not None else "N/A (pilot SNR unavailable)")
            m["cfo"].set(f"{p.cfo:g} Hz")
            lvl = f"peak {p.peak:g}" + (f", {p.rms_dbfs:g} dBFS rms, clipped {p.clip_pct:g} %" if p.rms_dbfs is not None else "")
            m["lvl"].set(lvl + ("  - CLIPPING: lower RX gain" if p.clipping else ""))
        elif p.capture_n:
            m["snr"].set("N/A (no frame decoded)")
            m["cfo"].set("N/A")
            m["lvl"].set("N/A")
        m["data"].set(f"{p.data[0]}: {p.data[1]}/{p.data[2]} packet slots passed CRC" if p.data else "-")
        txt = p.sounding_text()
        if p.unmeasured:
            visible = [m for m in p.unmeasured if m in MODS]
            if visible:
                txt += ("   |   " if txt != "-" else "") + "not measured: " + ", ".join(visible)
        m["sound"].set(txt)
        if p.fb_last:
            fb = p.fb_last
            m["fb"].set(f"#{fb['seq']} ({fb['kind']}), {fb['secs']} s" + (" - FAILED" if fb["failed"] else ""))
        else:
            m["fb"].set("none sent yet" if p.capture_n else "-")
        m["fbn"].set(f"{p.fb_sent} sent / {p.fb_failed} failed" if p.capture_n else "-")
        if p.air is not None:
            m["prov"].set(f"{p.air} this run, {p.cached} from cache")
        if self.state in ("RUNNING", "STOPPING") and not p.success:
            self._running_detail()
        elif p.success and self.state in ("RUNNING",):
            self._linger_banner()

    def _linger_banner(self):
        p = self.parser
        total = p.linger_secs or LINGER_DEFAULT
        left = max(0, total - int(time.monotonic() - (p.success_t or time.monotonic())))
        sent = (f"Confirmation bursts sent to Laptop 1: {p.confirm_bursts}. " if p.confirm_bursts else "")
        if p.confirm_failed:
            sent = "WARNING: Laptop 1 was not told the file is complete - stop Laptop 1 manually. "
        self.set_banner("ok", "SUCCESS - EXACT FILE RECOVERED",
                        f"SHA-256 verified. The file is saved. {sent}Confirmation period: about {left} s left "
                        "(repeating the confirmation so Laptop 1 stops). You may press STOP now - the SUCCESS result stays.")

    def _running_detail(self):
        p = self.parser
        if p.phase == "init":
            self.set_banner("rf", "INITIALIZING GNU RADIO / UHD...", "Loading the radio software. This can take a few seconds; the window stays responsive.")
        elif p.phase == "capture":
            self.set_banner("rf", f"RECEIVING - capture {p.capture_n}", f"Listening for Laptop 1 for {p.capture_secs} s at {p.capture_freq:.4f} GHz. "
                            f"{'No frame found yet - is Laptop 1 transmitting?' if not p.frame_name else 'Decoding follows the capture.'}")
        elif p.phase == "decode":
            self.set_banner("rf", f"FRAME RECEIVED - capture {p.capture_n}", f"{p.frame_name}: {p.have if p.have is not None else '?'}/{p.total if p.total else '?'} packets recovered so far.")
        elif p.phase == "feedback":
            fb = p.fb_last or {}
            self.set_banner("rf", "SENDING FEEDBACK TO LAPTOP 1", f"Transmitting report #{fb.get('seq', '?')} (ACK/NACK + missing packets) for {fb.get('secs', '?')} s on the feedback channel.")

    def _tick(self):
        if self.state in ("RUNNING", "STOPPING") and self.run_start:
            s = int(time.monotonic() - self.run_start)
            self.m["el"].set(f"{s // 60:d}:{s % 60:02d}")
            if self.parser.success and self.state == "RUNNING" and not self.finalized:
                self._linger_banner()
        self.root.after(500, self._tick)

    # ------------------------------------------------------------------ open / close
    def open_file(self):
        if self.saved_file and self.saved_file.is_file():
            try:
                open_path(self.saved_file)
            except OSError as exc:
                messagebox.showerror("Cannot open", f"{exc}\n\n{self.saved_file}")
        else:
            messagebox.showwarning("No file", "No recovered file is available yet.")

    def open_folder(self):
        folder = self.saved_file.parent if self.saved_file else RECEIVED_DIR
        try:
            folder.mkdir(parents=True, exist_ok=True)
            open_path(folder)
        except OSError as exc:
            messagebox.showerror("Cannot open", str(exc))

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
            msg = "The receiver is running. Stop it and close the program?"
            if self.parser.success:
                msg = "The file is already recovered and saved. Stop the receiver and close the program?"
            if not messagebox.askyesno("Stop and close?", msg):
                return
            self.user_stopped = True
            kill_tree(self.proc)
        self.lock.release()
        self.root.destroy()


# ===================================================================================== self-test
SAMPLE_RX = """\

CAPTURE 1: listening 24 s at 2.4500 GHz ...
pilot acquired via legacy-coherent: CFO=+2500.0 Hz, coherence=0.940
frame found: photo.jpg mod=QPSK slots=14 seq=0
  provenance: 14/14 packets received over RF in this receiver run, 0 from previous cache
  pilot Es/N0 17.97 dB | CFO 2500.0 Hz | peak 4.736 | level -11.55 dBFS rms, clipped 0.1289 % CLIPPING - lower RX gain | packets 14/14
  sounding CRC pass: BPSK 19/20 (detected 20, EVM-SNR 15.49 dB), QPSK 19/20 (detected 20, EVM-SNR 13.95 dB), 16QAM 11/20 (detected 20, EVM-SNR 17.97 dB), 64QAM 0/20 (detected 20, EVM-SNR 17.9 dB)
  data frame QPSK: 121/140 packet slots passed CRC
  sending new feedback #1797751914 for 15 s on 2.4600 GHz

SUCCESS: EXACT FILE RECOVERED, SHA-256 verified -> /tmp/rx out/received_fc62da551678_photo.jpg
  Staying up 170 s to repeat the confirmation until Laptop 1 stops transmitting (the file is already saved; Ctrl+C is safe).

CAPTURE 2: listening 24 s at 2.4500 GHz ...
  no valid frame in this capture (is Laptop 1 transmitting?)
  sending repeated (1) feedback #1797751914 for 15 s on 2.4600 GHz
"""


def run_self_test() -> int:
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail and not cond else ""))

    print(f"RX GUI self-test  |  folder: {BASE}  |  no GUI window, no radio, no RF")
    check("demo_support.py importable", DS is not None, DS_ERROR or "")
    p = RxParser()
    before = None
    for ln in SAMPLE_RX.splitlines():
        if ln.startswith("SUCCESS"):
            before = p.success
        p.feed(ln)
    check("parser: not successful before the SUCCESS line", before is False)
    check("parser: packets 14/14, SNR, CFO", p.have == 14 and p.total == 14 and p.snr == 17.97 and p.cfo == 2500.0)
    check("parser: clipping flagged", p.clipping is True or p.clip_pct == 0.1289)
    check("parser: sounding + EVM per modulation", p.sounding.get("QPSK") == (19, 20, 13.95) and len(p.sounding) == 4)
    check("parser: data frame CRC", p.data == ("QPSK", 121, 140))
    check("parser: SUCCESS + saved path with spaces", p.success and p.saved_path.endswith("received_fc62da551678_photo.jpg") and " " in p.saved_path)
    check("parser: confirmation bursts counted", p.confirm_bursts >= 1 and p.linger_secs == 170)
    check("final: SUCCESS stays SUCCESS when STOP clicked (kill exit code 1)", final_rx_state(p, 1, True)[0] == "SUCCESS")
    check("final: SUCCESS stays SUCCESS on clean exit", final_rx_state(p, 0, False)[0] == "SUCCESS")
    check("final: stop before success -> STOPPED", final_rx_state(RxParser(), 1, True)[0] == "STOPPED")
    check("final: no success, rc 2 -> FAILED", final_rx_state(RxParser(), 2, False)[0] == "FAILED")
    q = RxParser()
    for ln in ("CAPTURE 1: listening 24 s at 2.4500 GHz ...", "  no valid frame in this capture (is Laptop 1 transmitting?)",
               "STOPPED: max captures reached without a complete verified file."):
        q.feed(ln)
    check("parser: max captures -> not success", not q.success and final_rx_state(q, 2, False)[0] == "FAILED")
    check("saved-name pattern", RE_SAVED_NAME.match("received_fc62da551678_photo.jpg").group(2) == "photo.jpg")
    if DS is not None:
        try:
            cmd = DS.rx_command(sys.executable, serial="36C3FE5")
            ok = all(f in cmd for f in ("--fresh", "--yes", "--serial", "36C3FE5")) and "--no-feedback" not in cmd
            check("command: receiver arguments (fresh, feedback on)", ok)
        except Exception as exc:
            check("command construction", False, str(exc))
    with tempfile.TemporaryDirectory(prefix="asdr gui test ") as td:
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
    # ---- wireless device monitor (pure logic + headless drawing; no window, no radio) -------------------------------
    def rx_run(lines, t0=1000.0, step=1.0, expiry=100.0):
        pp, mm, t = RxParser(), RxLinkMonitor(expiry), t0
        for ln in lines:
            pp.feed(ln)
            mm.update(pp, t, wall=t)
            t += step
        return pp, mm, t

    def rspec(pp, mm, now, state="RUNNING", disk_ok=None, saved=None, usb=None):
        return rx_monitor_spec(mm, pp, usb or UsbStatus(), "36C3FE5", state, now, disk_ok, saved)

    def rtext(sp):
        c = RecordingCanvas()
        draw_monitor(c, sp, 1180, {"base": ("Segoe UI", 10)}, 0)
        return c.texts()

    CAP1 = "CAPTURE 1: listening 24 s at 2.4500 GHz ..."
    FR = "frame found: photo.jpg mod=QPSK slots=14 seq=0"
    PK5 = "  pilot Es/N0 17.97 dB | CFO 2500.0 Hz | peak 4.736 | level -11.55 dBFS rms, clipped 0.1289 % | packets 5/14"
    PK14 = PK5.replace("packets 5/14", "packets 14/14")
    SND = "  sounding CRC pass: BPSK 19/20 (detected 20, EVM-SNR 15.49 dB), QPSK 19/20 (detected 20, EVM-SNR 13.95 dB)"
    SEND_N = "  sending new feedback #1797751914 for 15 s on 2.4600 GHz"
    SEND_R = "  sending repeated (1) feedback #1797751914 for 15 s on 2.4600 GHz"
    NOFR = "  no valid frame in this capture (is Laptop 1 transmitting?)"
    pw, mw, tw = rx_run([CAP1])
    sw = rspec(pw, mw, tw)
    check("monitor RX: before any frame -> WAITING, no confirmation",
          sw["key"] == "waiting_run" and ("Wireless data activity", "WAITING", "warn") in sw["left"]["rows"]
          and sw["center"]["headline"][0] == "warn" and "CONFIRMED" not in sw["center"]["headline"][1])
    pf, mf_, tf = rx_run([CAP1, FR, PK5, SND, SEND_N])
    sf = rspec(pf, mf_, tf)
    check("monitor RX: valid frame -> VALID FRAME RECEIVED, FORWARD LINK CONFIRMED (green)",
          sf["key"] == "received" and sf["center"]["headline"][:2] == ("ok", "FORWARD LINK CONFIRMED")
          and ("Wireless data activity", "VALID FRAME RECEIVED", "ok") in sf["left"]["rows"])
    check("monitor RX: one direction only -> feedback arrow is NEVER green, no two-way claim anywhere",
          sf["center"]["rev"]["kind"] != "ok" and "not observable" in sf["center"]["rev"]["state"]
          and "WIRELESS COMMUNICATION CONFIRMED" not in rtext(sf))
    m = {k: (v, kd) for k, v, kd in sf["metrics"]}
    check("monitor RX: modulation, SNR, EVM, packets taken from the real receiver output",
          m["Received modulation"][0] == "QPSK" and m["SNR (pilot Es/N0)"][0] == "17.97 dB" and m["EVM-based SNR (sounding)"][0].startswith("13.95 dB")
          and m["Packets received / missing"][0] == "5 / 14 received, 9 missing")
    check("monitor RX: NACK counted for a partial report", pf.nack_sent == 1 and pf.ack_sent == 0 and m["ACK / NACK feedback transmitted"][0].startswith("0 ACK / 1 NACK"))
    pa, ma, ta = rx_run([CAP1, FR, PK5, SND, SEND_N, FR, PK14, SEND_N, NOFR, SEND_R])
    check("monitor RX: ACK for a complete report (repeats included in the totals), repeated feedback counted separately",
          pa.ack_sent == 2 and pa.nack_sent == 1 and pa.repeat_sent == 1 and pa.new_sent == 2 and pa.fb_sent == 3
          and dict((k, v) for k, v, _ in rspec(pa, ma, ta)["metrics"])["Repeated feedback events"] == "1 repeated (2 new)")
    pn = RxParser()
    pn.feed("EVM free")
    check("monitor RX: unavailable values are N/A", dict((k, v) for k, v, _ in sw["metrics"])["SNR (pilot Es/N0)"] == "N/A"
          and dict((k, v) for k, v, _ in sw["metrics"])["EVM-based SNR (sounding)"] == "N/A"
          and dict((k, v) for k, v, _ in sw["metrics"])["Received modulation"] == "N/A")
    pm, mm_, tm = rx_run([CAP1, FR, PK5, NOFR])
    sm = rspec(pm, mm_, tm)
    check("monitor RX: one capture without a frame -> yellow, not red", sm["key"] == "missed" and sm["center"]["headline"][0] == "warn")
    sl = rspec(pm, mm_, tm + 200)
    mm_.tick(tm + 200, "RUNNING", False)
    mm_.tick(tm + 210, "RUNNING", False)
    check("monitor RX: old frame EXPIRES -> red ACTIVITY LOST, announced once", sl["key"] == "lost" and sl["center"]["headline"][0] == "bad"
          and ("Wireless data activity", "ACTIVITY LOST", "bad") in sl["left"]["rows"] and sum(1 for e in mm_._events if "lost" in e[2]) == 1)
    mm_.pop_events()
    pm.feed(FR)
    mm_.update(pm, tm + 220, wall=tm + 220)
    check("monitor RX: reconnect after loss is detected", mm_.reconnects == 1 and rspec(pm, mm_, tm + 221)["key"] == "received")
    full = [ln for ln in SAMPLE_RX.splitlines()]
    pr, mr, tr = rx_run(full)
    sks = [rspec(pr, mr, tr + 900, state=st, disk_ok=True, saved="received_fc62da551678_photo.jpg") for st in ("RUNNING", "STOPPING", "SUCCESS")]
    check("monitor RX: SUCCESS is preserved while running, when stopped during confirmation, and after exit; never expires",
          all(x["key"] == "recovered" and x["center"]["headline"][:2] == ("ok", "FILE RECOVERED - SHA-256 VERIFIED") for x in sks)
          and all(dict((k, v) for k, v, _ in x["metrics"])["SHA-256 verification"] == "VERIFIED by receiver" for x in sks))
    check("monitor RX: recovered file name is shown", dict((k, v) for k, v, _ in sks[0]["metrics"])["Recovered file"] == "received_fc62da551678_photo.jpg")
    check("monitor RX: success without a two-way claim", "WIRELESS COMMUNICATION CONFIRMED" not in rtext(sks[0]))
    sp = rspec(pr, mr, tr, state="FAILED", disk_ok=False, saved=None)
    check("monitor RX: success reported but saved file missing -> red CHECK THE SAVED FILE", sp["key"] == "file_problem" and sp["center"]["headline"][0] == "bad")
    check("monitor RX: stopped before any frame -> yellow; failed -> red",
          rspec(pw, mw, tw, state="STOPPED")["key"] == "never_stopped" and rspec(pw, mw, tw, state="FAILED")["key"] == "never_failed"
          and rspec(pw, mw, tw, state="FAILED")["center"]["headline"][0] == "bad")
    se = rspec(pf, mf_, tf, state="STOPPED")
    check("monitor RX: stopped after frames but without a verified file -> not success, SHA NOT verified",
          se["key"] == "ended" and dict((k, v) for k, v, _ in se["metrics"])["SHA-256 verification"].startswith("NOT verified"))
    pbad = RxParser()
    for ln in (CAP1, FR, PK5, SEND_N, "  FEEDBACK TX FAILED (burst exit code 2): Laptop 1 will not receive this report"):
        pbad.feed(ln)
    mb = RxLinkMonitor()
    mb.update(pbad, 1.0, wall=1.0)
    check("monitor RX: failed feedback transmission -> red reverse arrow", rspec(pbad, mb, 2.0)["center"]["rev"]["kind"] == "bad")
    rvals = [v for _, v, _ in sf["left"]["rows"]]
    check("monitor RX: remote serial is EXPECTED, never DETECTED; USB row only for this laptop",
          "36C3FB3  (EXPECTED)" in rvals and not any("DETECTED" in v for v in rvals)
          and not any("USB" in lab for lab, _, _ in sf["left"]["rows"]) and any(lab == "USB connection" for lab, _, _ in sf["right"]["rows"]))
    uu = UsbStatus()
    uu.set_result("found", ["36C3FE5"], "")
    check("monitor RX: local USB DETECTED for 36C3FE5 only when UHD lists it",
          rspec(pf, mf_, tf, usb=uu)["right"]["rows"][2][1:] == ("DETECTED", "ok") and rspec(pf, mf_, tf)["right"]["rows"][2][2] == "warn")
    drew = True
    try:
        for sp_ in (sw, sf, sm, sl, sks[0], sks[2], sp, se, rspec(pw, mw, tw, state="FAILED"), rspec(RxParser(), RxLinkMonitor(), 1.0, state="IDLE")):
            tx_ = rtext(sp_)
            if "36C3FB3" not in tx_ or "36C3FE5" not in tx_:
                drew = False
    except Exception as exc:
        drew = False
        print("   drawing error:", exc)
    check("monitor RX: every state draws both serial numbers without error", drew)
    failed = results.count(False)
    print(f"\nRX GUI self-test: {len(results) - failed} PASS, {failed} FAIL")
    return 1 if failed else 0


# ===================================================================================== main
def main() -> int:
    if "--self-test" in sys.argv:
        return run_self_test()
    if IS_WIN:
        try:                                    # crisp text on scaled (125 % / 150 %) Windows displays
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    lock = SingleInstance(".rx_gui.lock")
    root = tk.Tk()
    if not lock.acquire():
        messagebox.showwarning("Already open", "The Receiver window is already open (or still closing).\nUse the existing window.")
        root.destroy()
        return 0
    try:
        app = RxGui(root)
        app.lock = lock
        root.mainloop()
        return 0
    except Exception:
        text = traceback.format_exc()
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            (LOG_DIR / f"rx_gui_crash_{datetime.now():%Y%m%d_%H%M%S}.txt").write_text(text, encoding="utf-8")
        except OSError:
            pass
        print(text, file=sys.stderr)
        try:
            messagebox.showerror("Receiver GUI error", text[-1500:])
        except Exception:
            pass
        return 1
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())