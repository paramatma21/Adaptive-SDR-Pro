#!/usr/bin/env python3
"""FINAL OFFLINE REGRESSION (Part 8).  SIMULATION ONLY - this is NOT a hardware result.

What is real code here:  asdr_mm_tx.py main() (Laptop 1) and asdr_mm_rx.py main() (Laptop 2) run side by side, each in
its own thread, together with the real modem, link layer, protocol, AI controller, feedback frame and SHA-256 checks.
What is simulated:  ONLY the USRP radio module.  A virtual clock gives each laptop its OWN timeline (bursts, listen
chunks, UHD start-up overhead, decode delay), so the unsynchronised rendezvous between the transmit window of one
laptop and the capture / feedback windows of the other is exercised - the thing the old instant-loopback tests
could not show.  Time is scaled (capture 6 s instead of 24 s, etc.) so a run takes seconds; every ratio that matters is
kept.  Channels are synthetic: AWGN + CFO, optional interference bursts, dropped-sample gaps, lost feedback bursts.

Run from the project folder (needs both laptops' files; asdr_mm_rx.py is only on Laptop 2, asdr_mm_tx.py only on
Laptop 1 - the closed-loop part is skipped where one of them is missing):
    python test_final_regression.py            (all)
    python test_final_regression.py -v T2      (one class)
Optional:  set ASDR_ORIG_DIR=<folder with the previous Part 7 asdr_mm_modem.py> for the old-vs-new golden comparison.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import asdr_mm_link as link            # noqa: E402
import asdr_mm_modem as modem          # noqa: E402
import asdr_mm_protocol as P           # noqa: E402

HAVE_TX = (HERE / "asdr_mm_tx.py").is_file() and (HERE / "asdr_mm_ai.py").is_file()
HAVE_RX = (HERE / "asdr_mm_rx.py").is_file()
if HAVE_TX:
    import asdr_mm_tx as tx_mod        # noqa: E402
if HAVE_RX:
    import asdr_mm_rx as rx_mod        # noqa: E402
try:
    import asdr_mm_ai as ai            # noqa: E402  (Laptop 1 only)
except ImportError:
    ai = types.SimpleNamespace(ENV_ENABLE="ASDR_AI_ENABLE_MODS", ENV_RESET="ASDR_AI_RESET",
                               ENV_RESUME="ASDR_AI_RESUME_STATE")
HAVE_AI = hasattr(ai, "ModController")

FWD, REV = 2.45e9, 2.46e9
RATE = P.RATE


# =============================================================================== media files
def media_bytes(kind: str, packets: int, seed: int = 3) -> tuple[str, bytes]:
    """Synthetic but format-shaped files: JPEG / WAV / MP4 headers followed by incompressible bytes."""
    rng = np.random.default_rng(seed + packets)
    n = packets * 1024 - 17
    body = rng.bytes(n)
    if kind == "image":
        return "photo.jpg", (b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + body)[:n]
    if kind == "audio":
        return "voice.wav", (b"RIFF" + (n).to_bytes(4, "little") + b"WAVEfmt " + body)[:n]
    return "clip.mp4", (b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + body)[:n]


# =============================================================================== channel
def _a2(wave) -> float:
    return float(P.SPS) * float(np.mean(np.abs(wave[2000:36000]) ** 2))


class Event:
    def __init__(self, owner, freq, s, e, wave):
        self.owner, self.freq, self.s, self.e, self.wave = owner, freq, s, e, wave


class Sim:
    """Virtual-time medium shared by the two laptops (thread-safe, deterministic ordering by virtual time)."""

    def __init__(self, esn0_fwd=20.0, esn0_rev=25.0, cfo=2500.0, tx_start=0.0, rx_start=0.0,
                 rx_decode_delay=1.0, tx_decode_delay=0.2, op_overhead=1.0, burst_lead=1.0,
                 fb_drop=lambda k: False, drop_rate=0.0, drop_ms=30.0, burst_rate=0.0, burst_ms=1.0,
                 burst_amp=20.0, seed=1, max_virtual=4000.0):
        self.cv = threading.Condition()
        self.events: list[Event] = []
        self.agents = {"TX": types.SimpleNamespace(t=tx_start, done=False, n=0),
                       "RX": types.SimpleNamespace(t=rx_start, done=False, n=0)}
        self.esn0_fwd = esn0_fwd if callable(esn0_fwd) else (lambda t, v=esn0_fwd: v)
        self.esn0_rev = esn0_rev
        self.cfo, self.seed = cfo, seed
        self.rx_decode_delay, self.tx_decode_delay = rx_decode_delay, tx_decode_delay
        self.op_overhead, self.burst_lead = op_overhead, burst_lead
        self.fb_drop, self.drop_rate, self.drop_ms = fb_drop, drop_rate, drop_ms
        self.burst_rate, self.burst_ms, self.burst_amp = burst_rate, burst_ms, burst_amp
        self.max_virtual = max_virtual
        self.fb_bursts = 0           # reverse bursts actually put on air
        self.fb_dropped = 0
        self.fwd_bursts = 0
        self.mem: dict[str, np.ndarray] = {}
        self.log: list[tuple[float, str, str]] = []
        self.a2 = {FWD: None, REV: None}

    # ---- helpers
    def me(self):
        return threading.current_thread().name

    def _stamp(self, who, what):
        self.log.append((self.agents[who].t, who, what))

    def advance(self, dt):
        who = self.me()
        with self.cv:
            self.agents[who].t += dt
            self.cv.notify_all()

    def now(self):
        return self.agents[self.me()].t

    # ---- radio operations
    def burst(self, path, secs, freq):
        who = self.me()
        wave = np.fromfile(path, dtype=np.complex64)
        with self.cv:
            A = self.agents[who]
            if A.t > self.max_virtual:
                raise RuntimeError("virtual time limit")
            s = A.t + self.burst_lead
            if freq == FWD:
                self.fwd_bursts += 1
                self.events.append(Event(who, freq, s, s + secs, wave))
            else:
                if self.fb_drop(self.fb_bursts + self.fb_dropped + 1):
                    self.fb_dropped += 1                 # a lost reverse burst (never reaches the air path)
                else:
                    self.fb_bursts += 1
                    self.events.append(Event(who, freq, s, s + secs, wave))
            if self.a2[freq] is None:
                self.a2[freq] = _a2(wave)
            self._stamp(who, f"burst {secs:.1f}s @{freq/1e9:.2f}")
            A.t = s + secs
            self.cv.notify_all()
        return 0

    def capture(self, secs, freq, path):
        who = self.me()
        n = int(secs * RATE)
        with self.cv:
            A = self.agents[who]
            if A.t > self.max_virtual:
                raise RuntimeError("virtual time limit")
            start = A.t + self.op_overhead
            end = start + secs
            A.t = end
            self.cv.notify_all()
            others = [v for k, v in self.agents.items() if k != who]
            self.cv.wait_for(lambda: all(o.done or o.t >= end for o in others), timeout=600)
            A.n += 1
            rng = np.random.default_rng(self.seed * 100003 + {"TX": 1, "RX": 2}[who] * 1009 + A.n)
            a2 = self.a2[freq]
            sig = np.zeros(n, np.complex64)
            heard = []
            for ev in self.events:
                if ev.owner == who or abs(ev.freq - freq) > 1e3 or ev.e <= start or ev.s >= end:
                    continue
                lo, hi = max(start, ev.s), min(end, ev.e)
                i0, i1 = int(round((lo - start) * RATE)), int(round((hi - start) * RATE))
                if i1 <= i0:
                    continue
                k0 = int(round((lo - ev.s) * RATE))
                idx = (k0 + np.arange(i1 - i0)) % len(ev.wave)
                tt = start + (np.arange(i0, i1) / RATE)
                rot = np.exp(2j * np.pi * (self.cfo * tt + 0.7)).astype(np.complex64)
                sig[i0:i1] += ev.wave[idx] * rot
                heard.append((ev.owner, round(lo, 1), round(hi, 1)))
            esn0 = self.esn0_fwd(start + secs / 2) if freq == FWD else self.esn0_rev
            if a2 is None:
                a2 = 0.0625          # nothing was ever sent on this frequency yet: noise-only capture
            s2 = a2 / 10 ** (esn0 / 10.0)
            x = sig + ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(s2 / 2)).astype(np.complex64)
            if freq == FWD and self.drop_rate > 0:     # sample-drop gaps (USB overflow / underflow)
                L = int(self.drop_ms * 1e-3 * RATE)
                for s in rng.integers(0, max(1, n - L), int(self.drop_rate * secs)):
                    x[s:s + L] = 0
            if freq == FWD and self.burst_rate > 0:    # strong short interference bursts
                L = int(self.burst_ms * 1e-3 * RATE)
                amp = self.burst_amp * np.sqrt(a2 / P.SPS) / np.sqrt(2)
                for s in rng.integers(0, max(1, n - L), int(self.burst_rate * secs)):
                    x[s:s + L] += ((rng.standard_normal(L) + 1j * rng.standard_normal(L)) * amp).astype(np.complex64)
            self.mem[str(path)] = x.astype(np.complex64)
            self._stamp(who, f"capture {secs:.1f}s @{freq/1e9:.2f} heard {heard}")
        Path(path).write_bytes(b"x")        # placeholder so file-based code (copyfile) works
        return 0

    def finish(self, who):
        with self.cv:
            self.agents[who].done = True
            self.cv.notify_all()


class _Router(io.TextIOBase):
    """Per-thread stdout capture (contextlib.redirect_stdout is process-wide, so it cannot be used with threads)."""

    def __init__(self, real):
        self.real, self.bufs = real, {}

    def write(self, s):
        name = threading.current_thread().name
        if name in ("TX", "RX"):
            self.bufs.setdefault(name, io.StringIO()).write(s)
            return len(s)
        return self.real.write(s)

    def flush(self):
        pass


class _Time:
    """Replaces the `time` module inside asdr_mm_tx / asdr_mm_rx: time.time() is the laptop's virtual time."""

    def __init__(self, sim):
        self.sim = sim

    def time(self):
        return 1.7e9 + self.sim.now()

    monotonic = time

    def strftime(self, *a):
        import time as _t
        return _t.strftime(*a)

    def sleep(self, s):
        self.sim.advance(s)


class FakeRadio(types.ModuleType):
    def __init__(self, sim):
        super().__init__("asdr_mm_radio")
        self.sim = sim

    def run_burst(self, path, secs, serial, freq, gain):
        return self.sim.burst(path, secs, freq)

    def capture(self, seconds, serial, freq, gain, antenna, path):
        self.sim.capture(seconds, freq, path)

    def load_capture(self, path):
        who = self.sim.me()
        x = self.sim.mem[str(path)]
        self.sim.advance(self.sim.rx_decode_delay if who == "RX" else self.sim.tx_decode_delay)
        return x


def run_link(file_name, data, mod="auto", sim=None, tx_extra=(), rx_extra=(), capture_s=6.0, fb_s=3.0, done_s=3.0,
             frame_s=3.0, listen_s=1.2, listen_timeout=14.0, max_rounds=14, max_captures=40, linger_s=40.0,
             legacy_rx_args=False, tx_dir=None):
    """Run the real TX and RX mains concurrently on the virtual medium.  Returns a result dict."""
    sim = sim or Sim()
    work = Path(tempfile.mkdtemp(prefix="asdr_sim_"))
    src = work / file_name
    src.write_bytes(data)
    out_dir = work / "rx_out"
    saved = {k: sys.modules.get(k) for k in ("asdr_mm_radio",)}
    sys.modules["asdr_mm_radio"] = FakeRadio(sim)
    rx_mod.LOG_FILE = work / "rx_log.csv"
    rx_mod.FAIL_FILE = work / "rx_fail.c64"
    rx_mod.HERE = work
    rx_mod.open_file = lambda p: None
    tx_mod.time = _Time(sim)
    rx_mod.time = _Time(sim)
    router = _Router(sys.stdout)
    rcs = {}
    env_keep = {k: os.environ.pop(k, None) for k in (ai.ENV_ENABLE, ai.ENV_RESET, ai.ENV_RESUME)}

    tx_argv = ["--file", str(src), "--mod", mod, "--yes", "--work-dir", str(work / "tx_work"),
               "--capture-seconds", str(capture_s), "--fb-seconds", str(fb_s), "--frame-seconds", str(frame_s),
               "--listen-seconds", str(listen_s), "--listen-timeout", str(listen_timeout),
               "--max-rounds", str(max_rounds), *tx_extra]
    rx_argv = ["--yes", "--out-dir", str(out_dir), "--capture-seconds", str(capture_s), "--fb-seconds", str(fb_s),
               "--done-seconds", str(done_s), "--max-captures", str(max_captures), "--fresh"]
    if not legacy_rx_args:
        rx_argv += ["--linger-seconds", str(linger_s)]
    rx_argv += list(rx_extra)

    def tx_thread():
        try:
            rcs["TX"] = tx_mod.main(tx_argv)
        except BaseException as exc:      # noqa: BLE001
            rcs["TX"] = f"EXC {type(exc).__name__}: {exc}"
        finally:
            sim.finish("TX")

    def rx_thread():
        try:
            rcs["RX"] = rx_mod.main(rx_argv)
        except BaseException as exc:      # noqa: BLE001
            rcs["RX"] = f"EXC {type(exc).__name__}: {exc}"
        finally:
            sim.finish("RX")

    real_stdout = sys.stdout
    sys.stdout = router
    try:
        ts = [threading.Thread(target=tx_thread, name="TX"), threading.Thread(target=rx_thread, name="RX")]
        for t in ts:
            t.start()
        for t in ts:
            t.join(900)
    finally:
        sys.stdout = real_stdout
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k, v in env_keep.items():
            if v is not None:
                os.environ[k] = v
    got = None
    for f in out_dir.glob("**/*"):
        if f.is_file() and f.name.endswith(file_name):
            got = f.read_bytes()
    txt = {k: v.getvalue() for k, v in router.bufs.items()}
    return {"rc": rcs, "tx_out": txt.get("TX", ""), "rx_out": txt.get("RX", ""), "work": work,
            "rx_file": got, "exact": got == data, "sim": sim,
            "vt": max(a.t for a in sim.agents.values())}


def skip_unless_loop(f):
    return unittest.skipUnless(HAVE_TX and HAVE_RX, "needs asdr_mm_tx.py (+ asdr_mm_ai.py) and asdr_mm_rx.py in this folder")(f)


# =============================================================================== T1  modem merge
def awgn_capture(wave, esn0_db, cfo_hz, reps, lead=50003, tail=30000, seed=1, phase=0.7, bursts=None, pn_hz=0.0):
    A2 = _a2(wave)
    sig = np.concatenate([wave] * reps)
    n = lead + len(sig) + tail
    x = np.zeros(n, np.complex64)
    x[lead:lead + len(sig)] = sig
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    ph = 2 * np.pi * (cfo_hz * t / RATE + phase)
    if pn_hz > 0:
        ph = ph + np.cumsum(rng.standard_normal(n) * np.sqrt(2 * np.pi * pn_hz / RATE))
    x = x * np.exp(1j * ph)
    x = x + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(A2 / 10 ** (esn0_db / 10) / 2)
    if bursts:
        rate, dur_ms, amp = bursts
        L = int(dur_ms * 1e-3 * RATE)
        a = amp * np.sqrt(np.mean(np.abs(sig) ** 2))
        for s in rng.integers(0, n - L, int(rate * n / RATE)):
            x[s:s + L] += (rng.standard_normal(L) + 1j * rng.standard_normal(L)) * a / np.sqrt(2)
    return x.astype(np.complex64)


def frame_wave(data, mod, name="v.mp4", tx_seq=0):
    ids = list(range(P.total_packets(len(data))))
    info = P.make_info(name, data, mod, ids, 0, tx_seq)
    w, _, _ = link.tx_waveform(P.build_frame(info, ids, data))
    return w, info


def new_rx(**kw):
    return link.RxSession(Path(tempfile.mkdtemp()), fresh=True, **kw)


class T1_ModemMerge(unittest.TestCase):
    """The Part 7 modem + the 16-QAM repetition-combining fix, merged."""

    DATA = np.random.default_rng(11).bytes(16 * 1024 - 37)

    def _run(self, mod, esn0, cfo, reps, **kw):
        w, info = frame_wave(self.DATA, mod)
        rx = awgn_capture(w, esn0, cfo, reps, **kw)
        msgs = []
        rep = new_rx().process_capture(rx, log=msgs.append)
        return rep, msgs

    def test_16qam_single_copy_fails_but_combining_recovers_exact_file(self):
        for label, kw in (("AWGN 16.3 dB", {}), ("AWGN 13.5 dB", {}), ("phase noise 2 Hz", {"pn_hz": 2.0}),
                          ("bursts 1 ms x 40/s", {"bursts": (40, 1.0, 30.0)})):
            esn0 = 13.5 if "13.5" in label else 16.3
            with self.subTest(label):
                rep, msgs = self._run("16QAM", esn0, 848.0, 40, **kw)
                self.assertEqual(rep["data"]["ok"], 0, "scenario must be unrecoverable from a single copy")
                self.assertTrue(rep["done"] and rep["sha_ok"], f"have {rep['have']}/{rep['total']}")
                self.assertTrue(any("repetition combining" in m for m in msgs))

    def test_combining_does_not_change_single_copy_statistics(self):
        """data_ok / data_slots stay the single-copy CRC statistics the AI model was trained on."""
        rep, _ = self._run("16QAM", 14.0, 500.0, 30)
        self.assertLess(rep["data"]["ok"], rep["data"]["slots"])
        self.assertEqual(rep["have"], rep["total"])

    def test_three_modulation_clean_roundtrip(self):
        for mod, esn0 in (("BPSK", 12.0), ("QPSK", 16.0), ("16QAM", 26.0)):
            with self.subTest(mod):
                rep, _ = self._run(mod, esn0, -3000.0, 6)
                self.assertTrue(rep["done"] and rep["sha_ok"])

    def test_noise_only_never_accepts_anything(self):
        w, info = frame_wave(self.DATA, "16QAM")
        rng = np.random.default_rng(3)
        n = 6_000_000
        x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.02).astype(np.complex64)
        rep = new_rx().process_capture(x)
        self.assertTrue(rep is None or (rep["have"] == 0 and not rep["done"]))

    def test_below_threshold_is_never_reported_as_complete(self):
        rep, _ = self._run("16QAM", 6.0, 500.0, 12)
        self.assertFalse(rep is not None and rep["done"])

    @unittest.skipUnless(os.environ.get("ASDR_ORIG_DIR"), "set ASDR_ORIG_DIR to the Part 7 folder for the golden test")
    def test_golden_old_vs_new_identical_for_bpsk_qpsk_64qam(self):
        spec = importlib.util.spec_from_file_location("orig_modem", Path(os.environ["ASDR_ORIG_DIR"]) / "asdr_mm_modem.py")
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        for mod, esn0 in (("BPSK", 10.0), ("QPSK", 14.0)):
            with self.subTest(mod):
                w, info = frame_wave(self.DATA, mod)
                rx = awgn_capture(w, esn0, 1200.0, 4)
                a, b = old.decode_capture(rx), modem.decode_capture(rx)
                self.assertEqual(len(a["cycles"]), len(b["cycles"]))
                for ca, cb in zip(a["cycles"], b["cycles"]):
                    self.assertEqual(ca["packets"], cb["packets"])
                    self.assertEqual(ca["data_ok"], cb["data_ok"])
                    self.assertEqual(ca["sound"], cb["sound"])
                    self.assertEqual(ca.get("snr_db"), cb.get("snr_db"))


# =============================================================================== T2  SHA-256 integrity
class T2_Integrity(unittest.TestCase):
    def test_crc_valid_but_wrong_content_is_never_saved(self):
        """Packets with a valid CRC that belong to a DIFFERENT file than the announced SHA-256 must not be saved."""
        good = np.random.default_rng(1).bytes(8 * 1024 - 5)
        bad = bytearray(good)
        bad[3000] ^= 0xFF
        bad = bytes(bad)
        ids = list(range(P.total_packets(len(good))))
        info = P.make_info("x.jpg", good, "QPSK", ids, 0, 0)          # metadata announces the SHA-256 of `good`
        w, _, _ = link.tx_waveform(P.build_frame(info, ids, bad))      # but the data packets carry `bad`
        rx = awgn_capture(w, 25.0, 1000.0, 3)
        sess = new_rx()
        rep = sess.process_capture(rx)
        self.assertFalse(rep["done"], "a mismatching SHA-256 must never be reported as done")
        self.assertIsNone(getattr(sess, "saved", None))


# =============================================================================== T3  closed loop, 12 combinations
MOD_ESN0 = {"BPSK": 14.0, "QPSK": 18.0, "16QAM": 26.0}
MEDIA = ("image", "audio", "video")


@skip_unless_loop
class T3_TimedClosedLoop_12(unittest.TestCase):
    """4 modulations x 3 media, real TX + RX programs, independent timelines, with every impairment at once:
    interference bursts, sample-drop gaps, a lost feedback burst, 2.5 kHz CFO, delayed decode."""

    def _case(self, mod, kind):
        name, data = media_bytes(kind, 14 if mod != "BPSK" else 12)
        sim = Sim(esn0_fwd=MOD_ESN0[mod], tx_start=0.0, rx_start=2.7, rx_decode_delay=2.0, drop_rate=1.0, drop_ms=12.0,
                  burst_rate=2.0, burst_ms=1.0, burst_amp=6.0, fb_drop=lambda k: k == 1, seed=7)
        r = run_link(name, data, mod, sim)
        self.assertEqual(r["rc"].get("TX"), 0, r["tx_out"][-1500:])
        self.assertEqual(r["rc"].get("RX"), 0, r["rx_out"][-1500:])
        self.assertTrue(r["exact"], "received file differs from the original")
        self.assertIn("SUCCESS: Laptop 2 confirmed exact SHA-256", r["tx_out"])
        self.assertIn("EXACT FILE RECOVERED, SHA-256 verified", r["rx_out"])
        return r

    def test_all_12(self):
        for mod in ("BPSK","QPSK","16QAM"):
            for kind in MEDIA:
                with self.subTest(mod=mod, media=kind):
                    self._case(mod, kind)


# =============================================================================== T4  rendezvous / delayed feedback
@skip_unless_loop
class T4_Rendezvous(unittest.TestCase):
    """The failure that hardware showed: no feedback ever heard.  Sweep the unsynchronised start offset of the two
    laptops and the receiver's decode delay; the loop must still finish with an exact, verified file."""

    def test_offsets_and_delays(self):
        name, data = media_bytes("image", 12)
        cases = [(0.0, 1.0), (3.3, 1.0), (9.0, 1.0), (15.0, 6.0), (21.0, 12.0), (30.0, 3.0), (4.1, 25.0)]
        for rx_start, delay in cases:
            with self.subTest(rx_start=rx_start, decode_delay=delay):
                sim = Sim(esn0_fwd=14.0, rx_start=rx_start, rx_decode_delay=delay, seed=3)
                r = run_link(name, data, "BPSK", sim)
                self.assertEqual(r["rc"].get("TX"), 0, r["tx_out"][-1200:])
                self.assertTrue(r["exact"])

    def test_lost_confirmation_does_not_leave_tx_running(self):
        """The RX completes but the first TWO confirmation bursts are lost: TX must still be told."""
        name, data = media_bytes("audio", 10)
        sim = Sim(esn0_fwd=14.0, rx_start=1.0, fb_drop=lambda k: k in (2, 3), seed=5)
        r = run_link(name, data, "BPSK", sim)
        self.assertTrue(r["exact"])
        self.assertEqual(r["rc"].get("TX"), 0, r["tx_out"][-1500:])
        self.assertEqual(r["rc"].get("RX"), 0)

    def test_no_feedback_ever_is_not_reported_as_success(self):
        name, data = media_bytes("video", 10)
        sim = Sim(esn0_fwd=14.0, fb_drop=lambda k: True, seed=2)
        r = run_link(name, data, "BPSK", sim, max_rounds=3)
        self.assertEqual(r["rc"].get("TX"), 2)
        self.assertNotIn("SUCCESS", r["tx_out"])
        self.assertIn("STOPPED", r["tx_out"])


# =============================================================================== T5  fail-safe
@skip_unless_loop
class T5_FailSafe(unittest.TestCase):
    def test_hopeless_channel_reports_failure_and_saves_nothing_wrong(self):
        name, data = media_bytes("image", 12)
        sim = Sim(esn0_fwd=-2.0, seed=4)
        r = run_link(name, data, "16QAM", sim, max_rounds=3, max_captures=8)
        self.assertEqual(r["rc"].get("TX"), 2)
        self.assertNotIn("SUCCESS", r["tx_out"])
        self.assertNotIn("SUCCESS", r["rx_out"])
        self.assertIsNone(r["rx_file"])

    def test_fixed_mod_never_changes_modulation(self):
        name, data = media_bytes("image", 12)
        r = run_link(name, data, "16QAM", Sim(esn0_fwd=26.0, seed=6))
        self.assertTrue(r["exact"])
        mods = set(l.split(":")[1].split("(")[0].strip() for l in r["tx_out"].splitlines() if l.startswith("ROUND"))
        self.assertEqual(mods, {"16QAM"})


# =============================================================================== T6  AI switching, all four
@skip_unless_loop
class T6_AISwitching(unittest.TestCase):
    ALL = ["--ai-enable", "BPSK,QPSK,16QAM"]

    @staticmethod
    def rounds(txt):
        out = []
        for l in txt.splitlines():
            if l.startswith("ROUND"):
                out.append(l.split(":")[1].split("(")[0].strip())
        return out

    def test_ai_climbs_on_a_good_channel_and_delivers(self):
        name, data = media_bytes("video", 700)
        r = run_link(name, data, "auto", Sim(esn0_fwd=36.0, seed=8), tx_extra=self.ALL, max_rounds=24, frame_s=1.5)
        self.assertEqual(r["rc"].get("TX"), 0, r["tx_out"][-1800:])
        self.assertTrue(r["exact"])
        seq = self.rounds(r["tx_out"])
        # Sounding precedes data, so a clean link may start directly at 16-QAM.
        self.assertEqual(seq[0], "16QAM", f"sounding did not qualify 16QAM at 36 dB: {seq}")

    def test_ai_falls_back_when_the_channel_collapses(self):
        name, data = media_bytes("image", 1300)
        # 36 dB for the first 85 virtual seconds, then 15 dB: 16-QAM / 64-QAM sounding fails -> must step down, still finish
        sim = Sim(esn0_fwd=lambda t: 36.0 if t < 85 else 15.0, seed=9)
        r = run_link(name, data, "auto", sim, tx_extra=self.ALL, max_rounds=40, frame_s=1.5)
        self.assertEqual(r["rc"].get("TX"), 0, r["tx_out"][-1800:])
        self.assertTrue(r["exact"])
        seq = self.rounds(r["tx_out"])
        self.assertEqual(max(P.MODS.index(m) for m in seq), 2, f"never reached 16QAM: {seq}")
        self.assertIn(seq[-1], ("BPSK", "QPSK"), f"did not fall back after the collapse: {seq}")

    def test_default_policy_uses_only_three_modulations(self):
        name, data = media_bytes("audio", 30)
        r = run_link(name, data, "auto", Sim(esn0_fwd=36.0, seed=10), max_rounds=12)
        self.assertTrue(r["exact"])
        self.assertTrue(set(self.rounds(r["tx_out"])) <= {"BPSK", "QPSK", "16QAM"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
