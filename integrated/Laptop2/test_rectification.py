#!/usr/bin/env python3
"""Offline checks for the rectification changes. SIMULATION ONLY, no radio is used."""
import hashlib, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import asdr_mm_link as link
import asdr_mm_modem as modem
import asdr_mm_protocol as P
import asdr_rate

HERE = Path(__file__).resolve().parent
DATA = np.random.default_rng(1).bytes(12 * 1024 - 17)


def noisy(wave, snr_db=24, cfo=0.0, ppm=0.0, lead=5000, reps=4, seed=0):
    x = np.tile(wave, reps)
    if ppm:
        t = np.arange(0, len(x) - 1, 1 + ppm * 1e-6)
        x = np.interp(t, np.arange(len(x)), x.real) + 1j * np.interp(t, np.arange(len(x)), x.imag)
    x = np.concatenate([np.zeros(lead), x]).astype(np.complex64)
    rng = np.random.default_rng(seed)
    s = np.sqrt(np.mean(np.abs(wave) ** 2) * P.SPS / 10 ** (snr_db / 10) / 2)
    x *= np.exp(2j * np.pi * cfo * np.arange(len(x)) / P.RATE).astype(np.complex64)
    return (x + s * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64)


def exchange(tx, rx, frame):
    wave = link.tx_waveform(frame["symbols"])[0]
    return rx.process_capture(noisy(wave))


class Feedback(unittest.TestCase):
    def test_rerun_of_same_file_without_restarting_receiver(self):
        with tempfile.TemporaryDirectory() as d:
            rx = link.RxSession(Path(d), fresh=True)
            old = link.TxSession("a.jpg", DATA, "QPSK")
            old.seq = old.first_seq = old.first_seq + 500      # earlier run ended on higher numbers
            rep_old = exchange(old, rx, old.next_frame())
            self.assertTrue(old.on_report(rep_old) and old.done)
            new = link.TxSession("a.jpg", DATA, "QPSK")
            probe = new.sounding_frame()
            rep = exchange(new, rx, probe)
            self.assertEqual(rep["frame_seq"], probe["seq"])
            self.assertTrue(new.on_report(rep))
            self.assertFalse(new.done)

    def test_leftover_done_report_is_not_success(self):
        with tempfile.TemporaryDirectory() as d:
            rx = link.RxSession(Path(d), fresh=True)
            old = link.TxSession("a.jpg", DATA, "QPSK")
            old.seq = old.first_seq = old.first_seq - 100
            rep_old = exchange(old, rx, old.next_frame())
            new = link.TxSession("a.jpg", DATA, "QPSK")
            new.next_frame()
            self.assertFalse(new.on_report(rep_old))
            self.assertFalse(new.done)

    def test_duplicate_report_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            rx = link.RxSession(Path(d), fresh=True)
            tx = link.TxSession("a.jpg", DATA, "16QAM")
            rep = exchange(tx, rx, tx.next_frame())
            self.assertTrue(tx.on_report(rep))
            self.assertFalse(tx.on_report(rep))


class Channel(unittest.TestCase):
    def _recover(self, mod, **kw):
        tx = link.TxSession("a.jpg", DATA, mod)
        wave = link.tx_waveform(tx.next_frame()["symbols"])[0]
        got = {}
        for c in modem.decode_capture(noisy(wave, **kw))["cycles"]:
            got.update(c["packets"])
        self.assertEqual(len(got), tx.n, f"{mod} {kw}: {len(got)}/{tx.n}")
        blob = b"".join(got[i] for i in range(tx.n))
        self.assertEqual(hashlib.sha256(blob).hexdigest(), tx.sha)

    def test_cfo_and_clock_offset(self):
        for mod in ("BPSK", "QPSK", "16QAM"):
            for cfo, ppm in ((0, 0), (4000, 2), (-9000, -4)):
                with self.subTest(mod=mod, cfo=cfo, ppm=ppm):
                    self._recover(mod, cfo=cfo, ppm=ppm, lead=7777)


class Rates(unittest.TestCase):
    def test_each_rate_roundtrip_and_windows(self):
        code = ("import test_rectification as t, asdr_mm_protocol as P, asdr_rate as r;"
                "[t.Channel()._recover(m, cfo=2000) for m in ('BPSK','QPSK','16QAM')];"
                "c,f,l=r.timing(); longest=10*min(P.RATE,1e6)/P.RATE; assert P.RATE<2e6 or c>=2*longest, (c,longest);"
                "print(P.RATE,c,f,l)")
        for rate in asdr_rate.SUPPORTED_RATES:
            with self.subTest(rate=rate):
                env = dict(os.environ, ASDR_SAMPLE_RATE=str(rate))
                p = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr[-800:])

    def test_legacy_override(self):
        os.environ["ASDR_TIMING"] = "legacy"
        try:
            self.assertEqual(asdr_rate.timing(4_000_000), (18, 10, 5))
        finally:
            del os.environ["ASDR_TIMING"]


@unittest.skipUnless((HERE / "asdr_mm_ai.py").is_file(), "AI files are on Laptop 1")
class AISelection(unittest.TestCase):
    def test_choice_follows_measured_channel(self):
        import asdr_mm_ai as ai
        seen = {}
        for snr in (8, 14, 30):
            with tempfile.TemporaryDirectory() as d:
                ctl = ai.ModController(None, state_path=Path(d) / "s.json", enabled_mods="BPSK,QPSK,16QAM")
                ctl.max_step_up = 2
                tx = link.TxSession("a.jpg", DATA, "auto", ctl)
                rx = link.RxSession(Path(d), fresh=True)
                for _ in range(3):
                    probe = tx.sounding_frame()
                    wave = link.tx_waveform(probe["symbols"])[0]
                    rep = rx.process_capture(noisy(wave, snr_db=snr))
                    self.assertTrue(rep and tx.on_report(rep), f"no report at {snr} dB")
                    mod, det = ctl.select(tx.last_report, None, None)
                seen[snr] = mod
        print("AI selection by simulated SNR:", seen)
        order = [P.MODS.index(seen[s]) for s in (8, 14, 30)]
        self.assertEqual(order, sorted(order))
        self.assertEqual(seen[30], "16QAM")
        self.assertNotEqual(seen[8], "16QAM")


if __name__ == "__main__":
    unittest.main(verbosity=2)
