#!/usr/bin/env python3
"""Integrated PHY/security tests through the real TxSession/RxSession. SIMULATION ONLY."""
import hashlib, os, secrets, tempfile, unittest
from pathlib import Path
import numpy as np
import asdr_mm_link as link
import asdr_mm_protocol as P

DATA = np.random.default_rng(1).bytes(6 * 1024 - 5)
MODS = ("BPSK", "QPSK", "16QAM")
PROFILES = (("sc", "0"), ("sc", "1"), ("ofdm", "0"), ("ofdm", "1"))


def configure(wave="sc", fec="0", key=None):
    os.environ["ASDR_WAVEFORM"], os.environ["ASDR_FEC"] = wave, fec
    os.environ.pop("ASDR_KEY_FILE", None)
    if key:
        os.environ["ASDR_KEY_FILE"] = str(key)


def channel(w, snr=25.0, cfo=5000.0, ppm=2.0, seed=2):
    x = np.concatenate([np.zeros(3000), np.tile(w, 3)]).astype(np.complex64)
    x = np.convolve(x, [1, 0, 0.1j])[:len(x)]
    t = np.arange(0, len(x) - 1, 1 + ppm * 1e-6)
    x = np.interp(t, np.arange(len(x)), x)
    rng = np.random.default_rng(seed)
    s = np.sqrt(np.mean(np.abs(w) ** 2) * P.SPS / 10 ** (snr / 10) / 2)
    x = x * np.exp(2j * np.pi * cfo * np.arange(len(x)) / P.RATE)
    return (x + s * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64)


def send(tx, rx):
    # OFDM fills the sampled band (about 4x the single-carrier noise bandwidth): +6 dB for equal Es/N0.
    snr = 31.0 if os.environ["ASDR_WAVEFORM"] == "ofdm" else 25.0
    f = tx.next_frame()
    w = link.frame_waveform(f["info"], f["ids"], tx.data, f["symbols"])[0]
    return rx.process_capture(channel(w, snr=snr))


class Integration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.key, self.other = self.dir / "a.key", self.dir / "b.key"
        self.key.write_text(secrets.token_hex(32))
        self.other.write_text(secrets.token_hex(32))

    def tearDown(self):
        configure()
        self.tmp.cleanup()

    def test_every_profile_and_modulation_recovers_file(self):
        for wave, fec in PROFILES:
            for mod in MODS:
                with self.subTest(wave=wave, fec=fec, mod=mod):
                    configure(wave, fec, self.key)
                    out = self.dir / f"{wave}{fec}{mod}"
                    tx, rx = link.TxSession("a.jpg", DATA, mod), link.RxSession(out, fresh=True)
                    for _ in range(3):
                        rep = send(tx, rx)
                        if rep:
                            tx.on_report(rep)
                        if tx.done:
                            break
                    self.assertTrue(tx.done)
                    self.assertEqual(Path(rx.saved).read_bytes(), DATA)

    def test_wrong_key_receives_nothing(self):
        configure("ofdm", "1", self.key)
        tx = link.TxSession("a.jpg", DATA, "QPSK")
        f = tx.next_frame()
        w = link.frame_waveform(f["info"], f["ids"], tx.data, f["symbols"])[0]
        configure("ofdm", "1", self.other)
        rx = link.RxSession(self.dir / "o", fresh=True)
        self.assertIsNone(rx.process_capture(channel(w)))
        self.assertIsNone(rx.saved)

    def test_tampered_or_unsigned_report_rejected(self):
        configure("sc", "1", self.key)
        tx, rx = link.TxSession("a.jpg", DATA, "QPSK"), link.RxSession(self.dir / "t", fresh=True)
        rep = send(tx, rx)
        self.assertFalse(tx.on_report(dict(rep, done=False, missing="0")))
        self.assertFalse(tx.on_report({k: v for k, v in rep.items() if k != "mac"}))
        self.assertTrue(tx.on_report(rep))

    def test_completed_session_cannot_be_replayed(self):
        configure("sc", "0", self.key)
        tx = link.TxSession("a.jpg", DATA, "QPSK")
        f = tx.next_frame()
        x = channel(link.frame_waveform(f["info"], f["ids"], tx.data, f["symbols"])[0])
        rx = link.RxSession(self.dir / "r", fresh=True)
        self.assertTrue(rx.process_capture(x)["done"])
        later = link.RxSession(self.dir / "r", fresh=True)
        self.assertIsNone(later.process_capture(x))


if __name__ == "__main__":
    unittest.main(verbosity=2)
