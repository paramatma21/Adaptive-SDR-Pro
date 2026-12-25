"""Offline tests of the ext modules. SIMULATION ONLY."""
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from ext import bench, equalizer, fec, mimo, ofdm, rfdata, secure, stream
import asdr_mm_protocol as P

R = np.random.default_rng(3)
MODS = ("BPSK", "QPSK", "16QAM")


def symbols(mod, n=2000):
    b = {"BPSK": 1, "QPSK": 2, "16QAM": 4}[mod]
    return P.map_bits(R.integers(0, 2, n * b), mod)


def ber(a, b, mod):
    return np.mean(P.demap_bits(a, mod) != P.demap_bits(b, mod))


class Ext(unittest.TestCase):
    def test_fec_roundtrip_and_reject(self):
        for m in MODS:
            data = R.bytes(200)
            s = fec.protect(data, m)
            self.assertEqual(fec.recover(s, 200, m), data)
            self.assertIsNone(fec.recover(symbols(m, len(s)), 200, m))

    def test_ofdm(self):
        for m in MODS:
            s = symbols(m, 960)
            w = np.concatenate([np.zeros(231), ofdm.modulate(s), np.zeros(100)])
            w = np.convolve(w, [1, 0, 0.3j])[:len(w)] * np.exp(2j * np.pi * 0.002 * np.arange(len(w)))
            w = w + bench.noise(len(w), 1e-3)
            got = ofdm.demodulate(w, len(s))
            self.assertIsNotNone(got)
            self.assertLess(ber(got[0], s, m), 1e-3, m)
            self.assertLess(abs(got[2] - 0.002), 3e-4)

    def test_equalizer_reduces_error(self):
        for m in MODS:
            s = symbols(m)
            r = np.convolve(s, [1, 0.45, 0.2j])[:len(s)] + bench.noise(len(s), 1e-3)
            self.assertLess(ber(equalizer.ls_equalize(r, s[:400]), s, m), 2e-3, m)

    def test_mimo(self):
        for m in MODS:
            s = symbols(m)
            h = (R.standard_normal((2, 2)) + 1j * R.standard_normal((2, 2))) / np.sqrt(2) + np.eye(2)
            pilots = np.array([[1, 1], [1, -1]], complex)
            he = mimo.estimate(h @ pilots, pilots)
            np.testing.assert_allclose(he, h, atol=1e-9)
            n = lambda rows, k: bench.noise((rows, k), 1e-4)
            self.assertEqual(ber(mimo.mrc(np.outer(h[:, 0], s) + n(2, len(s)), h[:, 0]), s, m), 0)
            x = mimo.alamouti_encode(s)
            for nr in (1, 2):
                self.assertLess(ber(mimo.alamouti_decode(h[:nr] @ x + n(nr, x.shape[1]), h[:nr]), s, m), 2e-3)
            x = mimo.sm_encode(s)
            self.assertLess(ber(mimo.sm_detect(h @ x + n(2, x.shape[1]), h, 1e-4), s, m), 1e-2)

    def test_encryption(self):
        key = bytes(R.bytes(32))
        a, b = secure.Channel(key), secure.Channel(key)
        blob = a.seal(b"feedback", b"fb")
        with self.assertRaises(Exception):
            b.open(blob[:-1] + bytes([blob[-1] ^ 1]), b"fb")
        with self.assertRaises(Exception):
            b.open(blob, b"data")
        with self.assertRaises(Exception):
            secure.Channel(bytes(32)).open(blob, b"fb")
        self.assertEqual(b.open(blob, b"fb"), b"feedback")
        with self.assertRaises(ValueError):
            b.open(blob, b"fb")

    def test_jitter_buffer(self):
        j, out = stream.JitterBuffer(60_000, 20_000), []
        for seq in (0, 2, 1, 4):
            j.push(stream.pack(seq, seq * 20_000, bytes([seq])), seq * 20_000 + 5000)
        out = j.pop_due(500_000)[:5]
        self.assertEqual(out, [b"\0", b"\1", b"\2", None, b"\4"])

    def test_dataset_and_training(self):
        with tempfile.TemporaryDirectory() as d:
            path, cand = Path(d) / "s.jsonl", Path(d) / "c.json"
            for run in range(60):
                for i, snr in enumerate(R.uniform(5, 30, 4)):
                    m = MODS[(run + i) % 3]
                    q = {x: {"n": 8, "ok": 8 if snr > 4 + 6 * k else 0, "det": 8, "avail": True, "ber": 0.0,
                             "evm_snr_db": float(snr)} for k, x in enumerate(MODS)}
                    rfdata.record(path, {"snr_db": float(snr), "snr_valid": True, "quality": q, "kind": "image",
                                         "frame_seq": i, "data": {"mod": m, "slots": 10,
                                         "ok": 10 if snr > 8 + 6 * MODS.index(m) else 3}}, run=run, sent_seq=i)
            before = Path(__file__).with_name("asdr_ai_model.json")
            if not before.is_file():
                self.skipTest("model file is on Laptop 1")
            old = before.read_bytes()
            rep = rfdata.train(path, cand)
            rfdata.to_csv(rfdata.load(path), Path(d) / "s.csv")
            self.assertIn("rf_candidate", rep["BPSK"])
            self.assertEqual(before.read_bytes(), old)
            import asdr_ai_model
            asdr_ai_model.ReliabilityModel.load(cand)


if __name__ == "__main__":
    unittest.main(verbosity=2)
