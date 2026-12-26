import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.channel_features import probe_waveform, simulate_probe
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, groups, write_dataset
from adaptive_sdr.intelligence.link_quality import (
    QUALITY_FIELDS, estimate_aligned, estimate_probe_quality, quality_vector,
    write_quality_dataset,
)


def config(**kwargs):
    defaults = dict(snr_values=(25,), scenarios=("awgn",), modulations=("BPSK", "QPSK"),
                    codings=("none",), payload_sizes=(8,), repeats=2)
    defaults.update(kwargs)
    return DatasetConfig(**defaults)


def noise(rng, n, power):
    return np.sqrt(power/2)*(rng.normal(size=n)+1j*rng.normal(size=n))


def reference_ratios(group):
    """Simulation-only expected powers in useful repeated training samples."""
    tx = np.pad(probe_waveform(), (0, 16))
    clean = replace(group.channel, snr_db=None, interference_db=None).apply(tx)[:len(tx)]
    interfered = replace(group.channel, snr_db=None).apply(tx)[:len(tx)]
    training = np.arange(400).reshape(5, 80)[1:, 16:].ravel()
    useful_signal = np.mean(abs(clean[training])**2)
    variance = np.mean(abs(clean)**2)*10**(-group.channel.snr_db/10)
    interference = np.mean(abs(interfered[training]-clean[training])**2)
    return 10*np.log10(useful_signal/variance), 10*np.log10(useful_signal/(variance+interference))


class TestLinkQuality(unittest.TestCase):
    def test_calibrated_aligned_awgn(self):
        rng = np.random.default_rng(22)
        n = 16384
        x = rng.choice([-1, 1], n).astype(complex)
        y = (1+.5j)*x+noise(rng, n, .0125)
        result = estimate_aligned(y, x, noise(rng, n, .0125))
        self.assertEqual(result.noise_method, "calibrated")
        self.assertAlmostEqual(result.snr_db, 20, delta=.3)
        self.assertAlmostEqual(result.sinr_db, 20, delta=.3)

    def test_calibrated_aligned_interference(self):
        rng = np.random.default_rng(19)
        n = 16384
        x = rng.choice([-1, 1], n)
        y = x+noise(rng,n,.001)+np.sqrt(.1)*np.exp(2j*np.pi*.13*np.arange(n))
        result = estimate_aligned(y, x, noise(rng,n,.001))
        self.assertAlmostEqual(result.snr_db, 30., delta=.3)
        self.assertAlmostEqual(result.sinr_db, 10*np.log10(1/.101), delta=.3)
        self.assertAlmostEqual(result.interference_power, .1, delta=.005)

    def test_unknown_noise_separation(self):
        rng = np.random.default_rng(11)
        x = rng.choice([-1,1], 1000)
        result = estimate_aligned(x+noise(rng,len(x),.01), x)
        self.assertIsNone(result.snr_db)
        self.assertIsNone(result.interference_power)
        self.assertAlmostEqual(result.sinr_db, 20, delta=1)
        self.assertEqual(result.features()["snr_available"], 0.)

    def test_awgn_probe_accuracy(self):
        for snr in (10,20,30,40):
            errors_snr, errors_sinr = [], []
            for group in groups(config(snr_values=(snr,), repeats=8)):
                result = estimate_probe_quality(simulate_probe(group))
                self.assertTrue(result.detected)
                truth_snr, truth_sinr = reference_ratios(group)
                errors_snr.append(abs(result.snr_db-truth_snr))
                errors_sinr.append(abs(result.sinr_db-truth_sinr))
            self.assertLess(float(np.median(errors_snr)), 1.5)
            self.assertLess(float(np.median(errors_sinr)), 1.5)

    def test_interference_probe_accuracy(self):
        errors_snr, errors_sinr = [], []
        for group in groups(config(snr_values=(30,), scenarios=("interference",), repeats=8)):
            result = estimate_probe_quality(simulate_probe(group))
            self.assertTrue(result.detected)
            self.assertGreater(result.snr_db-result.sinr_db, 10)
            self.assertGreater(result.interference_power, 0)
            truth_snr, truth_sinr = reference_ratios(group)
            errors_snr.append(abs(result.snr_db-truth_snr))
            errors_sinr.append(abs(result.sinr_db-truth_sinr))
        self.assertLess(float(np.median(errors_snr)), 2.)
        self.assertLess(float(np.median(errors_sinr)), 4.)

    def test_probe_with_calibrated_noise(self):
        group = next(groups(config()))
        tx = np.pad(probe_waveform(), (0,16))
        power = np.mean(abs(tx)**2)*10**(-group.channel.snr_db/10)
        n = noise(np.random.default_rng(17), 10000, power)
        q = estimate_probe_quality(simulate_probe(group), noise_only=n, sparse_interference=False)
        self.assertEqual(q.noise_method, "calibrated")
        self.assertAlmostEqual(q.noise_power, power, delta=.04*power)
        self.assertAlmostEqual(q.snr_db, reference_ratios(group)[0], delta=1.)

    def test_multipath_and_cfo(self):
        for scenario in ("multipath", "cfo"):
            for group in groups(config(scenarios=(scenario,), snr_values=(25,), repeats=4)):
                q = estimate_probe_quality(simulate_probe(group))
                self.assertTrue(q.detected)
                self.assertAlmostEqual(q.sinr_db, reference_ratios(group)[1], delta=2.5)

    def test_missing_and_clean(self):
        q = estimate_probe_quality(np.zeros(416, complex))
        self.assertFalse(q.detected)
        self.assertIsNone(q.snr_db)
        self.assertIsNone(q.sinr_db)
        self.assertEqual(tuple(q.features()), QUALITY_FIELDS)
        self.assertTrue(np.all(quality_vector(q.features()) == 0))
        q = estimate_probe_quality(probe_waveform())
        self.assertTrue(q.detected)
        self.assertTrue(np.isfinite(quality_vector(q.features())).all())
        self.assertGreater(q.sinr_db, 100)
        q = estimate_aligned(np.zeros(10), np.ones(10))
        self.assertFalse(q.detected)

    def test_sinr_only(self):
        group = next(groups(config()))
        q = estimate_probe_quality(simulate_probe(group), sparse_interference=False)
        self.assertTrue(q.detected)
        self.assertIsNone(q.snr_db)
        self.assertIsNotNone(q.sinr_db)
        self.assertEqual(q.features()["snr_available"], 0)
        decorated = dict(q.features(), packet_success=0, snr_db=999, group_id="bad")
        np.testing.assert_array_equal(quality_vector(q.features()), quality_vector(decorated))

    def test_invalid(self):
        for y,x in [(np.ones(3),np.ones(4)),(np.ones(4),np.zeros(4)),
                    (np.ones(4),np.full(4,np.nan))]:
            with self.assertRaises(ValueError):
                estimate_aligned(y,x)
        with self.assertRaises(ValueError):
            estimate_probe_quality(np.ones(20))
        with self.assertRaises(ValueError):
            estimate_probe_quality(probe_waveform(), sample_rate=0)
        with self.assertRaises(ValueError):
            estimate_probe_quality(probe_waveform(), noise_only=np.array([0,np.nan]))

    def test_dataset_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"link.csv", Path(tmp)/"quality.csv"
            write_dataset(src, config(), "dataset-commit")
            m = write_quality_dataset(src, dst, "quality-commit")
            self.assertEqual(m["groups"],2)
            self.assertEqual(m["input_rows"],4)
            self.assertEqual(m["input_source_commit"],"dataset-commit")
            self.assertEqual(m["sha256"],hashlib.sha256(dst.read_bytes()).hexdigest())
            with dst.open(newline="",encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames), ("group_id","split")+QUALITY_FIELDS)
                data = list(reader)
            self.assertEqual(len(data),2)
            self.assertTrue(all(np.isfinite(quality_vector(row)).all() for row in data))
            self.assertEqual(json.loads(dst.with_suffix(".manifest.json").read_text())["groups"],2)
            with self.assertRaises(FileExistsError):
                write_quality_dataset(src,dst,"quality-commit")
            src.write_text("tampered",encoding="utf-8")
            with self.assertRaises(ValueError):
                write_quality_dataset(src,Path(tmp)/"invalid.csv","quality-commit")


if __name__ == "__main__":
    unittest.main()
