import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.channel_features import (
    FEATURE_NAMES, RAW_FIELDS, PROBE_FIELDS, raw_features, probe_waveform,
    extract_features, feature_vector, simulate_probe, write_feature_dataset,
)
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, groups, write_dataset
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def config(**kwargs):
    defaults = dict(snr_values=(45,), scenarios=("awgn",), modulations=("BPSK", "QPSK"),
                    codings=("none",), payload_sizes=(8,), repeats=2)
    defaults.update(kwargs)
    return DatasetConfig(**defaults)


class TestChannelFeatures(unittest.TestCase):
    def test_feature_schema_and_zero(self):
        v = extract_features(np.zeros(416, complex))
        self.assertEqual(tuple(v), FEATURE_NAMES)
        self.assertEqual(len(FEATURE_NAMES), 25)
        self.assertEqual(len(set(FEATURE_NAMES)), len(FEATURE_NAMES))
        self.assertEqual(feature_vector(v).shape, (25,))
        self.assertTrue(np.isfinite(feature_vector(v)).all())
        self.assertEqual(v["sample_power_db"], -300)
        self.assertTrue(all(v[k] == 0 for k in PROBE_FIELDS))

    def test_known_tone(self):
        fs = 4e6
        t = np.arange(1024)/fs
        x = np.exp(2j*np.pi*250e3*t)
        v = raw_features(x, fs)
        self.assertAlmostEqual(v["sample_power_db"], 0, places=10)
        self.assertAlmostEqual(v["papr_db"], 0, places=10)
        self.assertAlmostEqual(v["fourth_moment"], 1, places=10)
        self.assertAlmostEqual(v["spectral_centroid_hz"], 250e3, delta=1)
        self.assertLess(v["spectral_rms_bandwidth_hz"], 3000)
        self.assertAlmostEqual(v["autocorr_lag32"], 1, places=10)
        self.assertLess(v["spectral_entropy"], .3)

    def test_power_scaling(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=512)+1j*rng.normal(size=512)
        a, b = raw_features(x), raw_features(3*x)
        self.assertAlmostEqual(b["sample_power_db"]-a["sample_power_db"], 20*np.log10(3))
        for k in RAW_FIELDS[1:]:
            self.assertAlmostEqual(a[k], b[k], places=8)

    def test_clean_probe(self):
        x = probe_waveform()
        v = extract_features(x)
        self.assertEqual(v["probe_detected"], 1)
        self.assertAlmostEqual(v["probe_score"], 1.)
        self.assertAlmostEqual(v["channel_gain_mean"], 1.)
        self.assertAlmostEqual(v["channel_gain_cv"], 0.)
        self.assertAlmostEqual(v["channel_temporal_variation"], 0.)
        self.assertAlmostEqual(v["delay_rms_samples"], 0.)
        self.assertAlmostEqual(v["cfo_estimate_hz"], 0.)

    def test_probe_gain_and_cfo(self):
        x = probe_waveform()
        c = WirelessChannel(taps=(.5+.5j,), cfo_hz=1800)
        y = c.apply(x)
        v = extract_features(np.r_[np.zeros(19), y, np.zeros(12)])
        self.assertEqual(v["probe_detected"], 1)
        self.assertAlmostEqual(v["cfo_estimate_hz"], 1800, places=5)
        self.assertAlmostEqual(v["channel_gain_mean"], np.sqrt(.5), places=7)

    def test_multipath_delay(self):
        c = WirelessChannel(taps=(1+0j, .25+.15j), delays=(0, 5))
        v = extract_features(c.apply(probe_waveform()))
        self.assertEqual(v["probe_detected"], 1)
        self.assertGreater(v["channel_gain_cv"], .1)
        weight = abs(.25+.15j)**2/(1+abs(.25+.15j)**2)
        expected = 5*np.sqrt(weight*(1-weight))
        self.assertAlmostEqual(v["delay_rms_samples"], expected, delta=.05)

    def test_no_detection_is_masked(self):
        rng = np.random.default_rng(19)
        v = extract_features(rng.normal(size=416)+1j*rng.normal(size=416))
        self.assertEqual(v["probe_detected"], 0)
        self.assertTrue(all(v[k] == 0 for k in PROBE_FIELDS))

    def test_probe_reproducible_and_fixed_length(self):
        g = next(groups(config()))
        h = next(groups(config(modulations=("1024QAM",), codings=("polar",))))
        np.testing.assert_array_equal(simulate_probe(g), simulate_probe(h))
        for scenario in ("multipath", "combined", "rayleigh", "rician", "cfo", "doppler", "interference"):
            j = next(groups(config(scenarios=(scenario,))))
            y = simulate_probe(j)
            self.assertEqual(y.shape, (416,))
            self.assertTrue(np.isfinite(feature_vector(extract_features(y))).all())
        self.assertEqual(simulate_probe(g).shape, (416,))

    def test_vector_does_not_include_labels(self):
        features = extract_features(probe_waveform())
        decorated = dict(features, group_id="x", split="test", snr_db=999,
                         packet_success=0, modulation="1024QAM", channel_seed=8)
        np.testing.assert_array_equal(feature_vector(features), feature_vector(decorated))

    def test_invalid(self):
        for x, fs in ((np.ones(10), 4e6), (np.ones((64,2)), 4e6),
                      (np.full(64, np.nan), 4e6), (np.ones(64), 0)):
            with self.subTest(fs=fs), self.assertRaises(ValueError):
                raw_features(x, fs)
        with self.assertRaises(ValueError):
            probe_waveform(training_blocks=1)
        with self.assertRaises(ValueError):
            probe_waveform(cp_length=64)

    def test_feature_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"link.csv"
            output = Path(tmp)/"features.csv"
            write_dataset(source, config(), "dataset-commit")
            m = write_feature_dataset(source, output, "feature-commit")
            self.assertEqual(m["groups"], 2)
            self.assertEqual(m["input_rows"], 4)
            self.assertEqual(m["input_source_commit"], "dataset-commit")
            self.assertEqual(m["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
            self.assertEqual(m["input_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            with output.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames), ("group_id","split")+FEATURE_NAMES)
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["group_id"] for r in rows}, {g.group_id for g in groups(config())})
            self.assertTrue(all(np.isfinite(feature_vector(r)).all() for r in rows))
            self.assertEqual(json.loads(output.with_suffix(".manifest.json").read_text())["groups"], 2)
            with self.assertRaises(FileExistsError):
                write_feature_dataset(source, output, "feature-commit")
            with source.open("a", encoding="utf-8") as f:
                f.write("tampered\n")
            with self.assertRaises(ValueError):
                write_feature_dataset(source, Path(tmp)/"invalid.csv", "feature-commit")

    def test_inconsistent_group_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"link.csv"
            out = Path(tmp)/"features.csv"
            write_dataset(source, config(), "dataset-commit")
            source.with_suffix(".manifest.json").unlink()
            with source.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fields, rows = reader.fieldnames, list(reader)
            rows[1]["split"] = "validation" if rows[0]["split"] != "validation" else "train"
            with source.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                write_feature_dataset(source, out, "feature-commit")
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
