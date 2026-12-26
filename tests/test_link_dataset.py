import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_sdr.intelligence.link_dataset import (
    DatasetConfig, SCENARIOS, FIELDS, groups, group_from_row, waveforms, evaluate,
    generate, write_dataset,
)


def config(**kwargs):
    defaults = dict(snr_values=(60,), scenarios=("awgn",), modulations=("QPSK",),
                    codings=("repetition",), payload_sizes=(8,), repeats=1)
    defaults.update(kwargs)
    return DatasetConfig(**defaults)


class TestLinkDataset(unittest.TestCase):
    def test_default_plan(self):
        c = DatasetConfig()
        self.assertEqual(len(c.modulations)*len(c.codings), 90)
        self.assertEqual(len(c.scenarios), 8)
        self.assertEqual(c.row_count, 79200)

    def test_group_splits_and_seeds(self):
        c = config(repeats=200, scenarios=("awgn", "combined"), snr_values=(0, 20))
        a = list(groups(c))
        b = list(groups(config(repeats=200, scenarios=("combined", "awgn"),
                               snr_values=(20, 0), modulations=("BPSK", "1024QAM"))))
        self.assertEqual({g.group_id:g for g in a}, {g.group_id:g for g in b})
        for field in ("group_id", "payload_seed"):
            self.assertEqual(len({getattr(g, field) for g in a}), len(a))
        self.assertEqual(len({g.channel.seed for g in a}), len(a))
        self.assertEqual({g.split for g in a}, {"train", "validation", "test"})
        train_fraction = sum(g.split=="train" for g in a)/len(a)
        self.assertTrue(.6 < train_fraction < .8)
        self.assertNotEqual(next(groups(c)).group_id, next(groups(config(seed=43))).group_id)

    def test_invalid(self):
        for kwargs in (dict(repeats=0), dict(seed=-1), dict(snr_values=(float("nan"),)),
                       dict(snr_values=(1,1)), dict(codings=("unknown",)),
                       dict(scenarios=("invalid",)), dict(payload_sizes=(0,)),
                       dict(modulations=()), dict(backend="bad")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                config(**kwargs)

    def test_every_scenario_and_replay(self):
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                g = next(groups(config(scenarios=(scenario,))))
                row = evaluate(g, "QPSK", "repetition")
                reconstructed = group_from_row(row)
                self.assertEqual(reconstructed, g)
                a = waveforms(g, "QPSK", "repetition")
                b = waveforms(reconstructed, "QPSK", "repetition")
                self.assertEqual(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])
                np.testing.assert_array_equal(a[2], b[2])
                self.assertEqual(a[3], b[3])
                self.assertEqual(row["packet_success"]+row["packet_error"], 1)
                self.assertEqual(row["goodput_bps"], row["packet_success"]*row["offered_bps"])

    def test_profiles_without_rs(self):
        c = config(modulations=DatasetConfig.modulations,
                   codings=tuple(x for x in DatasetConfig.codings if x != "reed_solomon"))
        rows = list(generate(c))
        self.assertEqual(len(rows), 80)
        self.assertTrue(all(r["packet_success"] == 1 for r in rows))
        self.assertEqual(len({r["group_id"] for r in rows}), 1)
        self.assertEqual(len({r["split"] for r in rows}), 1)
        self.assertEqual(len({r["payload_sha256"] for r in rows}), 1)

    def test_rs_profiles(self):
        # reedsolo is a verified dependency of both project environments.
        c = config(modulations=DatasetConfig.modulations, codings=("reed_solomon",))
        rows = list(generate(c))
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r["packet_success"] == 1 for r in rows))

    def test_rs_decode_error(self):
        from adaptive_sdr.phy.reed_solomon import ReedSolomonError
        g = next(groups(config()))
        with patch("adaptive_sdr.intelligence.link_dataset.BackendReceiver.receive",
                   side_effect=ReedSolomonError("uncorrectable")):
            row = evaluate(g, "QPSK", "reed_solomon")
        self.assertEqual(row["packet_error"], 1)
        self.assertEqual(row["goodput_bps"], 0)

    def test_failure_and_unexpected_error(self):
        g = next(groups(config(snr_values=(-50,))))
        row = evaluate(g, "QPSK", "repetition")
        self.assertEqual(row["packet_error"], 1)
        self.assertEqual(row["goodput_bps"], 0)
        with patch("adaptive_sdr.intelligence.link_dataset.BackendReceiver.receive",
                   side_effect=RuntimeError("unexpected")):
            with self.assertRaises(RuntimeError):
                evaluate(g, "QPSK", "repetition")

    def test_csv_manifest_and_no_overwrite(self):
        c = config(modulations=("BPSK", "QPSK"), repeats=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"dataset.csv"
            m = write_dataset(path, c, "abc123")
            self.assertEqual(m["rows"], 4)
            self.assertEqual(sum(m["split_rows"].values()), 4)
            self.assertEqual(m["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(json.loads(path.with_suffix(".manifest.json").read_text())["source_commit"], "abc123")
            with path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames), FIELDS)
                rows = list(reader)
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({r["group_id"] for r in rows}), 2)
            self.assertEqual(group_from_row(rows[0]), next(groups(c)))
            with self.assertRaises(FileExistsError):
                write_dataset(path, c, "abc123")

    def test_incomplete_output_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"dataset.csv"
            with patch("adaptive_sdr.intelligence.link_dataset.generate",
                       side_effect=RuntimeError("failed trial")):
                with self.assertRaises(RuntimeError):
                    write_dataset(path, config(), "abc123")
            self.assertFalse(path.exists())
            self.assertFalse(path.with_suffix(".manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
