import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.channel_features import probe_waveform, simulate_probe
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, groups, write_dataset
from adaptive_sdr.intelligence.evm_quality import (
    EVM_FIELDS, measure_evm, estimate_probe_evm, evm_vector, write_evm_dataset,
)
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from adaptive_sdr.phy.common_modulation import Modulation
from adaptive_sdr.phy.transceiver_config import MODULATIONS


def config(**kwargs):
    options=dict(snr_values=(30,),scenarios=("awgn",),modulations=("BPSK","QPSK"),
                 codings=("none",),payload_sizes=(8,),repeats=2)
    options.update(kwargs)
    return DatasetConfig(**options)


class TestEVMQuality(unittest.TestCase):
    def test_reference_evm_all_modulations(self):
        rng=np.random.default_rng(22)
        for name in MODULATIONS:
            with self.subTest(modulation=name):
                m=Modulation(name)
                x=m.modulate(rng.integers(0,2,100*m.bits_per_symbol))
                result=measure_evm(1.1*x,x)
                self.assertAlmostEqual(result.rms,.1)
                self.assertAlmostEqual(result.percent,10.)
                self.assertAlmostEqual(result.db,-20.)
                self.assertGreaterEqual(result.peak+1e-12,result.rms)

    def test_reference_awgn(self):
        rng=np.random.default_rng(10)
        x=rng.choice([-1,1],32768).astype(complex)
        y=x+np.sqrt(.01/2)*(rng.normal(size=len(x))+1j*rng.normal(size=len(x)))
        result=measure_evm(y,x)
        self.assertAlmostEqual(result.rms,.1,delta=.002)
        self.assertAlmostEqual(result.percent,10.,delta=.2)
        self.assertGreater(result.percentile95,result.rms)

    def test_perfect_probe(self):
        q=estimate_probe_evm(probe_waveform())
        self.assertTrue(q.available)
        self.assertLess(q.rms,1e-12)
        self.assertLess(q.equalized_rms,1e-12)
        self.assertAlmostEqual(q.equalized_coverage,1.)
        self.assertEqual(len(q.bins),62)
        self.assertEqual(len(q.subcarrier_rms),62)
        self.assertTrue(all(v is not None and v<1e-12 for v in q.subcarrier_rms))
        self.assertTrue(np.isfinite(q.db))

    def test_gain_and_cfo(self):
        c=WirelessChannel(taps=(.5+.7j,),cfo_hz=1800)
        q=estimate_probe_evm(np.r_[np.zeros(17),c.apply(probe_waveform()),np.zeros(8)])
        self.assertTrue(q.available)
        self.assertLess(q.rms,1e-10)
        self.assertLess(q.equalized_rms,1e-10)

    def test_static_multipath(self):
        c=WirelessChannel(taps=(1+0j,.25+.15j),delays=(0,5))
        q=estimate_probe_evm(c.apply(probe_waveform()))
        self.assertTrue(q.available)
        self.assertLess(q.rms,1e-10)
        self.assertLess(q.equalized_rms,1e-10)

    def test_deep_fade_coverage(self):
        c=WirelessChannel(taps=(1+0j,.98+0j),delays=(0,2))
        q=estimate_probe_evm(c.apply(probe_waveform()),threshold=.5)
        self.assertTrue(q.available)
        self.assertLess(q.equalized_coverage,1.)
        self.assertGreater(q.equalized_coverage,.8)
        self.assertTrue(any(v is None for v in q.subcarrier_rms))
        self.assertTrue(np.isfinite(evm_vector(q.features())).all())

    def test_cross_validated_channel_not_self_fit(self):
        x=probe_waveform().reshape(5,80)
        x[2::2]*=1.2
        q=estimate_probe_evm(x.ravel())
        self.assertTrue(q.available)
        # Opposite-parity estimate predicts 1.2 where the actual value is 1
        # and vice versa; the gain mismatch cannot disappear into the fit.
        self.assertAlmostEqual(q.rms,np.sqrt(2*.2**2/(1+1.2**2)),places=8)
        self.assertGreater(q.equalized_rms,.15)

    def test_awgn_sweep(self):
        medians=[]
        for snr in (10,20,30,40):
            values=[]
            for g in groups(config(snr_values=(snr,),repeats=8)):
                q=estimate_probe_evm(simulate_probe(g))
                self.assertTrue(q.available)
                values.append(q.rms)
            median=float(np.median(values))
            medians.append(median)
            # Nominal full-capture SNR differs from useful training SNR;
            # held-out channel estimation also contributes some error.
            self.assertLess(abs(20*np.log10(median)+snr),3.)
        self.assertTrue(all(a>b for a,b in zip(medians,medians[1:])))

    def test_interference(self):
        clean=[estimate_probe_evm(simulate_probe(g)).rms for g in groups(config(repeats=8))]
        noisy=[estimate_probe_evm(simulate_probe(g)).rms for g in groups(
            config(scenarios=("interference",),repeats=8))]
        self.assertGreater(np.median(noisy),4*np.median(clean))

    def test_unavailable_and_no_label_leakage(self):
        q=estimate_probe_evm(np.zeros(416))
        self.assertFalse(q.available)
        self.assertIsNone(q.rms)
        self.assertEqual(tuple(q.features()),EVM_FIELDS)
        np.testing.assert_array_equal(evm_vector(q.features()),np.zeros(len(EVM_FIELDS)))
        rng=np.random.default_rng(19)
        self.assertFalse(estimate_probe_evm(rng.normal(size=416)+1j*rng.normal(size=416)).available)
        q=estimate_probe_evm(probe_waveform())
        decorated=dict(q.features(),snr_db=99,packet_success=0,modulation="QPSK",group_id="x")
        np.testing.assert_array_equal(evm_vector(q.features()),evm_vector(decorated))

    def test_invalid(self):
        for y,x in [(np.ones(3),np.ones(4)),(np.ones(4),np.zeros(4)),
                    (np.ones(4),np.full(4,np.nan)),([],[])]:
            with self.assertRaises(ValueError):
                measure_evm(y,x)
        with self.assertRaises(ValueError):
            estimate_probe_evm(np.ones(20))
        with self.assertRaises(ValueError):
            estimate_probe_evm(probe_waveform(),sample_rate=0)
        with self.assertRaises(ValueError):
            estimate_probe_evm(probe_waveform(),min_gain_ratio=0)

    def test_csv_export(self):
        with tempfile.TemporaryDirectory() as folder:
            source,output=Path(folder)/"link.csv",Path(folder)/"evm.csv"
            write_dataset(source,config(),"dataset-commit")
            manifest=write_evm_dataset(source,output,"evm-commit")
            self.assertEqual(manifest["groups"],2)
            self.assertEqual(manifest["input_rows"],4)
            self.assertEqual(manifest["input_source_commit"],"dataset-commit")
            self.assertEqual(manifest["sha256"],hashlib.sha256(output.read_bytes()).hexdigest())
            with output.open(newline="",encoding="utf-8") as f:
                reader=csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames),("group_id","split")+EVM_FIELDS)
                rows=list(reader)
            self.assertEqual(len(rows),2)
            self.assertTrue(all(np.isfinite(evm_vector(r)).all() for r in rows))
            self.assertEqual(json.loads(output.with_suffix(".manifest.json").read_text())["groups"],2)
            with self.assertRaises(FileExistsError):
                write_evm_dataset(source,output,"evm-commit")
            source.write_text("tampered",encoding="utf-8")
            with self.assertRaises(ValueError):
                write_evm_dataset(source,Path(folder)/"invalid.csv","evm-commit")


if __name__=="__main__":
    unittest.main()
