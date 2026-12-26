import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.modulation_recognition import (
    AMR_FIELDS, OFDM_MODES, SINGLE_CARRIER_MODES, AMRObservation,
    amr_features, amr_vector, simulate_observation, generate_amr, train_amr,
    evaluate_amr, classify_amr, run_amr,
)
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.link_dataset import DatasetConfig,groups


def config(**kwargs):
    opts=dict(snr_values=(25,40),scenarios=("awgn","multipath"),
              modulations=("BPSK",),codings=("none",),payload_sizes=(32,),repeats=12)
    opts.update(kwargs)
    return DatasetConfig(**opts)


def synthetic(labels=("BPSK","QPSK","16QAM")):
    rng=np.random.default_rng(14)
    records=[]
    for split,num in (("train",30),("validation",8),("test",8)):
        for i in range(num):
            for index,label in enumerate(labels):
                x=rng.normal(0,.05,len(AMR_FIELDS))
                x[index]+=8
                records.append(AMRObservation(f"{split}-{i}",split,label,20.,"awgn",tuple(x)))
    return records


class TestModulationRecognition(unittest.TestCase):
    def test_schema_gain_phase_invariance(self):
        rng=np.random.default_rng(12)
        x=rng.normal(size=1024)+1j*rng.normal(size=1024)
        a=amr_features(x)
        b=amr_features(2.3j*x)
        self.assertEqual(tuple(a),AMR_FIELDS)
        self.assertEqual(len(AMR_FIELDS),52)
        np.testing.assert_allclose(amr_vector(a),amr_vector(b),atol=1e-10)
        np.testing.assert_array_equal(amr_vector(a),amr_vector(dict(a,label="BPSK",snr_db=99)))

    def test_all_supported_single_carrier_modes(self):
        g=next(groups(config(snr_values=(40,),scenarios=("awgn",),repeats=1)))
        self.assertEqual(len(SINGLE_CARRIER_MODES),27)
        for mode in SINGLE_CARRIER_MODES:
            with self.subTest(mode=mode):
                y=simulate_observation(g,mode,"single_carrier")
                self.assertEqual(y.shape,(1024,))
                self.assertTrue(np.isfinite(amr_vector(amr_features(y))).all())

    def test_all_integrated_ofdm_modes(self):
        g=next(groups(config(snr_values=(40,),scenarios=("awgn",),repeats=1)))
        for mode in OFDM_MODES:
            with self.subTest(mode=mode):
                y=simulate_observation(g,mode,"ofdm")
                self.assertIsNotNone(y)
                self.assertEqual(y.shape,(480,))
                self.assertTrue(np.isfinite(amr_vector(amr_features(y))).all())

    def test_acquisition_failure_retained(self):
        c=config(snr_values=(-50,),scenarios=("awgn",),repeats=1)
        records=list(generate_amr(c,"ofdm",("BPSK","QPSK")))
        self.assertEqual(len(records),2)
        self.assertTrue(all(r.features is None for r in records))

    def test_grouped_partitions(self):
        c=config(snr_values=(25,),scenarios=("awgn",),repeats=3)
        records=list(generate_amr(c,"single_carrier",("BPSK","QPSK")))
        self.assertEqual(len(records),6)
        for g in groups(c):
            members=[r for r in records if r.group_id==g.group_id]
            self.assertEqual({r.label for r in members},{"BPSK","QPSK"})
            self.assertEqual({r.split for r in members},{g.split})
        a=simulate_observation(next(groups(c)),"BPSK","single_carrier")
        b=simulate_observation(next(groups(c)),"BPSK","single_carrier")
        np.testing.assert_array_equal(a,b)

    def test_train_and_no_holdout_leakage(self):
        records=synthetic()
        model,report=train_amr(records,"ofdm")
        self.assertEqual(report["splits"]["test"]["accuracy"],1.)
        modified=[replace(r,features=tuple(5*v+20 for v in r.features)) if r.split!="train" else r for r in records]
        other,_=train_amr(modified,"ofdm")
        x=np.asarray([r.features for r in records])
        np.testing.assert_array_equal(model.predict_proba(x),other.predict_proba(x))
        self.assertEqual(model.amr_feature_names_,AMR_FIELDS)

    def test_reject_aware_metrics(self):
        records=synthetic()
        model,_=train_amr(records,"ofdm")
        test=[r for r in records if r.split=="test"]
        test[0]=replace(test[0],features=None)
        m=evaluate_amr(model,test,model.classes_)
        self.assertEqual(m["rejected"],1)
        self.assertLess(m["end_to_end_correct"],m["accuracy"])
        all_rejected=[replace(r,features=None) for r in test]
        m=evaluate_amr(model,all_rejected,model.classes_)
        self.assertIsNone(m["accuracy"])
        self.assertEqual(m["coverage"],0.)
        self.assertEqual(m["end_to_end_correct"],0.)

    def test_invalid_and_group_leakage(self):
        with self.assertRaises(ValueError):
            amr_features(np.zeros(100))
        with self.assertRaises(ValueError):
            amr_features(np.ones(20))
        with self.assertRaises(ValueError):
            amr_features(np.full(100,np.nan))
        records=synthetic()
        with self.assertRaises(ValueError):
            train_amr(records+[records[0]],"ofdm")
        broken=list(records)
        broken[1]=replace(broken[1],split="validation")
        with self.assertRaises(ValueError):
            train_amr(broken,"ofdm")
        with self.assertRaises(ValueError):
            list(generate_amr(config(),"ofdm",("BPSK","4096QAM")))

    def test_real_model_and_inference(self):
        c=config()
        records=list(generate_amr(c,"ofdm",("BPSK","QPSK")))
        model,report=train_amr(records,"ofdm")
        self.assertEqual(sum(v["total"] for v in report["splits"].values()),len(records))
        g=next(groups(c))
        y=simulate_observation(g,"BPSK","ofdm")
        q=classify_amr(model,y,"ofdm")
        self.assertIn(q["label"],model.classes_)
        self.assertAlmostEqual(sum(q["class_scores"].values()),1.)
        with self.assertRaises(ValueError):
            classify_amr(model,y,"single_carrier")
        with self.assertRaises(ValueError):
            classify_amr(model,y[:100],"ofdm")

    def test_export(self):
        import joblib
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"amr"
            c=config()
            report=run_amr(dest,c,"single_carrier",("BPSK","QPSK"),"source-commit",0)
            self.assertEqual(report["rows"],c.group_count*2)
            self.assertEqual(report["dataset_sha256"],_sha256(dest/"observations.csv"))
            self.assertEqual(report["model_sha256"],_sha256(dest/"model.joblib"))
            with (dest/"observations.csv").open(newline="",encoding="utf-8") as f:
                reader=csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames),
                    ("group_id","split","modulation_label","nominal_snr_db","scenario","acquired")+AMR_FIELDS)
                self.assertEqual(len(list(reader)),report["rows"])
            self.assertEqual(json.loads((dest/"report.json").read_text())["source_commit"],"source-commit")
            # Artifact is from this very test, never downloaded/untrusted.
            model=joblib.load(dest/"model.joblib")
            q=classify_amr(model,simulate_observation(next(groups(c)),"BPSK","single_carrier"),"single_carrier")
            self.assertIn(q["label"],model.classes_)
            with self.assertRaises(FileExistsError):
                run_amr(dest,c,"single_carrier",("BPSK","QPSK"),"source-commit",0)


if __name__=="__main__":
    unittest.main()
