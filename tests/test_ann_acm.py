import csv
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.acm_learning import (
    CANDIDATE_FIELDS, LearnedACMController, candidate_vector, training_rows)
from adaptive_sdr.intelligence.ann_acm import (
    DenseLayer, SupportBank, PacketANN, N_FEATURES, N_CHANNEL,
    fit_ann, train_ann, controller_to_dict, controller_from_dict, run_experiment)
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, write_dataset
from adaptive_sdr.intelligence.threshold_acm import ACMProfile, ACMTrial
from adaptive_sdr.phy.backend_transceiver import BackendTransmitter, BackendReceiver


def vector(sinr, detected=True):
    f = dict.fromkeys(CLASSIFIER_FEATURES, 0.)
    f.update(quality_detected=float(detected), sinr_estimate_db=float(sinr))
    return tuple(f[k] for k in CLASSIFIER_FEATURES)


P1 = ACMProfile("BPSK", "repetition", 8, 24, 32, 4e6, 2160)
P2 = ACMProfile("QPSK", "none", 8, 8, 32, 4e6, 1040)


def synthetic():
    return [ACMTrial(f"{split}-{i}",split,"awgn",snr,p,vector(snr),
                     int(p==P1 or snr>=10))
            for split in ("train","validation","test")
            for i,snr in enumerate((0,0,0,10,10,10,20,20,20))
            for p in (P1,P2)]


def manual_model():
    w = np.zeros((1,N_FEATURES))
    w[0,CANDIDATE_FIELDS.index("sinr_estimate_db")] = .5
    layers = (DenseLayer(w, [-2.]), DenseLayer([[1.]], [-1.]))
    bank = SupportBank(32,4e6,np.asarray([vector(20)]*4+[vector(0)]*3))
    return PacketANN(np.zeros(N_FEATURES),np.ones(N_FEATURES),layers,(bank,),.5)


class TestPortableANN(unittest.TestCase):
    def test_numeric_inference(self):
        model = manual_model()
        x = np.stack([candidate_vector(vector(s),P1) for s in (0,20)])
        np.testing.assert_allclose(model.logits(x),[-1.,7.])
        scores,support = model.predict_scores(x)
        np.testing.assert_allclose(scores,1/(1+np.exp(-np.array([-1.,7.]))))
        np.testing.assert_array_equal(support,[3,4])

    def test_support_counts_and_contexts(self):
        model = manual_model()
        other = replace(P2,payload_bytes=64)
        x = np.stack([candidate_vector(vector(s),p)
                      for s,p in ((20,P1),(20,P2),(10,P1),(20,other))])
        np.testing.assert_array_equal(model.group_support(x),[4,4,0,0])

    def test_json_and_selection(self):
        m = LearnedACMController(manual_model(),(P1,P2),{(32,4e6):(0.,25.)},.9,3)
        data = json.loads(json.dumps(controller_to_dict(m)))
        restored = controller_from_dict(data)
        self.assertEqual(controller_to_dict(restored),data)
        self.assertEqual(restored.select(vector(20),32).profile,P2)
        self.assertIsNone(restored.select(vector(0),32))
        self.assertIsNone(restored.select(vector(20,False),32))
        self.assertIsNone(restored.select(vector(25),32))
        self.assertIsNone(restored.select(vector(20),64))

    def test_invalid_model(self):
        m = manual_model()
        with self.assertRaises(ValueError):
            replace(m,scale=np.zeros(N_FEATURES))
        with self.assertRaises(ValueError):
            replace(m,layers=(DenseLayer(np.ones((2,N_FEATURES)),[0,0]),))
        with self.assertRaises(ValueError):
            replace(m,banks=m.banks*2)
        with self.assertRaises(ValueError):
            m.predict_scores(np.ones((2,N_FEATURES+1)))
        with self.assertRaises(ValueError):
            m.predict_scores(np.full((2,N_FEATURES),np.nan))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch available in asdr-ai only")
class TestNativeANN(unittest.TestCase):
    def test_training_and_group_support(self):
        rows = synthetic()
        m,info = fit_ann(rows,epochs=60,device="cpu",target_success=.65,min_groups=1)
        x,*_ = training_rows(rows)
        scores,support = m.predictor.predict_scores(x)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(info["independent_training_groups"],9)
        self.assertEqual(sum(len(b.observations) for b in m.predictor.banks),9)
        self.assertTrue(np.all(support<=9))
        self.assertLess(info["final_epoch_loss"],info["initial_epoch_loss"])

    def test_selection_and_outage(self):
        m = train_ann(synthetic(),epochs=100,device="cpu",target_success=.65,min_groups=1)
        self.assertEqual(m.select(vector(0),32).profile,P1)
        self.assertEqual(m.select(vector(20),32).profile,P2)
        self.assertIsNone(m.select(vector(20,False),32))
        self.assertIsNone(m.select(vector(25),32))
        guarded = LearnedACMController(m.predictor,m.profiles,m.quality_ranges,.65,10)
        self.assertIsNone(guarded.select(vector(20),32))

    def test_holdout_not_used(self):
        rows = synthetic()
        a = train_ann(rows,epochs=12,device="cpu")
        b = train_ann([replace(t,success=1-t.success) if t.split!="train" else t for t in rows],
                      epochs=12,device="cpu")
        self.assertEqual(controller_to_dict(a),controller_to_dict(b))

    def test_single_class_training_and_phy(self):
        payload = b"12345678"
        p = ACMProfile("QPSK","none",8,8,len(payload),4e6,
                       BackendTransmitter().encode(payload,"QPSK","none").size)
        rows = [ACMTrial(f"{split}-{i}",split,"awgn",20.,p,vector(20),1)
                for split in ("train","validation","test") for i in range(5)]
        m = train_ann(rows,epochs=100,device="cpu",target_success=.65,min_groups=1)
        decision,wave = m.encode(payload,dict(zip(CLASSIFIER_FEATURES,vector(20))))
        self.assertEqual(decision.profile,p)
        self.assertEqual(BackendReceiver().receive(wave.ravel())[0].payload,payload)
        negative = train_ann([replace(t,success=0) for t in rows],epochs=100,device="cpu",
                             target_success=.65,min_groups=1)
        self.assertIsNone(negative.select(vector(20),len(payload)))

    @unittest.skipUnless(importlib.util.find_spec("xgboost") is not None,"XGBoost comparator required")
    def test_report_and_comparison(self):
        c = DatasetConfig(snr_values=(15,45),scenarios=("awgn",),modulations=("BPSK","QPSK"),
                          codings=("none","repetition"),payload_sizes=(8,),repeats=12)
        with tempfile.TemporaryDirectory() as tmp:
            source,dest = Path(tmp)/"link.csv",Path(tmp)/"ann"
            write_dataset(source,c,"source")
            report = run_experiment(source,dest,"commit",epochs=12,device="cpu")
            self.assertEqual(report["input_rows"],c.row_count)
            self.assertEqual(report["model_sha256"],_sha256(dest/"model.json"))
            for split in ("train","validation","test"):
                for k in ("decision_tree_baseline","random_forest_baseline","xgboost_baseline","threshold_baseline"):
                    self.assertEqual(report["splits"][split]["groups"],report[k][split]["groups"])
            with (dest/"decisions.csv").open(newline="",encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),c.group_count)
            controller_from_dict(json.loads((dest/"model.json").read_text(encoding="utf-8")))
            with self.assertRaises(FileExistsError):
                run_experiment(source,dest,"commit")


if __name__ == "__main__":
    unittest.main()
