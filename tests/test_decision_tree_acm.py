import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.acm_learning import CANDIDATE_FIELDS,candidate_vector,training_rows,evaluate_learned
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.decision_tree_acm import (
    PacketDecisionTree,train_tree,controller_to_dict,controller_from_dict,run_experiment,
)
from adaptive_sdr.intelligence.threshold_acm import ACMProfile,ACMTrial
from adaptive_sdr.intelligence.link_dataset import DatasetConfig,write_dataset
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.phy.backend_transceiver import BackendTransmitter,BackendReceiver


def vector(sinr,detected=True):
    f=dict.fromkeys(CLASSIFIER_FEATURES,0.)
    f.update(quality_detected=float(detected),sinr_estimate_db=float(sinr))
    return tuple(f[k] for k in CLASSIFIER_FEATURES)


P1=ACMProfile("BPSK","repetition",8,24,32,4e6,2160)
P2=ACMProfile("QPSK","none",8,8,32,4e6,1040)


def synthetic():
    rows=[]
    for split in ("train","validation","test"):
        for i,snr in enumerate((0,0,0,10,10,10,20,20,20)):
            for profile in (P1,P2):
                rows.append(ACMTrial(f"{split}-{i}",split,"awgn",snr,profile,vector(snr),
                                     int(profile==P1 or snr>=10)))
    return rows


class TestDecisionTreeACM(unittest.TestCase):
    def test_candidate_features(self):
        x=candidate_vector(vector(10),P1)
        self.assertEqual(x.shape,(64,))
        self.assertEqual(len(set(CANDIDATE_FIELDS)),64)
        features=dict(zip(CANDIDATE_FIELDS,x))
        self.assertEqual(features["modulation_BPSK"],1.)
        self.assertEqual(features["coding_repetition"],1.)
        self.assertEqual(features["native_code_rate"],1/3)
        self.assertEqual(features["offered_bps"],P1.offered_bps)
        self.assertTrue(all(k not in CANDIDATE_FIELDS for k in ("packet_success","scenario","nominal_snr_db","group_id","split")))

    def test_group_weights_and_support(self):
        rows=synthetic()
        x,y,g,w,profiles,ranges=training_rows(rows)
        self.assertEqual(x.shape,(18,64))
        self.assertEqual(len(set(g)),9)
        for group in set(g):
            self.assertAlmostEqual(w[g==group].sum(),1.)
        self.assertEqual(set(profiles),{P1,P2})
        self.assertEqual(ranges[(32,4e6)],(0.,25.))
        model=train_tree(rows,min_samples_leaf=1,min_groups=2)
        leaf=model.predictor.leaves(x)
        for i in np.unique(leaf):
            self.assertEqual(model.predictor.group_support[i],len(set(g[leaf==i])))

    def test_selection_and_outage(self):
        model=train_tree(synthetic(),min_samples_leaf=1,min_groups=2)
        self.assertEqual(model.select(vector(0),32).profile,P1)
        self.assertEqual(model.select(vector(20),32).profile,P2)
        self.assertIsNone(model.select(vector(20,False),32))
        self.assertIsNone(model.select(vector(26),32))
        self.assertIsNone(model.select(vector(20),64))
        self.assertIsNone(train_tree(synthetic(),min_samples_leaf=1,min_groups=100).select(vector(20),32))

    def test_no_holdout_labels_in_training(self):
        rows=synthetic()
        a=train_tree(rows,min_samples_leaf=1)
        b=train_tree([replace(t,success=1-t.success) if t.split!="train" else t for t in rows],min_samples_leaf=1)
        self.assertEqual(controller_to_dict(a),controller_to_dict(b))

    def test_single_class_training(self):
        rows=synthetic()
        positive=train_tree([replace(t,success=1) for t in rows],min_samples_leaf=1)
        negative=train_tree([replace(t,success=0) for t in rows],min_samples_leaf=1)
        self.assertEqual(positive.select(vector(10),32).probability,1.)
        self.assertIsNone(negative.select(vector(10),32))

    def test_safe_json_roundtrip(self):
        a=train_tree(synthetic(),min_samples_leaf=1)
        data=json.loads(json.dumps(controller_to_dict(a)))
        b=controller_from_dict(data)
        self.assertEqual(controller_to_dict(a),controller_to_dict(b))
        self.assertEqual(a.select(vector(20),32),b.select(vector(20),32))
        with self.assertRaises(ValueError):
            controller_from_dict(dict(data,feature_names=["packet_success"]))
        with self.assertRaises(ValueError):
            PacketDecisionTree((0,),(-1,),(0,),(1.,),(.5,),(1,))

    def test_group_metrics_and_outage(self):
        rows=synthetic()
        model=train_tree(rows,min_samples_leaf=1,min_groups=2)
        modified=[replace(t,features=vector(0,False)) if t.group_id=="test-0" else t for t in rows]
        result=evaluate_learned(model,modified,"test")
        self.assertEqual(result["groups"],9)
        self.assertEqual(result["attempted"],8)
        self.assertEqual(result["delivered"],8)
        self.assertEqual(result["delivery_rate"],8/9)
        self.assertEqual(result["candidate_prediction"]["candidate_rows"],16)
        self.assertAlmostEqual(result["candidate_prediction"]["brier"],0.)
        model=train_tree(rows,min_samples_leaf=1,min_groups=100)
        self.assertEqual(evaluate_learned(model,rows,"test")["outages"],9)

    def test_phy_encoder(self):
        p=ACMProfile("QPSK","none",8,8,8,4e6,BackendTransmitter().encode(b"12345678","QPSK","none").size)
        rows=[ACMTrial(f"{split}-{i}",split,"awgn",20.,p,vector(20),1)
              for split in ("train","validation","test") for i in range(5)]
        model=train_tree(rows,min_samples_leaf=1)
        d,y=model.encode(b"12345678",dict(zip(CLASSIFIER_FEATURES,vector(20))))
        self.assertEqual(d.profile,p)
        self.assertEqual(BackendReceiver().receive(y.ravel())[0].payload,b"12345678")

    def test_report_export_and_baseline(self):
        c=DatasetConfig(snr_values=(15,45),scenarios=("awgn",),modulations=("BPSK","QPSK"),
                        codings=("none","repetition"),payload_sizes=(8,),repeats=12)
        with tempfile.TemporaryDirectory() as tmp:
            source,dest=Path(tmp)/"link.csv",Path(tmp)/"tree"
            write_dataset(source,c,"source")
            report=run_experiment(source,dest,"commit",min_samples_leaf=2)
            self.assertEqual(report["input_rows"],c.row_count)
            self.assertEqual(report["model_sha256"],_sha256(dest/"model.json"))
            for split in ("train","validation","test"):
                self.assertEqual(report["splits"][split]["groups"],report["threshold_baseline"][split]["groups"])
                self.assertAlmostEqual(report["splits"][split]["oracle_mean_group_goodput_bps"],
                                       report["threshold_baseline"][split]["oracle_mean_group_goodput_bps"])
            with (dest/"decisions.csv").open(newline="",encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),c.group_count)
            restored=controller_from_dict(json.loads((dest/"model.json").read_text(encoding="utf-8")))
            self.assertEqual(len(restored.profiles),4)
            with self.assertRaises(FileExistsError):
                run_experiment(source,dest,"commit")


if __name__=="__main__":
    unittest.main()
