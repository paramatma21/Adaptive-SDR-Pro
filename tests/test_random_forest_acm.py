import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.random_forest_acm import (
    PacketRandomForest,train_forest,controller_to_dict,controller_from_dict,run_experiment,
)
from adaptive_sdr.intelligence.acm_learning import training_rows,evaluate_learned
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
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
            for p in (P1,P2):
                rows.append(ACMTrial(f"{split}-{i}",split,"awgn",snr,p,vector(snr),int(p==P1 or snr>=10)))
    return rows


def fit(rows=None,**kwargs):
    opts=dict(target_success=.65,min_groups=1,n_estimators=12,min_samples_leaf=1)
    opts.update(kwargs)
    return train_forest(synthetic() if rows is None else rows,**opts)


class TestRandomForestACM(unittest.TestCase):
    def test_group_bootstrap_support(self):
        rows=synthetic()
        x,y,groups,weights,profiles,ranges=training_rows(rows)
        model=fit(rows,n_estimators=5,seed=42)
        unique=np.unique(groups)
        indices={g:np.flatnonzero(groups==g) for g in unique}
        rng=np.random.default_rng(42)
        for tree in model.predictor.trees:
            selected=np.concatenate([indices[g] for g in rng.choice(unique,size=len(unique),replace=True)])
            _=rng.integers(0,2**31-1)
            leaves=tree.leaves(x[selected])
            for leaf in np.unique(leaves):
                self.assertEqual(tree.group_support[leaf],len(set(groups[selected][leaves==leaf])))
            self.assertLessEqual(max(tree.group_support),len(unique))

    def test_mean_prediction_and_lower_quartile_support(self):
        model=fit(n_estimators=8)
        x,*_=training_rows(synthetic())
        scores,support=model.predictor.predict_scores(x)
        predictions=[t.predict_scores(x) for t in model.predictor.trees]
        np.testing.assert_allclose(scores,np.mean([v[0] for v in predictions],axis=0))
        np.testing.assert_array_equal(support,np.quantile([v[1] for v in predictions],.25,axis=0,method="lower"))
        self.assertTrue(np.all((scores>=0)&(scores<=1)))

    def test_selection_constraints(self):
        model=fit(n_estimators=32)
        self.assertEqual(model.select(vector(0),32).profile,P1)
        self.assertEqual(model.select(vector(20),32).profile,P2)
        self.assertIsNone(model.select(vector(20,False),32))
        self.assertIsNone(model.select(vector(25),32))
        self.assertIsNone(model.select(vector(20),64))
        self.assertIsNone(fit(min_groups=100).select(vector(20),32))

    def test_holdout_is_not_used(self):
        a=fit()
        altered=[replace(r,success=1-r.success) if r.split!="train" else r for r in synthetic()]
        b=fit(altered)
        self.assertEqual(controller_to_dict(a),controller_to_dict(b))

    def test_single_class_bootstrap(self):
        rows=synthetic()
        pos=fit([replace(r,success=1) for r in rows])
        neg=fit([replace(r,success=0) for r in rows])
        self.assertEqual(pos.select(vector(20),32).probability,1.)
        self.assertIsNone(neg.select(vector(20),32))

    def test_roundtrip_invalid(self):
        a=fit()
        data=json.loads(json.dumps(controller_to_dict(a)))
        b=controller_from_dict(data)
        self.assertEqual(controller_to_dict(a),controller_to_dict(b))
        self.assertEqual(a.select(vector(20),32),b.select(vector(20),32))
        with self.assertRaises(ValueError):
            controller_from_dict(dict(data,feature_names=["packet_success"]))
        with self.assertRaises(ValueError):
            controller_from_dict(dict(data,trees=[]))
        with self.assertRaises(ValueError):
            PacketRandomForest(())
        with self.assertRaises(ValueError):
            fit(n_estimators=0)

    def test_outages_count_in_evaluation(self):
        rows=synthetic()
        model=fit(n_estimators=32)
        rows=[replace(t,features=vector(0,False)) if t.group_id=="test-0" else t for t in rows]
        result=evaluate_learned(model,rows,"test")
        self.assertEqual(result["groups"],9)
        self.assertEqual(result["attempted"],8)
        self.assertEqual(result["delivered"],8)
        self.assertEqual(result["outages"],1)
        self.assertEqual(result["candidate_prediction"]["candidate_rows"],16)

    def test_transmitter_integration(self):
        p=ACMProfile("QPSK","none",8,8,8,4e6,BackendTransmitter().encode(b"12345678","QPSK","none").size)
        rows=[ACMTrial(f"{split}-{i}",split,"awgn",20.,p,vector(20),1)
              for split in ("train","validation","test") for i in range(5)]
        model=fit(rows)
        d,y=model.encode(b"12345678",dict(zip(CLASSIFIER_FEATURES,vector(20))))
        self.assertEqual(d.profile,p)
        self.assertEqual(BackendReceiver().receive(y.ravel())[0].payload,b"12345678")

    def test_export_and_same_test_groups(self):
        c=DatasetConfig(snr_values=(15,45),scenarios=("awgn",),modulations=("BPSK","QPSK"),
                        codings=("none","repetition"),payload_sizes=(8,),repeats=12)
        with tempfile.TemporaryDirectory() as tmp:
            source,dest=Path(tmp)/"link.csv",Path(tmp)/"forest"
            write_dataset(source,c,"source")
            report=run_experiment(source,dest,"commit",n_estimators=8,min_samples_leaf=2)
            self.assertEqual(report["input_rows"],c.row_count)
            self.assertEqual(report["model_sha256"],_sha256(dest/"model.json"))
            self.assertEqual(report["bootstrap"],"independent_channel_groups")
            for split in ("train","validation","test"):
                ours=report["splits"][split]
                for name in ("threshold_baseline","decision_tree_baseline"):
                    self.assertEqual(ours["groups"],report[name][split]["groups"])
                    self.assertAlmostEqual(ours["oracle_mean_group_goodput_bps"],report[name][split]["oracle_mean_group_goodput_bps"])
            with (dest/"decisions.csv").open(newline="",encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),c.group_count)
            restored=controller_from_dict(json.loads((dest/"model.json").read_text(encoding="utf-8")))
            self.assertEqual(len(restored.predictor.trees),8)
            with self.assertRaises(FileExistsError):
                run_experiment(source,dest,"commit")


if __name__=="__main__":
    unittest.main()
