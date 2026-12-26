import csv
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.acm_learning import CANDIDATE_FIELDS,LearnedACMController,training_rows,candidate_vector,evaluate_learned
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.xgboost_acm import (
    BoostTree,PacketXGBoost,parse_boost_tree,fit_xgboost,train_xgboost,
    controller_to_dict,controller_from_dict,run_experiment,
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
            for p in (P1,P2):
                rows.append(ACMTrial(f"{split}-{i}",split,"awgn",snr,p,vector(snr),int(p==P1 or snr>=10)))
    return rows


def manual_tree():
    return {"nodeid":0,"split":"sinr_estimate_db","split_condition":10.,
            "yes":1,"no":2,"missing":2,"children":[{"nodeid":1,"leaf":-3.},{"nodeid":2,"leaf":3.}]}


class TestPortableXGBoost(unittest.TestCase):
    def test_numeric_split_and_margin(self):
        tree=replace(parse_boost_tree(json.dumps(manual_tree())),group_support=(0,4,5))
        x=np.stack([candidate_vector(vector(q),P1) for q in (9.9,10.,10.1)])
        np.testing.assert_array_equal(tree.leaves(x),[1,2,2])
        model=PacketXGBoost((tree,))
        margin,support=model.margins_and_support(x)
        np.testing.assert_array_equal(margin,[-3.,3.,3.])
        np.testing.assert_array_equal(support,[4,5,5])
        np.testing.assert_allclose(model.predict_scores(x)[0],1/(1+np.exp(-np.array([-3.,3.,3.]))))

    def test_lower_quartile_support(self):
        tree=parse_boost_tree(manual_tree())
        trees=tuple(replace(tree,group_support=(0,n,n)) for n in (1,3,5,7))
        model=PacketXGBoost(trees)
        x=candidate_vector(vector(20),P1).reshape(1,-1)
        margin,support=model.margins_and_support(x)
        self.assertEqual(margin[0],12.)
        self.assertEqual(support[0],1)

    def test_portable_model_roundtrip_no_dependency(self):
        tree=replace(parse_boost_tree(manual_tree()),group_support=(0,4,5))
        model=LearnedACMController(PacketXGBoost((tree,)),(P1,P2),{(32,4e6):(0.,25.)},.9,3)
        data=json.loads(json.dumps(controller_to_dict(model)))
        restored=controller_from_dict(data)
        self.assertEqual(json.loads(json.dumps(controller_to_dict(restored))),data)
        self.assertEqual(restored.select(vector(20),32).profile,P2)
        self.assertIsNone(restored.select(vector(0),32))
        self.assertIsNone(restored.select(vector(20,False),32))
        self.assertIsNone(restored.select(vector(25),32))
        self.assertIsNone(restored.select(vector(20),64))

    def test_invalid_schema(self):
        with self.assertRaises(ValueError):
            parse_boost_tree(dict(manual_tree(),split="packet_success"))
        with self.assertRaises(ValueError):
            parse_boost_tree(dict(manual_tree(),children=[{"nodeid":1,"leaf":1.},{"nodeid":1,"leaf":0.}]))
        with self.assertRaises(ValueError):
            BoostTree((0,),(0,),(-1,),(0,),(1.,),(0.,),(1,))
        with self.assertRaises(ValueError):
            PacketXGBoost(())
        with self.assertRaises(ValueError):
            PacketXGBoost((parse_boost_tree(manual_tree()),),1.)


@unittest.skipUnless(importlib.util.find_spec("xgboost") is not None,"XGBoost available in asdr-ai only")
class TestNativeXGBoost(unittest.TestCase):
    def test_native_probability_and_group_support(self):
        import xgboost as xgb
        rows=synthetic()
        model,native=fit_xgboost(rows,rounds=40,target_success=.65,min_groups=1)
        x,y,g,w,*_=training_rows(rows)
        d=xgb.DMatrix(x,feature_names=list(CANDIDATE_FIELDS),nthread=1)
        np.testing.assert_allclose(model.predictor.predict_scores(x)[0],native.predict(d),atol=2e-6,rtol=2e-6)
        expected=np.asarray(native.predict(d,pred_leaf=True)).reshape(len(x),40)
        for i,t in enumerate(model.predictor.trees):
            leaf=t.leaves(x)
            np.testing.assert_array_equal(np.asarray(t.node_ids)[leaf],expected[:,i])
            for k in np.unique(leaf):
                self.assertEqual(t.group_support[k],len(set(g[leaf==k])))

    def test_selection_and_outage(self):
        m=train_xgboost(synthetic(),rounds=100,target_success=.65,min_groups=1)
        self.assertEqual(m.select(vector(0),32).profile,P1)
        self.assertEqual(m.select(vector(20),32).profile,P2)
        self.assertIsNone(m.select(vector(20,False),32))
        self.assertIsNone(m.select(vector(25),32))
        self.assertIsNone(train_xgboost(synthetic(),rounds=40,min_groups=100).select(vector(20),32))

    def test_holdout_not_used(self):
        rows=synthetic()
        a=train_xgboost(rows,rounds=30)
        b=train_xgboost([replace(t,success=1-t.success) if t.split!="train" else t for t in rows],rounds=30)
        self.assertEqual(controller_to_dict(a),controller_to_dict(b))

    def test_single_class_training_and_phy(self):
        p=ACMProfile("QPSK","none",8,8,8,4e6,BackendTransmitter().encode(b"12345678","QPSK","none").size)
        rows=[ACMTrial(f"{split}-{i}",split,"awgn",20.,p,vector(20),1)
              for split in ("train","validation","test") for i in range(5)]
        model=train_xgboost(rows,rounds=100,target_success=.65,min_groups=1)
        decision,wave=model.encode(b"12345678",dict(zip(CLASSIFIER_FEATURES,vector(20))))
        self.assertEqual(decision.profile,p)
        self.assertEqual(BackendReceiver().receive(wave.ravel())[0].payload,b"12345678")
        negative=train_xgboost([replace(t,success=0) for t in rows],rounds=100,target_success=.65,min_groups=1)
        self.assertIsNone(negative.select(vector(20),8))

    def test_report_and_comparison(self):
        import xgboost as xgb
        c=DatasetConfig(snr_values=(15,45),scenarios=("awgn",),modulations=("BPSK","QPSK"),
                        codings=("none","repetition"),payload_sizes=(8,),repeats=12)
        with tempfile.TemporaryDirectory() as tmp:
            source,dest=Path(tmp)/"link.csv",Path(tmp)/"boosted"
            write_dataset(source,c,"source")
            report=run_experiment(source,dest,"commit",rounds=12)
            self.assertEqual(report["input_rows"],c.row_count)
            self.assertEqual(report["model_sha256"],_sha256(dest/"model.json"))
            self.assertEqual(report["native_model_sha256"],_sha256(dest/"native_xgboost.json"))
            for split in ("train","validation","test"):
                for k in ("decision_tree_baseline","random_forest_baseline","threshold_baseline"):
                    self.assertEqual(report["splits"][split]["groups"],report[k][split]["groups"])
            with (dest/"decisions.csv").open(newline="",encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),c.group_count)
            model=controller_from_dict(json.loads((dest/"model.json").read_text(encoding="utf-8")))
            booster=xgb.Booster()
            booster.load_model(str(dest/"native_xgboost.json"))
            x=candidate_vector(vector(20),model.profiles[0]).reshape(1,-1)
            d=xgb.DMatrix(x,feature_names=list(CANDIDATE_FIELDS),nthread=1)
            np.testing.assert_allclose(model.predictor.predict_scores(x)[0],booster.predict(d),atol=2e-6,rtol=2e-6)
            with self.assertRaises(FileExistsError):
                run_experiment(source,dest,"commit")


if __name__=="__main__":
    unittest.main()
