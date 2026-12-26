from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.score_calibration import ScoreCalibrator,fit_calibrator,probability_metrics
from adaptive_sdr.intelligence.model_comparison import (
    choose_acm,compare_acm,load_acm_selection,find_acm_artifacts,_reports,
    calibrated_controller,PortableAMRForest,compare_amr,classify_selected_amr,find_amr_artifacts)
from adaptive_sdr.intelligence import decision_tree_acm as dt,random_forest_acm as rf,xgboost_acm as xb,ann_acm as ann,rl_acm as rl
from adaptive_sdr.intelligence.acm_learning import CANDIDATE_FIELDS,LearnedACMController,candidate_vector
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.threshold_acm import ACMTrial,ACMProfile
from adaptive_sdr.intelligence.cnn_iq import ARCH,IQCNN,model_to_dict as cnn_dict
from adaptive_sdr.intelligence.recurrent_iq import HIDDEN,INPUT,GATES,IQRecurrent,model_to_dict as rnn_dict
from adaptive_sdr.intelligence.modulation_recognition import AMR_FIELDS,amr_features,amr_vector


def vector(s):
    f=dict.fromkeys(CLASSIFIER_FEATURES,0.)
    f.update(quality_detected=1.,sinr_estimate_db=float(s))
    return tuple(f[k] for k in CLASSIFIER_FEATURES)


P1=ACMProfile("BPSK","repetition",8,24,32,4e6,2160)
P2=ACMProfile("QPSK","none",8,8,32,4e6,1040)


def trials():
    return [ACMTrial(f"{split}_{i}",split,"awgn",snr,p,vector(snr),int(p==P1 or snr>=10))
            for split in ("train","validation","test") for i,snr in enumerate((0,0,0,10,10,10,20,20,20))
            for p in (P1,P2)]


def acm_artifacts(rows):
    profiles=(P1,P2)
    ranges={(32,4e6):(0.,25.)}
    boost=xb.PacketXGBoost((xb.BoostTree((0,),(-1,),(-1,),(-1,),(0.,),(3.,),(9,)),))
    mlp=ann.PacketANN(np.zeros(len(CANDIDATE_FIELDS)),np.ones(len(CANDIDATE_FIELDS)),
                      (ann.DenseLayer(np.zeros((1,len(CANDIDATE_FIELDS))),[3.]),),
                      (ann.SupportBank(32,4e6,np.asarray([vector(s) for s in (0,0,0,10,10,10,20,20,20)])),))
    data={
        "decision_tree":dt.controller_to_dict(dt.train_tree(rows,min_samples_leaf=1)),
        "random_forest":rf.controller_to_dict(rf.train_forest(rows,min_samples_leaf=1,n_estimators=8)),
        "xgboost":xb.controller_to_dict(LearnedACMController(boost,profiles,ranges)),
        "ann":ann.controller_to_dict(LearnedACMController(mlp,profiles,ranges)),
        "rl":rl.controller_to_dict(rl.train_bandit(rows)),
    }
    return {k:(Path(k),dict(input_rows=len(rows),fit_split="train",source_commit="test"),v) for k,v in data.items()}


def iq_fixture(root):
    cnn_dir,rnn_dir=root/"cnn",root/"rnn"
    cnn_dir.mkdir();rnn_dir.mkdir()
    classes=("BPSK","QPSK")
    groups=[];splits=[];labels=[];raw=[]
    rng=np.random.default_rng(42)
    for split in ("train","validation","test"):
        for i in range(5):
            for label in classes:
                groups.append(f"{split}-{i}")
                splits.append(split);labels.append(label)
                x=(rng.choice([-1.,1.],480) if label=="BPSK" else
                   (rng.choice([-1.,1.],480)+1j*rng.choice([-1.,1.],480))/np.sqrt(2))
                raw.append(x.astype(np.complex64))
    n=len(raw)
    np.savez_compressed(cnn_dir/"iq_observations.npz",iq=np.stack(raw),acquired=np.ones(n,dtype=bool),
                        group_id=np.asarray(groups),split=np.asarray(splits),label=np.asarray(labels),
                        nominal_snr_db=np.full(n,25.),scenario=np.asarray(["awgn"]*n),domain=np.asarray("ofdm"))
    weights=[];biases=[];channels=2
    for out,k in ARCH:
        weights.append(np.zeros((out,channels,k)));biases.append(np.zeros(out));channels=out
    cnn=IQCNN("ofdm",classes,tuple(weights),tuple(biases),np.zeros((2,2*channels)),np.zeros(2))
    (cnn_dir/"model.json").write_text(json.dumps(cnn_dict(cnn)),encoding="utf-8")
    prior=dict(model_type="iq_cnn",source="simulation",source_commit="cnn",domain="ofdm",window=480,
               config={"seed":42},classes=list(classes),rows=n,
               dataset_sha256=_sha256(cnn_dir/"iq_observations.npz"),model_sha256=_sha256(cnn_dir/"model.json"),
               splits={k:dict(total=10,accepted=10) for k in ("train","validation","test")})
    (cnn_dir/"report.json").write_text(json.dumps(prior),encoding="utf-8")
    models={}
    for kind,count in GATES.items():
        m=IQRecurrent("ofdm",classes,kind,np.zeros((count*HIDDEN,INPUT)),np.zeros((count*HIDDEN,HIDDEN)),
                      np.zeros(count*HIDDEN),np.zeros(count*HIDDEN),np.zeros((2,2*HIDDEN)),np.zeros(2))
        f=rnn_dir/(kind+"_model.json")
        f.write_text(json.dumps(rnn_dict(m)),encoding="utf-8")
        models[kind]=dict(model_sha256=_sha256(f))
    r=dict(model_type="iq_recurrent_comparison",domain="ofdm",fit_split="train",classes=list(classes),rows=n,
           input_dataset_sha256=prior["dataset_sha256"],input_cnn_sha256=prior["model_sha256"],
           input_report_sha256=_sha256(cnn_dir/"report.json"),models=models)
    (rnn_dir/"report.json").write_text(json.dumps(r),encoding="utf-8")
    return cnn_dir,rnn_dir,r


class TestCalibration(unittest.TestCase):
    def test_binary_group_weighting_and_metrics(self):
        p=np.array([.8,.9,.1,.2,.9,.1])
        y=np.array([1,0,0,1,1,0])
        g=np.asarray(["a","a","b","b","c","c"])
        cal,info=fit_calibrator(p,y,g,"binary")
        self.assertEqual(info["before"]["groups"],3)
        self.assertLessEqual(info["after"]["log_loss"],info["before"]["log_loss"]+1e-12)
        repeats=np.array([0,1]*4+[2,3,4,5])
        same,_=fit_calibrator(p[repeats],y[repeats],g[repeats],"binary")
        self.assertEqual(cal,same)

    def test_fallback_no_evidence(self):
        cal,info=fit_calibrator([.9,.8],[1,1],["a","b"],"binary")
        self.assertEqual(cal,ScoreCalibrator("binary"))
        self.assertEqual(info["status"],"insufficient_validation_groups")
        _,info=fit_calibrator([.9,.8,.7],[1,1,1],["a","b","c"],"binary")
        self.assertEqual(info["status"],"single_validation_class")
        self.assertIsNone(probability_metrics(np.empty(0),np.empty(0,dtype=int),[],"binary")["brier"])

    def test_multiclass_order_and_validation(self):
        p=np.array([[.95,.05],[.8,.2],[.1,.9],[.01,.99]])
        y=np.array([0,1,1,0])
        cal,info=fit_calibrator(p,y,list("abcd"),"multiclass")
        q=cal.transform(p)
        np.testing.assert_array_equal(q.argmax(axis=1),p.argmax(axis=1))
        np.testing.assert_allclose(q.sum(axis=1),1)
        self.assertLessEqual(info["after"]["log_loss"],info["before"]["log_loss"])
        with self.assertRaises(ValueError):
            ScoreCalibrator("multiclass",1.,1.)
        with self.assertRaises(ValueError):
            cal.transform([[.8,.8]])

    def test_guarded_selection(self):
        base=rl.train_bandit(trials())
        m=calibrated_controller(base,ScoreCalibrator("binary",2.,0.))
        self.assertIsNone(m.select(vector(30),32))
        self.assertIsNone(m.select(vector(20),64))
        x=np.stack([candidate_vector(vector(0),P1),candidate_vector(vector(0),P2)])
        p,n=m.predictor.predict_scores(x)
        np.testing.assert_array_equal(n,[3,3])
        self.assertTrue(np.all((p>=0)&(p<=1)))

    def test_selection_support_and_tie(self):
        m=dict(attempted=3,attempted_success_rate=1.,mean_group_goodput_bps=10.,delivery_rate=.3)
        self.assertEqual(choose_acm({"threshold":m,"ann:raw":m},.9,3)["selected"],"threshold")
        self.assertIsNone(choose_acm({"threshold":dict(m,attempted=2)},.9,3)["selected"])


class TestComparison(unittest.TestCase):
    def test_acm_holdout_isolation_and_reload(self):
        rows=trials()
        artifacts=acm_artifacts(rows)
        report,bundle=compare_acm(rows,artifacts)
        changed=[replace(t,success=1-t.success) if t.split=="test" else t for t in rows]
        other,_=compare_acm(changed,artifacts)
        self.assertEqual(report["selection"],other["selection"])
        self.assertEqual(report["validation"],other["validation"])
        self.assertEqual(len(report["test"]),11)
        for variant in report["test"]:
            load_acm_selection(json.loads(json.dumps(bundle)),variant)
        self.assertEqual(load_acm_selection(bundle,"rl:raw").select(vector(20),32).profile,P2)

    def test_hash_discovery(self):
        rows=trials()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,(_,report,data) in acm_artifacts(rows).items():
                f=root/name;f.mkdir()
                (f/"model.json").write_text(json.dumps(data),encoding="utf-8")
                (f/"report.json").write_text(json.dumps(dict(report,input_sha256="dataset",
                    model_sha256=_sha256(f/"model.json"))),encoding="utf-8")
            found=find_acm_artifacts(_reports(root),"dataset")
            self.assertEqual(len(found),5)
            with self.assertRaises(ValueError):
                find_acm_artifacts(_reports(root),"wrong")
            with (root/"ann"/"model.json").open("a") as f:
                f.write(" ")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                find_acm_artifacts(_reports(root),"dataset")

    def test_amr_comparison_and_selected_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cnn,rnn,prior=iq_fixture(root)
            pair=find_amr_artifacts(_reports(root),"ofdm")
            self.assertEqual(pair[:2],(cnn,rnn))
            report,bundle=compare_amr(cnn,rnn,prior,"ofdm")
            self.assertEqual(set(report["test"]),{"extra_trees","cnn","lstm","gru"})
            self.assertEqual(report["selected"],"extra_trees")
            self.assertEqual(report["test"]["extra_trees"]["raw"]["accuracy"],1.)
            result=classify_selected_amr(json.loads(json.dumps(bundle)),np.ones(480),"ofdm")
            self.assertIn(result["label"],("BPSK","QPSK"))
            self.assertAlmostEqual(sum(result["class_scores"].values()),1.)
            with self.assertRaises(ValueError):
                classify_selected_amr(bundle,np.ones(1024),"single_carrier")
            corrupt=dict(prior,input_report_sha256="incorrect")
            with self.assertRaises(ValueError):
                compare_amr(cnn,rnn,corrupt,"ofdm")

    def test_forest_validation(self):
        data=dict(left=[-1],right=[-1],feature=[-2],threshold=[-2.],probabilities=[[.25,.75]])
        m=PortableAMRForest("ofdm",("BPSK","QPSK"),[data])
        p=m.predict_proba(np.zeros((1,len(AMR_FIELDS))))
        np.testing.assert_allclose(p,[[.25,.75]])
        with self.assertRaises(ValueError):
            PortableAMRForest("ofdm",("BPSK","QPSK"),[dict(data,probabilities=[[.4,.4]])])


if __name__=="__main__":
    unittest.main()
