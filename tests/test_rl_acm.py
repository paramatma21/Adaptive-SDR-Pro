import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.acm_learning import CANDIDATE_FIELDS,candidate_vector
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.link_dataset import DatasetConfig,write_dataset
from adaptive_sdr.intelligence.rl_acm import (
    BanditArm,PacketBandit,quality_bin,packet_reward,fit_bandit,train_bandit,
    controller_to_dict,controller_from_dict,evaluate_bandit,run_experiment)
from adaptive_sdr.intelligence.threshold_acm import ACMProfile,ACMTrial
from adaptive_sdr.phy.backend_transceiver import BackendTransmitter,BackendReceiver


def vector(sinr,detected=True):
    f=dict.fromkeys(CLASSIFIER_FEATURES,0.)
    f.update(quality_detected=float(detected),sinr_estimate_db=float(sinr))
    return tuple(f[k] for k in CLASSIFIER_FEATURES)


P1=ACMProfile("BPSK","repetition",8,24,32,4e6,2160)
P2=ACMProfile("QPSK","none",8,8,32,4e6,1040)


def synthetic():
    return [ACMTrial(f"{split}-{i}",split,"awgn",snr,p,vector(snr),
                     int(p==P1 or snr>=10))
            for split in ("train","validation","test")
            for i,snr in enumerate((0,0,0,10,10,10,20,20,20))
            for p in (P1,P2)]


class TestBanditACM(unittest.TestCase):
    def test_state_and_reward(self):
        self.assertEqual(quality_bin(-.01,10.),-1)
        self.assertEqual(quality_bin(10.,10.),1)
        self.assertEqual(packet_reward(P2,1,P2.offered_bps),1.)
        self.assertAlmostEqual(packet_reward(P1,1,P2.offered_bps),P1.offered_bps/P2.offered_bps)
        self.assertEqual(packet_reward(P2,0,P2.offered_bps,2.),-2.)
        self.assertFalse(any(k in CANDIDATE_FIELDS for k in ("nominal_snr_db","packet_success","group_id","split")))

    def test_q_updates_and_unique_support(self):
        m,info=fit_bandit(synthetic(),rounds=100,seed=42)
        self.assertEqual(info["independent_training_groups"],9)
        self.assertEqual(info["replayed_actions"],18)
        self.assertEqual(info["unreplayed_actions"],0)
        self.assertEqual(info["replay_rounds"],2)
        self.assertEqual(sum(a.groups for a in m.predictor.arms),18)
        self.assertEqual(info["exploration_actions"]+info["exploitation_actions"],18)
        x=np.stack([candidate_vector(vector(s),p) for s,p in ((0,P1),(0,P2),(20,P2))])
        p,n,q=m.predictor.scores(x)
        np.testing.assert_array_equal(p,[1.,0.,1.])
        np.testing.assert_array_equal(n,[3,3,3])
        np.testing.assert_allclose(q,[P1.offered_bps/P2.offered_bps,-1.,1.])

    def test_partial_replay_only_selected_outcomes(self):
        m,info=fit_bandit(synthetic(),rounds=1,epsilon=1.,seed=7)
        self.assertEqual(info["replayed_actions"],9)
        self.assertEqual(info["exploration_actions"],9)
        self.assertEqual(info["unreplayed_actions"],9)
        self.assertEqual(sum(a.groups for a in m.predictor.arms),9)
        self.assertEqual(controller_to_dict(m),controller_to_dict(train_bandit(synthetic(),rounds=1,epsilon=1.,seed=7)))

    def test_guarded_selection_and_unseen_states(self):
        m=train_bandit(synthetic())
        self.assertEqual(m.select(vector(0),32).profile,P1)
        self.assertEqual(m.select(vector(20),32).profile,P2)
        self.assertIsNone(m.select(vector(30),32))
        self.assertIsNone(m.select(vector(20,False),32))
        self.assertIsNone(m.select(vector(20),64))
        self.assertIsNone(train_bandit(synthetic(),min_groups=4).select(vector(20),32))
        gaps=[t for t in synthetic() if t.nominal_snr_db!=10]
        self.assertIsNone(train_bandit(gaps).select(vector(10),32))

    def test_reward_penalty_changes_policy(self):
        rows=[ACMTrial(f"{s}-{i}",s,"awgn",20.,p,vector(20),int(p==P1 or i!=0))
              for s in ("train","validation","test") for i in range(10) for p in (P1,P2)]
        self.assertEqual(train_bandit(rows,failure_penalty=1.).select(vector(20),32).profile,P2)
        self.assertEqual(train_bandit(rows,failure_penalty=10.).select(vector(20),32).profile,P1)

    def test_holdout_not_used(self):
        rows=synthetic()
        a=train_bandit(rows)
        b=train_bandit([replace(t,success=1-t.success) if t.split!="train" else t for t in rows])
        self.assertEqual(controller_to_dict(a),controller_to_dict(b))

    def test_json_roundtrip_and_invalid_arm(self):
        a=train_bandit(synthetic())
        data=json.loads(json.dumps(controller_to_dict(a)))
        b=controller_from_dict(data)
        self.assertEqual(controller_to_dict(b),data)
        self.assertEqual(a.select(vector(20),32),b.select(vector(20),32))
        with self.assertRaises(ValueError):
            controller_from_dict(dict(data,feature_names=["packet_success"]))
        with self.assertRaises(ValueError):
            PacketBandit((P1,P2),(BanditArm(0,1,3,3,-1.),))
        with self.assertRaises(ValueError):
            BanditArm(0,1,3,4,0.)

    def test_group_evaluation_and_phy(self):
        rows=synthetic()
        a=train_bandit(rows)
        changed=[replace(t,features=vector(0,False)) if t.group_id=="test-0" else t for t in rows]
        m=evaluate_bandit(a,changed,"test")
        self.assertEqual(m["groups"],9)
        self.assertEqual(m["attempted"],8)
        self.assertEqual(m["delivered"],8)
        self.assertEqual(m["outages"],1)
        self.assertEqual(sum(d["realized_reward"] for d in m["decisions"])/9,m["mean_group_reward"])
        payload=b"12345678"
        p=ACMProfile("QPSK","none",8,8,len(payload),4e6,
                     BackendTransmitter().encode(payload,"QPSK","none").size)
        trials=[ACMTrial(f"{s}-{i}",s,"awgn",20.,p,vector(20),1)
                for s in ("train","validation","test") for i in range(5)]
        decision,wave=train_bandit(trials).encode(payload,dict(zip(CLASSIFIER_FEATURES,vector(20))))
        self.assertEqual(decision.profile,p)
        self.assertEqual(BackendReceiver().receive(wave.ravel())[0].payload,payload)

    def test_report_and_baselines(self):
        c=DatasetConfig(snr_values=(15,45),scenarios=("awgn",),modulations=("BPSK","QPSK"),
                        codings=("none","repetition"),payload_sizes=(8,),repeats=12)
        with tempfile.TemporaryDirectory() as tmp:
            source,dest=Path(tmp)/"link.csv",Path(tmp)/"bandit"
            write_dataset(source,c,"source")
            r=run_experiment(source,dest,"commit")
            self.assertEqual(r["input_rows"],c.row_count)
            self.assertEqual(r["model_sha256"],_sha256(dest/"model.json"))
            self.assertEqual(r["decisions_sha256"],_sha256(dest/"decisions.csv"))
            for split in ("train","validation","test"):
                for k in ("threshold_baseline","decision_tree_baseline","random_forest_baseline"):
                    self.assertEqual(r["splits"][split]["groups"],r[k][split]["groups"])
            with (dest/"decisions.csv").open(newline="",encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),c.group_count)
            controller_from_dict(json.loads((dest/"model.json").read_text(encoding="utf-8")))
            with self.assertRaises(FileExistsError):
                run_experiment(source,dest,"commit")


if __name__=="__main__":
    unittest.main()
