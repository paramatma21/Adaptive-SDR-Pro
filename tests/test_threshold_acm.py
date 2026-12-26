import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from adaptive_sdr.intelligence.threshold_acm import (
    ACMProfile, ACMTrial, ThresholdController, ThresholdRule, calibrate_thresholds,
    evaluate_controller, read_trials, run_experiment, validate_trials,
)
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.channel_features import _sha256, probe_waveform
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, write_dataset
from adaptive_sdr.intelligence.link_quality import estimate_probe_quality
from adaptive_sdr.phy.backend_transceiver import BackendReceiver, BackendTransmitter


def vec(sinr,detected=True):
    features=dict.fromkeys(CLASSIFIER_FEATURES,0.)
    features.update(quality_detected=float(detected),sinr_estimate_db=float(sinr))
    return tuple(features[k] for k in CLASSIFIER_FEATURES)


P1=ACMProfile("BPSK","repetition",8,24,32,4e6,2160)
P2=ACMProfile("QPSK","none",8,8,32,4e6,1040)


def synthetic():
    trials=[]
    for split in ("train","validation","test"):
        for i,snr in enumerate((0,0,0,10,10,10,20,20,20)):
            for p in (P1,P2):
                trials.append(ACMTrial(f"{split}-{i}",split,"awgn",snr,p,vec(snr),
                                       int(p==P1 or snr>=10)))
    return trials


class TestThresholdACM(unittest.TestCase):
    def test_thresholds_and_profile_selection(self):
        controller=calibrate_thresholds(synthetic(),min_samples=3)
        by_profile={r.profile:r for r in controller.rules}
        self.assertEqual(by_profile[P1].threshold_db,0.)
        self.assertEqual(by_profile[P2].threshold_db,10.)
        self.assertEqual(controller.select(4.,32).profile,P1)
        self.assertEqual(controller.select(10.,32).profile,P2)
        self.assertIsNone(controller.select(-1,32))
        self.assertIsNone(controller.select(25,32))
        self.assertIsNone(controller.select(20,64))
        self.assertIsNone(controller.select(20,32,2e6))
        self.assertIsNone(controller.select(20,32,detected=False))

    def test_holdout_labels_not_used(self):
        rows=synthetic()
        a=calibrate_thresholds(rows)
        b=calibrate_thresholds([replace(t,success=1-t.success) if t.split!="train" else t for t in rows])
        self.assertEqual(a,b)

    def test_min_support_and_reliability(self):
        rows=synthetic()
        self.assertEqual(calibrate_thresholds(rows,min_samples=100).rules,())
        failing=[replace(t,success=0) for t in rows]
        self.assertEqual(calibrate_thresholds(failing,target_success=.9).rules,())
        with self.assertRaises(ValueError):
            calibrate_thresholds(rows,target_success=1.1)

    def test_reject_incomplete_or_leaking_groups(self):
        rows=synthetic()
        with self.assertRaises(ValueError):
            validate_trials(rows+[rows[0]])
        with self.assertRaises(ValueError):
            validate_trials(rows[1:])
        bad=list(rows)
        bad[1]=replace(bad[1],split="test")
        with self.assertRaises(ValueError):
            validate_trials(bad)
        with self.assertRaises(ValueError):
            validate_trials([t for t in rows if t.split!="validation"])

    def test_report_includes_outages(self):
        rows=synthetic()
        controller=calibrate_thresholds(rows)
        modified=[replace(t,features=vec(0,False)) if t.group_id=="test-0" else t for t in rows]
        report=evaluate_controller(controller,modified,"test")
        self.assertEqual(report["groups"],9)
        self.assertEqual(report["attempted"],8)
        self.assertEqual(report["outages"],1)
        self.assertEqual(report["attempted_success_rate"],1.)
        self.assertEqual(report["delivery_rate"],8/9)
        self.assertLess(report["mean_group_goodput_bps"],report["oracle_mean_group_goodput_bps"])
        none=evaluate_controller(ThresholdController(()),rows,"test")
        self.assertIsNone(none["attempted_per"])
        self.assertEqual(none["delivery_rate"],0)
        self.assertEqual(none["airtime_goodput_bps"],0)

    def test_model_roundtrip_and_invalid(self):
        model=calibrate_thresholds(synthetic())
        restored=ThresholdController.from_dict(json.loads(json.dumps(model.to_dict())))
        self.assertEqual(restored,model)
        with self.assertRaises(ValueError):
            ThresholdController.from_dict(dict(model.to_dict(),schema_version=99))
        with self.assertRaises(ValueError):
            model.select(float("nan"),32)

    def test_transmitter_integration(self):
        # Use actual measured context for the native hardware-free PHY encoder.
        p=ACMProfile("QPSK","none",8,8,8,4e6,BackendTransmitter().encode(b"12345678","QPSK","none").size)
        controller=ThresholdController((ThresholdRule(p,-10.,100.,10,10),))
        features=dict.fromkeys(CLASSIFIER_FEATURES,0.)
        features.update(quality_detected=1.,sinr_estimate_db=30.)
        rule,wave=controller.encode(b"12345678",features)
        self.assertEqual(rule.profile,p)
        self.assertEqual(BackendReceiver().receive(wave.ravel())[0].payload,b"12345678")
        features["quality_detected"]=0.
        self.assertEqual(controller.encode(b"12345678",features),(None,None))

    def test_real_dataset_join_and_report(self):
        config=DatasetConfig(snr_values=(15,45),scenarios=("awgn",),modulations=("BPSK","QPSK"),
                             codings=("none","repetition"),payload_sizes=(8,),repeats=12)
        with tempfile.TemporaryDirectory() as tmp:
            source,dest=Path(tmp)/"link.csv",Path(tmp)/"acm"
            write_dataset(source,config,"source")
            trials=read_trials(source)
            self.assertEqual(len(trials),config.row_count)
            self.assertEqual(len(validate_trials(trials)),config.group_count)
            self.assertTrue(all(len(t.features)==39 for t in trials))
            result=run_experiment(source,dest,"commit")
            self.assertEqual(result["input_rows"],config.row_count)
            self.assertEqual(sum(m["groups"] for m in result["splits"].values()),config.group_count)
            self.assertEqual(result["model_sha256"],_sha256(dest/"thresholds.json"))
            with (dest/"decisions.csv").open(newline="",encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),config.group_count)
            self.assertEqual(json.loads((dest/"report.json").read_text())["source_commit"],"commit")
            with self.assertRaises(FileExistsError):
                run_experiment(source,dest,"commit")
            source.write_text("tampered",encoding="utf-8")
            with self.assertRaises(ValueError):
                read_trials(source)


if __name__=="__main__":
    unittest.main()
