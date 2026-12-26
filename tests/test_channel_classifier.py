import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.channel_classifier import (
    CLASSIFIER_FEATURES, ChannelObservation, ChannelClassifier, generate_observations,
    observation_features, observation_vector, train_classifier, run_experiment,
)
from adaptive_sdr.intelligence.channel_features import probe_waveform, _sha256
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, SCENARIOS, groups


def synthetic(classes=tuple(SCENARIOS)):
    """Controlled separable features for API tests, not a physical-channel benchmark."""
    rng=np.random.default_rng(14)
    records=[]
    for index,label in enumerate(classes):
        for split,count in (("train",20),("validation",5),("test",5)):
            for n in range(count):
                x=rng.normal(0,.08,len(CLASSIFIER_FEATURES))
                x[index]+=8.
                records.append(ChannelObservation(f"{label}-{split}-{n}",split,label,20.,tuple(x)))
    return records


def config():
    return DatasetConfig(snr_values=(20,40),scenarios=("awgn","multipath"),
                         modulations=("BPSK",),codings=("none",),payload_sizes=(32,),repeats=12)


class TestChannelClassifier(unittest.TestCase):
    def test_feature_schema(self):
        f=observation_features(probe_waveform())
        self.assertEqual(tuple(f),CLASSIFIER_FEATURES)
        self.assertEqual(len(CLASSIFIER_FEATURES),39)
        self.assertEqual(len(set(CLASSIFIER_FEATURES)),39)
        self.assertTrue(np.isfinite(observation_vector(f)).all())
        decorated=dict(f,scenario_label="awgn",nominal_snr_db=99,packet_success=1,group_id="bad")
        np.testing.assert_array_equal(observation_vector(decorated),observation_vector(f))

    def test_eight_class_model_and_roundtrip(self):
        records=synthetic()
        model,report=train_classifier(records)
        self.assertEqual(set(model.classes),set(SCENARIOS))
        self.assertEqual(report["splits"]["test"]["accuracy"],1.)
        restored=ChannelClassifier.from_dict(json.loads(json.dumps(model.to_dict())))
        x=np.asarray([r.features for r in records])
        np.testing.assert_allclose(model.predict_proba(x),restored.predict_proba(x))
        np.testing.assert_array_equal(model.predict(x),restored.predict(x))
        np.testing.assert_allclose(model.predict_proba(x).sum(axis=1),1.)
        self.assertEqual(np.asarray(report["splits"]["test"]["confusion_matrix"]).shape,(8,8))

    def test_binary_model(self):
        records=synthetic(("awgn","multipath"))
        model,report=train_classifier(records)
        self.assertEqual(len(model.coefficients),1)
        self.assertEqual(report["splits"]["test"]["accuracy"],1.)
        p=model.predict_proba(records[0].features)
        self.assertEqual(p.shape,(2,))
        self.assertAlmostEqual(p.sum(),1.)

    def test_no_holdout_training(self):
        records=synthetic()
        model,_=train_classifier(records)
        changed=[r if r.split=="train" else replace(r,features=tuple(2*v-10 for v in r.features))
                 for r in records]
        other,_=train_classifier(changed)
        np.testing.assert_array_equal(model.mean,other.mean)
        np.testing.assert_array_equal(model.coefficients,other.coefficients)
        np.testing.assert_array_equal(model.intercept,other.intercept)

    def test_group_integrity(self):
        records=synthetic(("awgn","multipath"))
        with self.assertRaises(ValueError):
            train_classifier(records+[replace(records[0],split="test")])
        with self.assertRaises(ValueError):
            train_classifier([r for r in records if not (r.split=="test" and r.label=="awgn")])
        with self.assertRaises(ValueError):
            train_classifier([replace(r,features=(float("nan"),)*39) if r==records[0] else r for r in records])

    def test_real_observation_generation(self):
        c=config()
        records=list(generate_observations(c))
        self.assertEqual(len(records),c.group_count)
        self.assertEqual({r.group_id for r in records},{g.group_id for g in groups(c)})
        self.assertEqual(len({r.group_id for r in records}),len(records))
        self.assertEqual({r.split for r in records},{"train","validation","test"})
        self.assertTrue(np.isfinite(np.asarray([r.features for r in records])).all())
        model,report=train_classifier(records)
        self.assertEqual(sum(v["samples"] for v in report["splits"].values()),len(records))
        result=model.classify(probe_waveform())
        self.assertIn(result["label"],model.classes)
        self.assertAlmostEqual(sum(result["class_scores"].values()),1.)
        self.assertTrue(result["probe_detected"])

    def test_model_schema_validation(self):
        model,_=train_classifier(synthetic(("awgn","multipath")))
        data=model.to_dict()
        with self.assertRaises(ValueError):
            ChannelClassifier.from_dict(dict(data,feature_names=["scenario_label"]))
        with self.assertRaises(ValueError):
            ChannelClassifier.from_dict(dict(data,scale=[0.]*39))
        with self.assertRaises(ValueError):
            model.predict_proba([1.,2.])
        with self.assertRaises(ValueError):
            model.predict_proba([float("nan")]*39)

    def test_report_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"channel"
            report=run_experiment(dest,config(),"source-commit",progress_every=0)
            self.assertEqual(report["rows"],config().group_count)
            self.assertEqual(report["dataset_sha256"],_sha256(dest/"observations.csv"))
            self.assertEqual(report["model_sha256"],_sha256(dest/"model.json"))
            with (dest/"observations.csv").open(newline="",encoding="utf-8") as f:
                reader=csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames),
                                 ("group_id","split","scenario_label","nominal_snr_db")+CLASSIFIER_FEATURES)
                rows=list(reader)
            self.assertEqual(len(rows),report["rows"])
            stored=json.loads((dest/"report.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["source_commit"],"source-commit")
            model=ChannelClassifier.from_dict(json.loads((dest/"model.json").read_text(encoding="utf-8")))
            self.assertIn(model.predict(observation_vector(rows[0])),model.classes)
            with self.assertRaises(FileExistsError):
                run_experiment(dest,config(),"source-commit",progress_every=0)


if __name__=="__main__":
    unittest.main()
