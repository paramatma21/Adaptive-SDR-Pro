from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.cnn_iq import (
    ARCH, IQCNN, IQObservation, WINDOWS, iq_tensor, validate_records,
    generate_iq, fit_cnn, model_to_dict, model_from_dict, evaluate_cnn, run_cnn)
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.link_dataset import DatasetConfig


def manual(domain="ofdm"):
    weights,biases=[],[]
    channels=2
    for out,k in ARCH:
        w=np.zeros((out,channels,k))
        w[0,0,0]=1.
        weights.append(w)
        biases.append(np.zeros(out))
        channels=out
    w=np.zeros((2,2*channels))
    w[0,0]=1.
    w[1,0]=-1.
    return IQCNN(domain,("BPSK","QPSK"),tuple(weights),tuple(biases),w,[0,0])


def synthetic(domain="ofdm"):
    n=WINDOWS[domain]
    rng=np.random.default_rng(42)
    return [IQObservation(f"{split}-{i}",split,label,25.,"awgn",
                          ((np.ones(n) if label=="BPSK" else 1j*np.ones(n))
                           + .01*(rng.normal(size=n)+1j*rng.normal(size=n))).astype(np.complex64))
            for split in ("train","validation","test") for i in range(8)
            for label in ("BPSK","QPSK")]


class TestPortableCNN(unittest.TestCase):
    def test_normalization_and_domain(self):
        x=np.full(480,3+4j)
        z=iq_tensor(x,"ofdm")
        np.testing.assert_allclose(z,np.stack((np.full(480,.6),np.full(480,.8))))
        np.testing.assert_allclose(z,iq_tensor(x*20,"ofdm"))
        for bad in (np.zeros(480),np.ones(1024),np.full(480,np.nan)):
            with self.assertRaises(ValueError):
                iq_tensor(bad,"ofdm")

    def test_numpy_convolution_and_json(self):
        m=manual()
        x=np.ones(480,dtype=complex)
        tensor=iq_tensor(x,"ofdm")[None]
        np.testing.assert_allclose(m.logits(tensor),[[1.,-1.]])
        restored=model_from_dict(json.loads(json.dumps(model_to_dict(m))))
        self.assertEqual(model_to_dict(restored),model_to_dict(m))
        np.testing.assert_allclose(restored.predict_proba(tensor),[[.88079708,.11920292]])
        self.assertEqual(restored.classify(x,"ofdm")["label"],"BPSK")
        with self.assertRaises(ValueError):
            restored.classify(x,"single_carrier")

    def test_invalid_architecture(self):
        m=manual()
        with self.assertRaises(ValueError):
            replace(m,output_weight=np.zeros((3,96)))
        with self.assertRaises(ValueError):
            replace(m,classes=("QPSK","BPSK"))
        with self.assertRaises(ValueError):
            model_from_dict(dict(model_to_dict(m),stride=4))
        with self.assertRaises(ValueError):
            m.logits(np.zeros((1,2,1024)))

    def test_group_leakage_and_coverage(self):
        rows=synthetic()
        self.assertEqual(validate_records(rows,"ofdm")[1],("BPSK","QPSK"))
        with self.assertRaises(ValueError):
            validate_records(rows+[rows[0]],"ofdm")
        with self.assertRaises(ValueError):
            validate_records([replace(rows[0],split="test")]+rows[1:],"ofdm")
        with self.assertRaises(ValueError):
            validate_records(rows[1:],"ofdm")

    def test_rejects_in_end_to_end(self):
        rows=[IQObservation("g","test","BPSK",10.,"awgn",np.ones(480)),
              IQObservation("g","test","QPSK",10.,"awgn",None)]
        metrics,decisions=evaluate_cnn(manual(),rows)
        self.assertEqual(metrics["accepted"],1)
        self.assertEqual(metrics["accuracy"],1.)
        self.assertEqual(metrics["end_to_end_correct"],.5)
        self.assertIsNone(metrics["balanced_accuracy"])
        self.assertIsNone(decisions[1]["predicted"])

    def test_both_simulation_domains(self):
        config=DatasetConfig(snr_values=(25,),scenarios=("awgn",),
                             modulations=("BPSK",),codings=("none",),repeats=2)
        for domain in WINDOWS:
            a=list(generate_iq(config,domain,("BPSK","QPSK")))
            b=list(generate_iq(config,domain,("BPSK","QPSK")))
            self.assertEqual(len(a),4)
            for r,s in zip(a,b):
                self.assertEqual(r.group_id,s.group_id)
                if r.samples is not None:
                    self.assertEqual(r.samples.shape,(WINDOWS[domain],))
                    np.testing.assert_array_equal(r.samples,s.samples)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch available in asdr-ai only")
class TestNativeCNN(unittest.TestCase):
    def test_native_parity_and_learning(self):
        for domain in WINDOWS:
            model,info=fit_cnn(synthetic(domain),domain,epochs=20,learning_rate=.003,device="cpu",groups_per_batch=4)
            self.assertEqual(info["training_groups"],8)
            self.assertLess(info["final_epoch_loss"],info["initial_epoch_loss"])
            m,_=evaluate_cnn(model,[r for r in synthetic(domain) if r.split=="test"])
            self.assertEqual(m["accuracy"],1.)

    def test_holdout_not_used(self):
        rows=synthetic()
        a,_=fit_cnn(rows,"ofdm",epochs=2,device="cpu")
        b,_=fit_cnn([replace(r,samples=r.samples*1j) if r.split!="train" else r for r in rows],
                    "ofdm",epochs=2,device="cpu")
        self.assertEqual(model_to_dict(a),model_to_dict(b))

    def test_report_and_dataset(self):
        config=DatasetConfig(snr_values=(15,35),scenarios=("awgn","cfo"),
                             modulations=("BPSK",),codings=("none",),payload_sizes=(32,),repeats=8)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"cnn"
            r=run_cnn(dest,config,"ofdm",("BPSK","QPSK"),"test",
                      epochs=2,device="cpu",progress_every=0)
            self.assertEqual(r["rows"],config.group_count*2)
            self.assertEqual(r["model_sha256"],_sha256(dest/"model.json"))
            self.assertEqual(r["dataset_sha256"],_sha256(dest/"iq_observations.npz"))
            model_from_dict(json.loads((dest/"model.json").read_text(encoding="utf-8")))
            with np.load(dest/"iq_observations.npz",allow_pickle=False) as d:
                self.assertEqual(d["iq"].shape,(r["rows"],480))
                self.assertEqual(d["acquired"].dtype,np.bool_)
                self.assertEqual(len(set(d["group_id"])),config.group_count)
            for s in ("train","validation","test"):
                self.assertEqual(r["splits"][s]["total"],r["extra_trees_baseline"]["splits"][s]["total"])
                self.assertEqual(r["splits"][s]["accepted"],r["extra_trees_baseline"]["splits"][s]["accepted"])
            with self.assertRaises(FileExistsError):
                run_cnn(dest,config,"ofdm",("BPSK","QPSK"),"test")


if __name__=="__main__":
    unittest.main()
