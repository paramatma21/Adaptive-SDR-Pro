from dataclasses import replace
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.cnn_iq import (
    ARCH, IQCNN, IQObservation, WINDOWS, iq_tensor, model_to_dict as cnn_to_dict, run_cnn)
from adaptive_sdr.intelligence.link_dataset import DatasetConfig
from adaptive_sdr.intelligence.recurrent_iq import (
    BLOCK, INPUT, HIDDEN, GATES, IQRecurrent, block_sequence, load_cnn_run,
    model_to_dict, model_from_dict, fit_recurrent, run_recurrent, _evaluate)


def manual(kind,domain="ofdm"):
    n=GATES[kind]*HIDDEN
    b=np.zeros(n)
    # All logistic gates are 1/2, candidate state tanh(1).
    b[2*HIDDEN]=1.
    w=np.zeros((2,2*HIDDEN))
    w[0,0]=1.
    w[1,HIDDEN]=1.
    return IQRecurrent(domain,("BPSK","QPSK"),kind,np.zeros((n,INPUT)),
                       np.zeros((n,HIDDEN)),b,np.zeros(n),w,np.zeros(2))


def synthetic(domain="ofdm"):
    n=WINDOWS[domain]
    rng=np.random.default_rng(42)
    return [IQObservation(f"{split}-{i}",split,label,25.,"awgn",
                          ((np.ones(n) if label=="BPSK" else 1j*np.ones(n))+
                           .01*(rng.normal(size=n)+1j*rng.normal(size=n))).astype(np.complex64))
            for split in ("train","validation","test") for i in range(8)
            for label in ("BPSK","QPSK")]


def fixture(path):
    path.mkdir()
    records=synthetic()
    x=np.stack([r.samples for r in records])
    np.savez_compressed(path/"iq_observations.npz",iq=x,acquired=np.ones(len(x),dtype=bool),
                        group_id=np.asarray([r.group_id for r in records]),
                        split=np.asarray([r.split for r in records]),label=np.asarray([r.label for r in records]),
                        nominal_snr_db=np.asarray([r.nominal_snr_db for r in records]),
                        scenario=np.asarray([r.scenario for r in records]),domain=np.asarray("ofdm"))
    weights,biases=[],[]
    channels=2
    for out,k in ARCH:
        weights.append(np.zeros((out,channels,k)))
        biases.append(np.zeros(out))
        channels=out
    cnn=IQCNN("ofdm",("BPSK","QPSK"),tuple(weights),tuple(biases),np.zeros((2,2*channels)),np.zeros(2))
    (path/"model.json").write_text(json.dumps(cnn_to_dict(cnn)),encoding="utf-8")
    report=dict(model_type="iq_cnn",source="simulation",source_commit="base",domain="ofdm",window=480,
                classes=list(cnn.classes),rows=len(records),config={"seed":42},
                dataset_sha256=_sha256(path/"iq_observations.npz"),model_sha256=_sha256(path/"model.json"),
                splits={s:dict(total=16,accepted=16) for s in ("train","validation","test")})
    (path/"report.json").write_text(json.dumps(report),encoding="utf-8")


class TestPortableRecurrent(unittest.TestCase):
    def test_sequence_order(self):
        x=np.stack((np.arange(480),np.arange(480)+1000)).astype(np.float32)[None]
        a=block_sequence(x,"ofdm")
        self.assertEqual(a.shape,(1,60,16))
        np.testing.assert_array_equal(a[0,0],np.r_[np.arange(8),np.arange(8)+1000])
        np.testing.assert_array_equal(a[0,1],np.r_[np.arange(8,16),np.arange(8,16)+1000])
        with self.assertRaises(ValueError):
            block_sequence(x,"single_carrier")

    def test_lstm_and_gru_exact_gates(self):
        for domain in WINDOWS:
            steps=WINDOWS[domain]//BLOCK
            x=iq_tensor(np.ones(WINDOWS[domain]),domain)[None]
            c=np.tanh(1.)*(1-.5**np.arange(1,steps+1))
            for kind in GATES:
                model=manual(kind,domain)
                h=.5*np.tanh(c) if kind=="lstm" else c
                np.testing.assert_allclose(model.logits(x),[[h.mean(),h.max()]],atol=1e-6)
                restored=model_from_dict(json.loads(json.dumps(model_to_dict(model))))
                self.assertEqual(model_to_dict(restored),model_to_dict(model))
                np.testing.assert_allclose(restored.predict_proba(x),model.predict_proba(x))
                self.assertAlmostEqual(sum(restored.classify(np.ones(WINDOWS[domain]),domain)["class_scores"].values()),1.)

    def test_invalid_parameters_and_domain(self):
        model=manual("gru")
        with self.assertRaises(ValueError):
            replace(model,weight_hh=np.zeros((1,1)))
        with self.assertRaises(ValueError):
            replace(model,bias_ih=np.full(3*HIDDEN,np.nan))
        with self.assertRaises(ValueError):
            model_from_dict(dict(model_to_dict(model),gate_order="zrn"))
        with self.assertRaises(ValueError):
            model.classify(np.ones(480),"single_carrier")

    def test_rejection_coverage(self):
        from adaptive_sdr.intelligence.cnn_iq import evaluate_cnn
        rows=[IQObservation("g","test","BPSK",10.,"awgn",None),
              IQObservation("g","test","QPSK",10.,"awgn",np.ones(480))]
        m,d=evaluate_cnn(manual("lstm"),rows)
        self.assertEqual(m["coverage"],.5)
        self.assertEqual(m["rejected"],1)
        self.assertIsNone(m["balanced_accuracy"])
        self.assertIsNone(d[0]["predicted"])

    def test_dataset_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"cnn"
            fixture(source)
            records,cnn,report=load_cnn_run(source,"ofdm")
            self.assertEqual(len(records),48)
            self.assertEqual(cnn.classes,("BPSK","QPSK"))
            with self.assertRaises(ValueError):
                load_cnn_run(source,"single_carrier")
            with (source/"iq_observations.npz").open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                load_cnn_run(source)

    def test_dataset_group_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"cnn"
            fixture(source)
            p=source/"iq_observations.npz"
            with np.load(p,allow_pickle=False) as f:
                a={k:f[k].copy() for k in f.files}
            a["split"][0]="test"
            np.savez_compressed(p,**a)
            report=json.loads((source/"report.json").read_text(encoding="utf-8"))
            report["dataset_sha256"]=_sha256(p)
            (source/"report.json").write_text(json.dumps(report),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"group leakage"):
                load_cnn_run(source)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch available in asdr-ai only")
class TestNativeRecurrent(unittest.TestCase):
    def test_native_parity_and_learning(self):
        for domain in WINDOWS:
            for kind in GATES:
                model,info=fit_recurrent(synthetic(domain),domain,kind,epochs=12,
                                         learning_rate=.003,device="cpu",groups_per_batch=4)
                self.assertEqual(info["training_groups"],8)
                self.assertLess(info["final_epoch_loss"],info["initial_epoch_loss"])
                m,_=_evaluate(model,synthetic(domain),kind)
                self.assertEqual(m["splits"]["test"]["accuracy"],1.)

    def test_holdout_not_used(self):
        rows=synthetic()
        altered=[replace(r,samples=r.samples*1j) if r.split!="train" else r for r in rows]
        for kind in GATES:
            a,_=fit_recurrent(rows,"ofdm",kind,epochs=2,device="cpu")
            b,_=fit_recurrent(altered,"ofdm",kind,epochs=2,device="cpu")
            self.assertEqual(model_to_dict(a),model_to_dict(b))

    def test_report_and_existing_cnn_comparison(self):
        config=DatasetConfig(snr_values=(15,35),scenarios=("awgn","cfo"),
                             modulations=("BPSK",),codings=("none",),payload_sizes=(32,),repeats=8)
        with tempfile.TemporaryDirectory() as tmp:
            source,dest=Path(tmp)/"cnn",Path(tmp)/"recurrent"
            prior=run_cnn(source,config,"ofdm",("BPSK","QPSK"),"base",
                          epochs=2,device="cpu",progress_every=0)
            report=run_recurrent(source,dest,"commit",epochs=2,device="cpu",expected_domain="ofdm")
            self.assertEqual(report["input_dataset_sha256"],prior["dataset_sha256"])
            self.assertEqual(report["input_cnn_sha256"],prior["model_sha256"])
            for kind in GATES:
                p=dest/(kind+"_model.json")
                self.assertEqual(report["models"][kind]["model_sha256"],_sha256(p))
                self.assertEqual(model_from_dict(json.loads(p.read_text(encoding="utf-8"))).kind,kind)
                for s in ("train","validation","test"):
                    m=report["models"][kind]["splits"][s]
                    self.assertEqual(m["total"],prior["splits"][s]["total"])
                    self.assertEqual(m["accepted"],prior["splits"][s]["accepted"])
            self.assertEqual(report["cnn_baseline"]["splits"],prior["splits"])
            with (dest/"decisions.csv").open(newline="",encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),3*report["rows"])
            with self.assertRaises(FileExistsError):
                run_recurrent(source,dest,"commit")


if __name__=="__main__":
    unittest.main()
