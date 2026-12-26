import importlib.util
import unittest

import numpy as np

from adaptive_sdr.intelligence.inference_engine import (
    ACMInference,AMRInference,TorchANN,TorchIQ,measure,_assert_decisions,_assert_amr)
from adaptive_sdr.intelligence.acm_learning import CANDIDATE_FIELDS,candidate_vector
from adaptive_sdr.intelligence.ann_acm import DenseLayer,PacketANN,SupportBank
from adaptive_sdr.intelligence.cnn_iq import ARCH,IQCNN,WINDOWS,iq_tensor,model_to_dict as cnn_dict
from adaptive_sdr.intelligence.recurrent_iq import INPUT,HIDDEN,GATES,IQRecurrent,model_to_dict as rnn_dict
from adaptive_sdr.intelligence.model_comparison import compare_acm,PortableAMRForest,classify_selected_amr
from test_model_comparison import trials,acm_artifacts,vector,P1,P2


def cnn(domain):
    rng=np.random.default_rng(42)
    weights=[];biases=[];channels=2
    for out,k in ARCH:
        weights.append(rng.normal(0,.1,(out,channels,k)))
        biases.append(rng.normal(0,.1,out))
        channels=out
    return IQCNN(domain,("BPSK","QPSK"),tuple(weights),tuple(biases),
                 rng.normal(0,.1,(2,2*channels)),rng.normal(0,.1,2))


def rnn(domain,kind):
    rng=np.random.default_rng(42)
    n=GATES[kind]*HIDDEN
    return IQRecurrent(domain,("BPSK","QPSK"),kind,rng.normal(0,.1,(n,INPUT)),
                       rng.normal(0,.1,(n,HIDDEN)),rng.normal(0,.1,n),rng.normal(0,.1,n),
                       rng.normal(0,.1,(2,2*HIDDEN)),rng.normal(0,.1,2))


def amr_bundle(domain,kind):
    if kind=="extra_trees":
        tree=dict(left=[-1],right=[-1],feature=[-2],threshold=[-2.],probabilities=[[.25,.75]])
        data=PortableAMRForest(domain,("BPSK","QPSK"),[tree]).to_dict()
    elif kind=="cnn":
        data=cnn_dict(cnn(domain))
    else:
        data=rnn_dict(rnn(domain,kind))
    return dict(schema_version=1,model_type="amr_selection",selected=kind,domain=domain,
                model=data,classes=["BPSK","QPSK"],calibrator=dict(kind="multiclass",temperature=1.5,bias=0.))


def windows(domain,count=4):
    rng=np.random.default_rng(7)
    return [rng.normal(size=WINDOWS[domain])+1j*rng.normal(size=WINDOWS[domain]) for _ in range(count)]


class TestPortableInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=trials()
        cls.report,cls.bundle=compare_acm(rows,acm_artifacts(rows))

    def test_all_acm_variants_batch_parity(self):
        requests=[(vector(s),32,4e6) for s in (0,10,20,30)]
        requests.extend([(vector(20),64,4e6),(tuple([0.]*len(vector(0))),32,4e6)])
        for variant in self.report["test"]:
            engine=ACMInference(self.bundle,variant)
            reference=[engine._reference(np.asarray(x),p,r) for x,p,r in requests]
            _assert_decisions(reference,engine.select_batch(requests))
            self.assertIsNone(engine.select_batch(requests)[-1])

    def test_selected_and_invalid_requests(self):
        m=ACMInference(self.bundle)
        self.assertEqual(m.variant,self.bundle["selection"]["selected"])
        with self.assertRaises(ValueError):
            m.select(np.zeros(1),32)
        with self.assertRaises(ValueError):
            m.select(vector(20),-1)
        with self.assertRaises(ValueError):
            ACMInference(self.bundle,"threshold","cuda")

    def test_amr_cached_and_rejects(self):
        for domain in WINDOWS:
            for kind in ("extra_trees","cnn","lstm","gru"):
                b=amr_bundle(domain,kind)
                engine=AMRInference(b)
                data=windows(domain,2)
                baseline=[classify_selected_amr(b,x,domain) for x in data]
                _assert_amr(baseline+[None],engine.classify_batch(data+[None],domain))
                self.assertIsNone(engine.classify(None,domain))
                with self.assertRaises(ValueError):
                    engine.classify(np.zeros(WINDOWS[domain]),domain)
                with self.assertRaises(ValueError):
                    engine.classify(data[0],"bad_domain")

    def test_null_selection(self):
        b=dict(self.bundle,selection=dict(selected=None))
        with self.assertRaises(ValueError):
            ACMInference(b)
        with self.assertRaises(ValueError):
            AMRInference(dict(amr_bundle("ofdm","cnn"),selected=None))

    def test_benchmark_measurement(self):
        sync=[]
        m=measure(lambda xs:xs,[1,2,3],4,repetitions=3,warmup=2,sync=lambda:sync.append(1))
        self.assertEqual(len(sync),10)
        self.assertEqual(m["batch_size"],4)
        self.assertGreater(m["items_per_second"],0)
        self.assertGreaterEqual(m["p95_batch_ms"],m["median_batch_ms"])
        with self.assertRaises(ValueError):
            measure(lambda xs:xs,[],1)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch available in asdr-ai only")
class TestNativeInference(unittest.TestCase):
    def test_ann_native_cpu_and_optional_cuda(self):
        import torch
        rng=np.random.default_rng(10)
        n=len(CANDIDATE_FIELDS)
        model=PacketANN(np.zeros(n),np.ones(n),(DenseLayer(rng.normal(0,.1,(8,n)),np.zeros(8)),
                       DenseLayer(rng.normal(0,.1,(1,8)),[.1])),
                       (SupportBank(32,4e6,np.asarray([vector(20)]*3)),))
        x=np.stack([candidate_vector(vector(s),p) for s in (0,10,20) for p in (P1,P2)])
        # Scale context parameters as trained models do, so logits are well-conditioned.
        scale=np.ones(n)
        for k in ("sample_rate","offered_bps","tx_samples"):
            scale[CANDIDATE_FIELDS.index(k)]=1e6
        model=PacketANN(model.mean,scale,model.layers,model.banks)
        p,s=model.predict_scores(x)
        for device in ("cpu","cuda") if torch.cuda.is_available() else ("cpu",):
            a,b=TorchANN(model,device).predict_scores(x)
            np.testing.assert_allclose(a,p,atol=2e-5,rtol=2e-5)
            np.testing.assert_array_equal(b,s)

    def test_cnn_native_cpu_and_optional_cuda(self):
        import torch
        for d in WINDOWS:
            model=cnn(d)
            x=np.stack([iq_tensor(w,d) for w in windows(d,3)])
            for device in ("cpu","cuda") if torch.cuda.is_available() else ("cpu",):
                np.testing.assert_allclose(model.predict_proba(x),TorchIQ(model,device).predict_proba(x),
                                           atol=2e-5,rtol=2e-5)

    def test_rnn_native_cpu_and_optional_cuda(self):
        import torch
        threads=torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for d in WINDOWS:
                for kind in GATES:
                    model=rnn(d,kind)
                    x=np.stack([iq_tensor(w,d) for w in windows(d,3)])
                    for device in ("cpu","cuda") if torch.cuda.is_available() else ("cpu",):
                        np.testing.assert_allclose(model.predict_proba(x),TorchIQ(model,device).predict_proba(x),
                                                   atol=2e-5,rtol=2e-5)
        finally:
            torch.set_num_threads(threads)


if __name__=="__main__":
    unittest.main()
