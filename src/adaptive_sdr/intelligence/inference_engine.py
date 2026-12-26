"""Phase 8.17 — resident CPU/CUDA inference and latency benchmarks.

Use the frozen Phase 8.16 selections; no retraining or hardware activation.
Classical models remain CPU-only. CUDA accelerates neural arithmetic while
observation normalization, support gates and calibrated decisions stay local.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import json
import math
import platform
from pathlib import Path
import subprocess
import tempfile
import threading
from time import perf_counter_ns

import numpy as np

from adaptive_sdr.intelligence.acm_learning import (
    CANDIDATE_FIELDS, candidate_vector, LearnedDecision)
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES, observation_vector
from adaptive_sdr.intelligence.threshold_acm import (
    DETECTED, SINR, ThresholdController, read_trials, validate_trials)
from adaptive_sdr.intelligence import ann_acm, rl_acm
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.cnn_iq import IQCNN, WINDOWS, STRIDE, iq_tensor, model_from_dict as cnn_from_dict
from adaptive_sdr.intelligence.recurrent_iq import (
    IQRecurrent, INPUT, HIDDEN, block_sequence, load_cnn_run, model_from_dict as rnn_from_dict)
from adaptive_sdr.intelligence.modulation_recognition import amr_features, amr_vector
from adaptive_sdr.intelligence.score_calibration import ScoreCalibrator
from adaptive_sdr.intelligence.model_comparison import (
    ACM_READERS, PortableAMRForest, CalibratedPredictor, load_acm_selection)

N_CHANNEL=len(CLASSIFIER_FEATURES)
PARITY_ATOL=2e-4
AMBIGUITY=2e-4
_PRECISION_LOCK=threading.RLock()


def _torch(device):
    if device not in ("cpu","cuda"):
        raise ValueError("invalid neural device")
    import torch
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference requested but unavailable")
    return torch


@contextmanager
def _full_precision(torch):
    # Restore global precision flags, and serialize their temporary changes.
    with _PRECISION_LOCK:
        previous=torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32=False
        try:
            with torch.inference_mode(),torch.backends.cudnn.flags(allow_tf32=False):
                yield
        finally:
            torch.backends.cuda.matmul.allow_tf32=previous


def _resident_tensor(torch,array,device):
    return torch.tensor(np.array(array,copy=True),dtype=torch.float32,device=device)


class TorchANN:
    """Resident dense parameters; original NumPy training support unchanged."""
    def __init__(self,model,device="cuda"):
        if not isinstance(model,ann_acm.PacketANN):
            raise ValueError("expected portable ANN model")
        self.torch,self.model,self.device=_torch(device),model,device
        self.layers=tuple((_resident_tensor(self.torch,l.weight,device),
                           _resident_tensor(self.torch,l.bias,device)) for l in model.layers)

    def predict_scores(self,x):
        torch=self.torch
        z=self.model.standardized(x)
        with _full_precision(torch):
            h=torch.as_tensor(z,device=self.device)
            for i,(w,b) in enumerate(self.layers):
                h=torch.nn.functional.linear(h,w,b)
                if i!=len(self.layers)-1:
                    h=torch.relu(h)
            margin=h[:,0].cpu().numpy().astype(float)
        if not np.isfinite(margin).all():
            raise ValueError("nonfinite ANN inference")
        return 1/(1+np.exp(-np.clip(margin,-700.,700.))),self.model.group_support(x)


class TorchIQ:
    """Native convolution/recurrent kernels, with cached numeric parameters."""
    def __init__(self,model,device="cuda"):
        self.torch,self.model,self.device=_torch(device),model,device
        torch=self.torch
        if isinstance(model,IQCNN):
            self.convs=tuple((_resident_tensor(torch,w,device),_resident_tensor(torch,b,device))
                             for w,b in zip(model.conv_weights,model.conv_biases))
            self.rnn=None
        elif isinstance(model,IQRecurrent):
            cls=torch.nn.LSTM if model.kind=="lstm" else torch.nn.GRU
            # Module initialization is not part of training or inference;
            # fork RNG to avoid disturbing caller state.
            with torch.random.fork_rng(devices=[]):
                self.rnn=cls(INPUT,HIDDEN,batch_first=True)
            with torch.no_grad():
                for dst,src in (("weight_ih_l0","weight_ih"),("weight_hh_l0","weight_hh"),
                                ("bias_ih_l0","bias_ih"),("bias_hh_l0","bias_hh")):
                    getattr(self.rnn,dst).copy_(_resident_tensor(torch,getattr(model,src),"cpu"))
            self.rnn=self.rnn.to(device).eval()
            self.rnn.requires_grad_(False)
            self.rnn.flatten_parameters()
        else:
            raise ValueError("expected portable CNN or RNN model")
        self.out_w=_resident_tensor(torch,model.output_weight,device)
        self.out_b=_resident_tensor(torch,model.output_bias,device)

    def predict_proba(self,x):
        torch=self.torch
        a=np.asarray(x,dtype=np.float32)
        if a.ndim!=3 or a.shape[1:]!=(2,WINDOWS[self.model.domain]) or not np.isfinite(a).all():
            raise ValueError("invalid IQ tensor")
        if not len(a):
            return np.empty((0,len(self.model.classes)),dtype=float)
        features=[]
        # Bound intermediate allocation on the RTX 3050.
        with _full_precision(torch):
            for i in range(0,len(a),64):
                raw=a[i:i+64]
                if self.rnn is None:
                    z=torch.as_tensor(raw,device=self.device)
                    for w,b in self.convs:
                        z=torch.relu(torch.nn.functional.conv1d(z,w,b,stride=STRIDE))
                    pooled=torch.cat((z.mean(dim=2),z.amax(dim=2)),dim=1)
                else:
                    seq=torch.as_tensor(block_sequence(raw,self.model.domain),device=self.device)
                    z,_=self.rnn(seq)
                    pooled=torch.cat((z.mean(dim=1),z.amax(dim=1)),dim=1)
                features.append(torch.nn.functional.linear(pooled,self.out_w,self.out_b).cpu().numpy())
        logits=np.concatenate(features).astype(float)
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite IQ neural inference")
        p=np.exp(logits-logits.max(axis=1,keepdims=True))
        return p/p.sum(axis=1,keepdims=True)


class ACMInference:
    """Load controller once; precompute profile tails and batch by context."""
    def __init__(self,bundle,variant=None,device="cpu"):
        self.variant=bundle["selection"]["selected"] if variant is None else variant
        self.controller=load_acm_selection(bundle,self.variant)
        self.device=device
        self.calls=0
        self.reference_fallbacks=0
        self.threshold=isinstance(self.controller,ThresholdController)
        self.bandit=isinstance(self.controller,rl_acm.BanditACMController)
        self.contexts={}
        if device not in ("cpu","cuda"):
            raise ValueError("invalid ACM device")
        if self.threshold:
            if device!="cpu":
                raise ValueError("threshold controller is CPU-only")
            return
        c=self.controller
        self.predictor=c.predictor
        base=self.predictor.base if isinstance(self.predictor,CalibratedPredictor) else self.predictor
        self.neural=isinstance(base,ann_acm.PacketANN)
        if device=="cuda":
            if not self.neural:
                raise ValueError("CUDA ACM supports ANN only")
            native=TorchANN(base,device)
            self.predictor=(CalibratedPredictor(native,self.predictor.calibrator,c.min_groups)
                            if isinstance(self.predictor,CalibratedPredictor) else native)
        for p in c.profiles:
            self.contexts.setdefault(p.context,[]).append(p)
        self.contexts={k:(tuple(v),np.stack([candidate_vector(np.zeros(N_CHANNEL),p)[N_CHANNEL:] for p in v]))
                       for k,v in self.contexts.items()}

    def select_features(self,features,payload_bytes,sample_rate=4e6):
        return self.select(observation_vector(features),payload_bytes,sample_rate)

    def select(self,observation,payload_bytes,sample_rate=4e6):
        return self.select_batch([(observation,payload_bytes,sample_rate)])[0]

    def _reference(self,x,payload,rate):
        return (self.controller.select(float(x[SINR]),payload,rate,bool(x[DETECTED]))
                if self.threshold else self.controller.select(x,payload,rate))

    def select_batch(self,requests):
        requests=list(requests)
        output=[None]*len(requests)
        groups=defaultdict(list)
        c=self.controller
        for i,(observation,payload,rate) in enumerate(requests):
            x=np.asarray(observation,dtype=float)
            if x.shape!=(N_CHANNEL,) or not np.isfinite(x).all() or x[DETECTED] not in (0.,1.):
                raise ValueError("invalid receiver observation")
            if type(payload) is not int or not 1<=payload<=1048576 or not math.isfinite(rate) or rate<=0:
                raise ValueError("invalid transmission context")
            if self.threshold:
                output[i]=self._reference(x,payload,rate)
                continue
            bounds=c.quality_ranges.get((payload,rate))
            if x[DETECTED]==1. and bounds is not None and bounds[0]<=x[SINR]<bounds[1]:
                groups[(payload,rate)].append((i,x))
        for context,entries in groups.items():
            profiles,tail=self.contexts[context]
            k=len(profiles)
            rates=np.asarray([p.offered_bps for p in profiles])
            for start in range(0,len(entries),32):
                batch=entries[start:start+32]
                obs=np.stack([x for _,x in batch])
                matrix=np.concatenate((np.repeat(obs,k,axis=0),np.tile(tail,(len(batch),1))),axis=1)
                if self.bandit:
                    p,n,q=self.predictor.scores(matrix)
                    q=np.asarray(q).reshape(len(batch),k)
                else:
                    p,n=self.predictor.predict_scores(matrix)
                p=np.asarray(p,dtype=float).reshape(len(batch),k)
                n=np.asarray(n).reshape(p.shape)
                if (not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isfinite(n).all()
                        or np.any(n<0) or np.any(n!=np.floor(n)) or (self.bandit and not np.isfinite(q).all())):
                    raise ValueError("invalid inferred scores")
                self.calls+=1
                for j,(i,x) in enumerate(batch):
                    feasible=(p[j]>=c.target_success)&(n[j]>=c.min_groups)
                    if self.bandit:
                        feasible &= q[j]>0
                    ids=np.flatnonzero(feasible)
                    # Near cutoffs or ties, recompute ANN selection using the
                    # original single-observation CPU path for stable decisions.
                    if self.neural:
                        near=np.any((n[j]>=c.min_groups)&(abs(p[j]-c.target_success)<=AMBIGUITY))
                        goodput=np.sort(p[j,ids]*rates[ids])
                        tie=len(goodput)>1 and goodput[-1]-goodput[-2]<=AMBIGUITY*max(rates)
                        if near or tie:
                            output[i]=self._reference(x,*context)
                            self.reference_fallbacks+=1
                            continue
                    if self.bandit:
                        decisions=[rl_acm.BanditDecision(profiles[a],float(p[j,a]),int(n[j,a]),float(q[j,a])) for a in ids]
                        output[i]=max(decisions,key=lambda d:(d.q_value,d.expected_goodput_bps,d.probability,
                                                               d.support_groups,d.profile.key),default=None)
                    else:
                        decisions=[LearnedDecision(profiles[a],float(p[j,a]),int(n[j,a])) for a in ids]
                        output[i]=max(decisions,key=lambda d:(d.expected_goodput_bps,d.probability,
                                                               d.support_groups,d.profile.key),default=None)
        return output


class AMRInference:
    """Resident selected AMR model; no parsing or module construction per window."""
    def __init__(self,bundle,device="cpu"):
        if bundle.get("schema_version")!=1 or bundle.get("model_type")!="amr_selection":
            raise ValueError("AMR selection schema mismatch")
        self.kind,self.domain=bundle.get("selected"),bundle.get("domain")
        if self.domain not in WINDOWS or self.kind is None:
            raise ValueError("no validation-eligible AMR model/domain")
        data=bundle["model"]
        if self.kind=="extra_trees":
            self.model=PortableAMRForest.from_dict(data)
        elif self.kind=="cnn":
            self.model=cnn_from_dict(data)
        elif self.kind in ("lstm","gru"):
            self.model=rnn_from_dict(data)
            if self.model.kind!=self.kind:
                raise ValueError("recurrent model kind mismatch")
        else:
            raise ValueError("unknown AMR model")
        if self.model.domain!=self.domain or list(self.model.classes)!=bundle["classes"]:
            raise ValueError("AMR model domain/class mismatch")
        self.calibrator=ScoreCalibrator(**bundle["calibrator"])
        if self.calibrator.kind!="multiclass" or device not in ("cpu","cuda"):
            raise ValueError("invalid AMR calibration or device")
        self.device=device
        if device=="cuda" and self.kind=="extra_trees":
            raise ValueError("Extra Trees is CPU-only")
        self.native=TorchIQ(self.model,device) if device=="cuda" else None
        self.reference_fallbacks=0

    def classify(self,samples,domain):
        return self.classify_batch([samples],domain)[0]

    def classify_batch(self,windows,domain):
        if domain!=self.domain:
            raise ValueError("AMR observation domain mismatch")
        windows=list(windows)
        ids=[i for i,w in enumerate(windows) if w is not None]
        result=[None]*len(windows)
        if not ids:
            return result
        # Normalize/validate every acquired IQ window, including Extra Trees.
        normalized=np.stack([iq_tensor(windows[i],domain) for i in ids])
        if self.kind=="extra_trees":
            x=np.stack([amr_vector(amr_features(windows[i])) for i in ids])
            probabilities=self.model.predict_proba(x)
        elif self.native is not None:
            probabilities=self.native.predict_proba(normalized)
        else:
            probabilities=self.model.predict_proba(normalized)
        scores=self.calibrator.transform(probabilities)
        if self.kind!="extra_trees" and (self.native is not None or len(ids)>1):
            top=np.sort(scores,axis=1)
            near=np.flatnonzero(top[:,-1]-top[:,-2]<=AMBIGUITY)
            if len(near):
                scores[near]=self.calibrator.transform(np.concatenate([self.model.predict_proba(normalized[i:i+1]) for i in near]))
                self.reference_fallbacks+=len(near)
        for i,p in zip(ids,scores):
            j=int(np.argmax(p))
            result[i]=dict(label=self.model.classes[j],score=float(p[j]),
                           class_scores={c:float(v) for c,v in zip(self.model.classes,p)})
        return result


def _assert_decisions(a,b):
    if len(a)!=len(b):
        raise AssertionError("ACM result length mismatch")
    for x,y in zip(a,b):
        if x is None or y is None:
            if x is not None or y is not None:
                raise AssertionError("ACM outage parity mismatch")
            continue
        if x.profile!=y.profile:
            raise AssertionError("ACM selected profile parity mismatch")
        if getattr(x,"support_groups",getattr(x,"samples",None))!=getattr(y,"support_groups",getattr(y,"samples",None)):
            raise AssertionError("ACM support mismatch")
        np.testing.assert_allclose(x.probability,y.probability,atol=PARITY_ATOL,rtol=PARITY_ATOL)
        if hasattr(x,"q_value"):
            np.testing.assert_allclose(x.q_value,y.q_value,atol=PARITY_ATOL,rtol=PARITY_ATOL)


def _assert_amr(a,b):
    if len(a)!=len(b):
        raise AssertionError("AMR result length mismatch")
    for x,y in zip(a,b):
        if x is None or y is None:
            if x is not None or y is not None:
                raise AssertionError("AMR acquisition parity mismatch")
            continue
        if x["label"]!=y["label"] or x["class_scores"].keys()!=y["class_scores"].keys():
            raise AssertionError("AMR class parity mismatch")
        np.testing.assert_allclose(list(x["class_scores"].values()),list(y["class_scores"].values()),
                                   atol=PARITY_ATOL,rtol=PARITY_ATOL)


def measure(fn,items,batch_size,repetitions=10,warmup=2,sync=None):
    """Wall-clock latency including input preparation, transfers and decisions."""
    if not items or type(batch_size) is not int or batch_size<1 or type(repetitions) is not int or repetitions<1:
        raise ValueError("invalid benchmark data or iterations")
    if type(warmup) is not int or warmup<0:
        raise ValueError("invalid warmup")
    durations=[]
    for r in range(warmup+repetitions):
        batch=[items[(r*batch_size+i)%len(items)] for i in range(batch_size)]
        if sync:
            sync()
        begin=perf_counter_ns()
        out=fn(batch)
        if sync:
            sync()
        elapsed=max(1,perf_counter_ns()-begin)/1e6
        if len(out)!=len(batch):
            raise ValueError("benchmark result length mismatch")
        if r>=warmup:
            durations.append(elapsed)
    ms=np.asarray(durations)
    return dict(batch_size=batch_size,repetitions=repetitions,warmup=warmup,
                median_batch_ms=float(np.median(ms)),p95_batch_ms=float(np.percentile(ms,95)),
                mean_batch_ms=float(np.mean(ms)),items_per_second=float(batch_size*repetitions/(ms.sum()/1e3)))


def _verified(path,digest):
    if not isinstance(digest,str) or _sha256(path)!=digest:
        raise ValueError(f"inference artifact hash mismatch: {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _child(root,name):
    if not isinstance(name,str) or Path(name).name!=name or name in (".",".."):
        raise ValueError("invalid prior run name")
    return Path(root)/name


def _neural_bundle(domain,kind,data,calibrator,classes):
    return dict(schema_version=1,model_type="amr_selection",domain=domain,selected=kind,
                classes=list(classes),model=data,calibrator=calibrator)


def run_benchmark(input_csv,comparison_dir,runs_root,output_dir,source_commit,
                  device="auto",batch_size=32,repetitions=10):
    from threadpoolctl import threadpool_limits
    if device not in ("auto","cpu","cuda") or type(batch_size) is not int or not 1<=batch_size<=128:
        raise ValueError("invalid benchmark device or batch size")
    if type(repetitions) is not int or repetitions<1:
        raise ValueError("invalid repetitions")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    dest=Path(output_dir)
    if dest.exists():
        raise FileExistsError("inference output already exists")
    torch=None
    if device!="cpu":
        try:
            torch=_torch("cuda")
        except (ImportError,RuntimeError):
            if device=="cuda":
                raise
    use_cuda=torch is not None
    comparison=Path(comparison_dir)
    prior=json.loads((comparison/"report.json").read_text(encoding="utf-8"))
    if (prior.get("model_type")!="ai_model_comparison" or prior.get("input_sha256")!=_sha256(input_csv)):
        raise ValueError("comparison dataset provenance mismatch")
    bundle=_verified(comparison/"acm_bundle.json",prior["acm_bundle_sha256"])
    if bundle["selection"]!=prior["acm"]["selection"]:
        raise ValueError("ACM selection report mismatch")
    trials=read_trials(input_csv)
    requests=[(rows[0].features,rows[0].profile.payload_bytes,rows[0].profile.sample_rate)
              for rows in validate_trials(trials).values() if rows[0].split=="test"]
    if not requests:
        raise ValueError("no held-out ACM observations")
    cases=[]
    sizes=tuple(dict.fromkeys((1,batch_size)))
    selected_acm=bundle["selection"]["selected"]
    variants=["threshold"]+[name+":"+mode for name in ACM_READERS for mode in ("raw","calibrated")]
    # Fixed held-out inputs. No CPU/GPU timings feed the model selection.
    with threadpool_limits(limits=1,user_api="blas"):
        for variant in variants:
            print(f"Benchmark ACM: {variant}",flush=True)
            cpu=ACMInference(bundle,variant,"cpu")
            baseline=[cpu._reference(np.asarray(x),p,r) for x,p,r in requests]
            _assert_decisions(baseline,cpu.select_batch(requests))
            engines=[cpu]
            if use_cuda and variant.startswith("ann:"):
                gpu=ACMInference(bundle,variant,"cuda")
                _assert_decisions(baseline,gpu.select_batch(requests))
                if gpu.calls==0:
                    raise ValueError("no supported acquired ANN test observations for CUDA parity")
                # Check actual candidate probabilities before any ambiguity
                # fallback, not merely the final selected action.
                for x,payload,rate in requests:
                    bounds=cpu.controller.quality_ranges.get((payload,rate))
                    if x[DETECTED]!=1. or bounds is None or not bounds[0]<=x[SINR]<bounds[1]:
                        continue
                    matrix=np.stack([candidate_vector(x,p) for p in cpu.contexts[(payload,rate)][0]])
                    ref,ns=cpu.predictor.predict_scores(matrix)
                    pred,ng=gpu.predictor.predict_scores(matrix)
                    np.testing.assert_allclose(pred,ref,atol=PARITY_ATOL,rtol=PARITY_ATOL)
                    np.testing.assert_array_equal(ng,ns)
                engines.append(gpu)
            for engine in engines:
                for size in sizes:
                    before=engine.reference_fallbacks
                    m=measure(engine.select_batch,requests,size,repetitions,
                              sync=torch.cuda.synchronize if engine.device=="cuda" else None)
                    cases.append(dict(task="acm",domain="link",model=variant,device=engine.device,
                                      selected=variant==selected_acm,parity="pass",
                                      reference_fallbacks=engine.reference_fallbacks-before,**m))
        for domain in WINDOWS:
            info=prior["amr"][domain]
            selected=_verified(comparison/("amr_"+domain+"_selection.json"),prior["amr_selection_sha256"][domain])
            if selected["selected"]!=info["selected"] or selected["domain"]!=domain:
                raise ValueError("AMR selection report mismatch")
            cnn_dir=_child(runs_root,info["source_cnn_run"])
            rnn_dir=_child(runs_root,info["source_recurrent_run"])
            records,cnn,cnn_report=load_cnn_run(cnn_dir,domain)
            if cnn_report["dataset_sha256"]!=info["dataset_sha256"] or cnn_report["model_sha256"]!=info["model_hashes"]["cnn"]:
                raise ValueError("AMR IQ provenance mismatch")
            # Fixed acquired test windows; acquisition failures measured separately.
            windows=[r.samples for r in records if r.split=="test" and r.samples is not None][:128]
            if not windows:
                raise ValueError(f"no acquired test windows for {domain}")
            model_bundles={}
            if selected["selected"]=="extra_trees":
                model_bundles["extra_trees"]=selected
            for kind in ("cnn","lstm","gru"):
                path=cnn_dir/"model.json" if kind=="cnn" else rnn_dir/(kind+"_model.json")
                data=_verified(path,info["model_hashes"][kind])
                model_bundles[kind]=_neural_bundle(domain,kind,data,info["calibration"][kind]["parameters"],cnn.classes)
            if selected["selected"] in ("cnn","lstm","gru") and selected!=model_bundles[selected["selected"]]:
                raise ValueError("selected neural bundle mismatch")
            for kind,b in model_bundles.items():
                print(f"Benchmark AMR: {domain} {kind}",flush=True)
                cpu=AMRInference(b,"cpu")
                baseline=cpu.classify_batch(windows,domain)
                _assert_amr(baseline,[cpu.classify(w,domain) for w in windows])
                if cpu.classify(None,domain) is not None:
                    raise AssertionError("AMR unavailable IQ was not rejected")
                engines=[cpu]
                if use_cuda and kind!="extra_trees":
                    gpu=AMRInference(b,"cuda")
                    _assert_amr(baseline,gpu.classify_batch(windows,domain))
                    # Native probabilities must agree even if ambiguous
                    # labels were ultimately resolved using the CPU.
                    normalized=np.stack([iq_tensor(w,domain) for w in windows])
                    np.testing.assert_allclose(gpu.native.predict_proba(normalized),
                                               cpu.model.predict_proba(normalized),
                                               atol=PARITY_ATOL,rtol=PARITY_ATOL)
                    engines.append(gpu)
                for engine in engines:
                    fn=lambda items:engine.classify_batch(items,domain)
                    for size in sizes:
                        before=engine.reference_fallbacks
                        m=measure(fn,windows,size,repetitions,
                                  sync=torch.cuda.synchronize if engine.device=="cuda" else None)
                        cases.append(dict(task="amr",domain=domain,model=kind,device=engine.device,
                                          selected=kind==selected["selected"],parity="pass",
                                          reference_fallbacks=engine.reference_fallbacks-before,**m))
    report=dict(model_type="ai_inference_benchmark",source="simulation",source_commit=source_commit,
                input_sha256=prior["input_sha256"],comparison_report_sha256=_sha256(comparison/"report.json"),
                acm_bundle_sha256=prior["acm_bundle_sha256"],amr_selection_sha256=prior["amr_selection_sha256"],
                selected_acm=selected_acm,selected_amr={d:prior["amr"][d]["selected"] for d in WINDOWS},
                cpu=platform.processor() or platform.machine(),numpy=np.__version__,blas_threads=1,
                requested_device=device,cuda_tested=use_cuda,torch=str(torch.__version__) if use_cuda else None,
                gpu=torch.cuda.get_device_name(0) if use_cuda else None,
                cuda=torch.version.cuda if use_cuda else None,
                parity_atol=PARITY_ATOL,source_split="test",cases=cases)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        fields=("task","domain","model","device","selected","parity","batch_size","repetitions","warmup",
                "median_batch_ms","p95_batch_ms","mean_batch_ms","items_per_second","reference_fallbacks")
        with (stage/"inference_benchmarks.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(cases)
        report["benchmarks_sha256"]=_sha256(stage/"inference_benchmarks.csv")
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("inference output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--comparison",required=True,type=Path)
    p.add_argument("--runs-root",default=Path("results/runs"),type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--repetitions",type=int,default=10)
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before inference benchmark")
    r=run_benchmark(args.input,args.comparison,args.runs_root,args.output,commit,
                    args.device,args.batch_size,args.repetitions)
    print(json.dumps(dict(selected_acm=r["selected_acm"],selected_amr=r["selected_amr"],
                          cuda_tested=r["cuda_tested"],gpu=r["gpu"],benchmark_cases=len(r["cases"]),
                          selected_cases=[m for m in r["cases"] if m["selected"]]),indent=2))


if __name__=="__main__":
    main()
