"""Phase 8.14 — LSTM and GRU modulation recognition on the saved CNN IQ dataset.

Train in PyTorch; portable NumPy gates reproduce the native recurrent models.
Models are separate for raw single-carrier IQ and equalized OFDM symbols.
"""
import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.cnn_iq import (
    WINDOWS, MODES, IQObservation, iq_tensor, validate_records,
    model_from_dict as cnn_from_dict, evaluate_cnn)
from adaptive_sdr.intelligence.modulation_recognition import (
    SPLITS, AMRObservation, amr_features, amr_vector, train_amr)

BLOCK = 8
INPUT = 2 * BLOCK
HIDDEN = 48
GATES = {"lstm": 4, "gru": 3}


def _array(value, shape):
    a = np.array(value, dtype=np.float32, copy=True)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("invalid recurrent parameter")
    a.setflags(write=False)
    return a


def block_sequence(tensors, domain):
    """Chronological nonoverlapping blocks: I[0:8], Q[0:8], then next block."""
    if domain not in WINDOWS:
        raise ValueError("unknown recurrent observation domain")
    x = np.asarray(tensors, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (2, WINDOWS[domain]) or not np.isfinite(x).all():
        raise ValueError("invalid normalized IQ batch")
    return x.reshape(len(x), 2, WINDOWS[domain]//BLOCK, BLOCK).transpose(0,2,1,3).reshape(
        len(x), WINDOWS[domain]//BLOCK, INPUT)


def _sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -80., 80.)))


@dataclass(frozen=True)
class IQRecurrent:
    domain: str
    classes: tuple
    kind: str
    weight_ih: np.ndarray
    weight_hh: np.ndarray
    bias_ih: np.ndarray
    bias_hh: np.ndarray
    output_weight: np.ndarray
    output_bias: np.ndarray

    def __post_init__(self):
        if self.domain not in WINDOWS or self.kind not in GATES:
            raise ValueError("invalid recurrent domain or architecture")
        classes = tuple(self.classes)
        if (len(classes) < 2 or classes != tuple(sorted(set(classes)))
                or any(c not in MODES[self.domain] for c in classes)):
            raise ValueError("invalid recurrent class order")
        object.__setattr__(self,"classes",classes)
        n = GATES[self.kind] * HIDDEN
        for name,shape in (("weight_ih",(n,INPUT)),("weight_hh",(n,HIDDEN)),
                           ("bias_ih",(n,)),("bias_hh",(n,)),
                           ("output_weight",(len(classes),2*HIDDEN)),
                           ("output_bias",(len(classes),))):
            object.__setattr__(self,name,_array(getattr(self,name),shape))

    def _forward(self, seq):
        rows,steps,_ = seq.shape
        # Precompute input contribution once. PyTorch gate orders:
        # LSTM i,f,g,o and GRU r,z,n (reset applied after recurrent affine).
        proj = seq @ self.weight_ih.T + self.bias_ih
        h = np.zeros((rows,HIDDEN),dtype=np.float32)
        c = np.zeros_like(h)
        sum_h = np.zeros_like(h)
        max_h = np.full_like(h,-np.inf)
        for t in range(steps):
            rec = h @ self.weight_hh.T + self.bias_hh
            if self.kind == "lstm":
                i,f,g,o = np.split(proj[:,t]+rec,4,axis=1)
                c = _sigmoid(f)*c + _sigmoid(i)*np.tanh(g)
                h = _sigmoid(o)*np.tanh(c)
            else:
                ir,iz,inn = np.split(proj[:,t],3,axis=1)
                hr,hz,hn = np.split(rec,3,axis=1)
                r,z = _sigmoid(ir+hr),_sigmoid(iz+hz)
                n = np.tanh(inn+r*hn)
                h = (1-z)*n+z*h
            sum_h += h
            max_h = np.maximum(max_h,h)
        pooled = np.concatenate((sum_h/steps,max_h),axis=1)
        return pooled @ self.output_weight.T + self.output_bias

    def logits(self, tensors):
        seq = block_sequence(tensors,self.domain)
        if len(seq)==0:
            return np.empty((0,len(self.classes)),dtype=np.float32)
        result = np.concatenate([self._forward(seq[i:i+64]) for i in range(0,len(seq),64)])
        if not np.isfinite(result).all():
            raise ValueError("nonfinite recurrent logits")
        return result

    def predict_proba(self,tensors):
        z = self.logits(tensors).astype(float)
        z = np.exp(z-z.max(axis=1,keepdims=True))
        return z/z.sum(axis=1,keepdims=True)

    def classify(self,samples,domain):
        if domain != self.domain:
            raise ValueError("recurrent observation domain mismatch")
        p = self.predict_proba(iq_tensor(samples,domain)[None])[0]
        i = int(np.argmax(p))
        return dict(label=self.classes[i],score=float(p[i]),
                    class_scores={c:float(v) for c,v in zip(self.classes,p)})


def model_to_dict(model):
    return dict(schema_version=1,model_type="iq_recurrent",kind=model.kind,domain=model.domain,
                classes=list(model.classes),window=WINDOWS[model.domain],block=BLOCK,hidden=HIDDEN,
                normalization="per_window_complex_rms",pooling="global_mean_and_max",
                gate_order="ifgo" if model.kind=="lstm" else "rzn",
                score_calibration="uncalibrated",
                **{k:getattr(model,k).tolist() for k in ("weight_ih","weight_hh","bias_ih","bias_hh",
                                                          "output_weight","output_bias")})


def model_from_dict(data):
    kind,domain = data.get("kind"),data.get("domain")
    if (kind not in GATES or domain not in WINDOWS or data.get("schema_version") != 1
            or data.get("model_type") != "iq_recurrent" or data.get("window") != WINDOWS[domain]
            or data.get("block") != BLOCK or data.get("hidden") != HIDDEN
            or data.get("normalization") != "per_window_complex_rms"
            or data.get("pooling") != "global_mean_and_max"
            or data.get("gate_order") != ("ifgo" if kind=="lstm" else "rzn")):
        raise ValueError("recurrent model schema mismatch")
    return IQRecurrent(domain,tuple(data["classes"]),kind,
                       *(data[k] for k in ("weight_ih","weight_hh","bias_ih","bias_hh",
                                           "output_weight","output_bias")))


def load_cnn_run(source_dir, expected_domain=None):
    """Read Phase 8.13 artifacts with exact hash and dataset/schema validation."""
    source = Path(source_dir)
    report = json.loads((source/"report.json").read_text(encoding="utf-8"))
    domain = report.get("domain")
    if (report.get("model_type") != "iq_cnn" or report.get("source") != "simulation"
            or domain not in WINDOWS or (expected_domain is not None and domain != expected_domain)
            or report.get("window") != WINDOWS[domain]):
        raise ValueError("invalid CNN source report or domain")
    iq_path,model_path = source/"iq_observations.npz",source/"model.json"
    if report.get("dataset_sha256") != _sha256(iq_path) or report.get("model_sha256") != _sha256(model_path):
        raise ValueError("CNN artifact hash mismatch")
    cnn = cnn_from_dict(json.loads(model_path.read_text(encoding="utf-8")))
    if cnn.domain != domain or list(cnn.classes) != report.get("classes"):
        raise ValueError("CNN report and model schema mismatch")
    fields = ("iq","acquired","group_id","split","label","nominal_snr_db","scenario","domain")
    with np.load(iq_path,allow_pickle=False) as data:
        if set(data.files) != set(fields):
            raise ValueError("invalid CNN dataset fields")
        a = {k:data[k] for k in fields}
    raw = a["iq"]
    count = len(raw) if raw.ndim==2 else 0
    if (not count or raw.shape != (count,WINDOWS[domain]) or raw.dtype != np.complex64
            or not np.isfinite(raw).all() or a["acquired"].dtype != np.bool_
            or a["domain"].shape != () or str(a["domain"].item()) != domain
            or report.get("rows") != count
            or any(a[k].shape != (count,) for k in fields if k not in ("iq","domain"))):
        raise ValueError("invalid CNN IQ array or alignment")
    if any(a[k].dtype.kind!="U" for k in ("group_id","split","label","scenario")):
        raise ValueError("invalid CNN dataset string metadata")
    if a["nominal_snr_db"].dtype.kind not in "fiu" or not np.isfinite(a["nominal_snr_db"]).all():
        raise ValueError("invalid CNN dataset SNR metadata")
    if np.any(raw[~a["acquired"]] != 0):
        raise ValueError("nonzero unacquired observation")
    records = [IQObservation(str(g),str(s),str(l),float(q),str(c),x if ok else None)
               for g,s,l,q,c,x,ok in zip(a["group_id"],a["split"],a["label"],a["nominal_snr_db"],
                                       a["scenario"],raw,a["acquired"])]
    records,classes = validate_records(records,domain)
    if classes != cnn.classes:
        raise ValueError("CNN dataset and class order mismatch")
    for split in SPLITS:
        subset = [r for r in records if r.split==split]
        metrics = report["splits"][split]
        if metrics["total"] != len(subset) or metrics["accepted"] != sum(r.samples is not None for r in subset):
            raise ValueError("CNN source report split counts mismatch")
    return records,cnn,report


def fit_recurrent(records,domain,kind,epochs=40,learning_rate=.001,seed=42,
                  device="auto",groups_per_batch=8):
    import torch
    from torch import nn
    if (kind not in GATES or type(epochs) is not int or epochs<1
            or type(seed) is not int or seed<0 or type(groups_per_batch) is not int or groups_per_batch<1
            or not math.isfinite(learning_rate) or learning_rate<=0):
        raise ValueError("invalid recurrent training parameters")
    if device not in ("auto","cpu","cuda"):
        raise ValueError("invalid recurrent training device")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    records,classes = validate_records(records,domain)
    train = [r for r in records if r.split=="train" and r.samples is not None]
    x = np.stack([iq_tensor(r.samples,domain) for r in train])
    xt = torch.as_tensor(block_sequence(x,domain),device=device)
    yt = torch.as_tensor([classes.index(r.label) for r in train],dtype=torch.long,device=device)
    ids,inverse,counts = np.unique([r.group_id for r in train],return_inverse=True,return_counts=True)
    row_ids = [np.flatnonzero(inverse==i) for i in range(len(ids))]
    wt = torch.as_tensor(1/counts[inverse],dtype=torch.float32,device=device)
    rng = np.random.default_rng(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = (nn.LSTM if kind=="lstm" else nn.GRU)(INPUT,HIDDEN,batch_first=True)
            self.output = nn.Linear(2*HIDDEN,len(classes))

        def forward(self,seq):
            h,_ = self.rnn(seq)
            return self.output(torch.cat((h.mean(dim=1),h.amax(dim=1)),dim=1))

    threads = torch.get_num_threads()
    if device=="cpu":
        torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=="cuda" else []), \
                torch.backends.cudnn.flags(allow_tf32=False):
            torch.manual_seed(seed)
            net = Net().to(device)
            opt = torch.optim.AdamW(net.parameters(),lr=learning_rate)
            losses = []
            for _ in range(epochs):
                order = rng.permutation(len(ids))
                total = 0.
                for start in range(0,len(ids),groups_per_batch):
                    idx = np.concatenate([row_ids[i] for i in order[start:start+groups_per_batch]])
                    batch = torch.as_tensor(idx,device=device)
                    loss = nn.functional.cross_entropy(net(xt[batch]),yt[batch],reduction="none")
                    weighted = (loss*wt[batch]).sum()
                    opt.zero_grad(set_to_none=True)
                    (weighted/wt[batch].sum()).backward()
                    opt.step()
                    total += weighted.detach().item()
                losses.append(total/len(ids))
            if not np.isfinite(losses).all():
                raise ValueError("nonfinite recurrent training loss")
            net.eval()
            params = tuple(getattr(net.rnn,k).detach().cpu().numpy() for k in
                           ("weight_ih_l0","weight_hh_l0","bias_ih_l0","bias_hh_l0"))
            model = IQRecurrent(domain,classes,kind,*params,net.output.weight.detach().cpu().numpy(),
                                net.output.bias.detach().cpu().numpy())
            with torch.no_grad():
                native = net(xt[:16]).detach().cpu().numpy()
            np.testing.assert_allclose(model.logits(x[:16]),native,atol=1e-4,rtol=1e-4)
    finally:
        if device=="cpu":
            torch.set_num_threads(threads)
    return model,dict(device=device,torch=str(torch.__version__),cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                      training_groups=len(ids),training_rows=len(train),
                      initial_epoch_loss=losses[0],final_epoch_loss=losses[-1])


def _evaluate(model,records,name):
    splits,decisions = {},[]
    for split in SPLITS:
        m,d = evaluate_cnn(model,[r for r in records if r.split==split])
        splits[split] = m
        decisions.extend(dict(model=name,**row) for row in d)
    # Aggregate SNR-specific metrics from predictions already obtained.
    test = [r for r in decisions if r["split"]=="test"]
    by_snr = {}
    for snr in sorted({r["nominal_snr_db"] for r in test}):
        subset = [r for r in test if r["nominal_snr_db"]==snr]
        n = len(subset)
        accepted = sum(r["acquired"] for r in subset)
        correct = sum(r["predicted"]==r["modulation_label"] for r in subset)
        by_snr[str(snr)] = dict(total=n,accepted=accepted,coverage=accepted/n,
                               accuracy=correct/accepted if accepted else None,end_to_end_correct=correct/n)
    return dict(splits=splits,test_by_nominal_snr=by_snr),decisions


def run_recurrent(source_dir,output_dir,source_commit,epochs=40,learning_rate=.001,
                  seed=42,device="auto",groups_per_batch=8,expected_domain=None):
    import sklearn
    from threadpoolctl import threadpool_limits
    dest = Path(output_dir)
    if dest.exists():
        raise FileExistsError("recurrent output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    records,cnn,prior = load_cnn_run(source_dir,expected_domain)
    domain = cnn.domain
    models,metadata,decisions = {},{},[]
    # Small recurrent GEMMs benefit from avoiding excessive BLAS thread launches.
    with threadpool_limits(limits=1,user_api="blas"):
        for kind in GATES:
            print(f"Training {kind.upper()} on {domain} ({epochs} epochs)",flush=True)
            model,info = fit_recurrent(records,domain,kind,epochs,learning_rate,seed,device,groups_per_batch)
            models[kind] = model
            m,d = _evaluate(model,records,kind)
            metadata[kind] = dict(**info,**m)
            decisions.extend(d)
        cnn_metrics,d = _evaluate(cnn,records,"cnn")
        decisions.extend(d)
    # Refit the feature baseline with the original dataset generator seed.
    ref = [AMRObservation(r.group_id,r.split,r.label,r.nominal_snr_db,r.scenario,
                           tuple(amr_vector(amr_features(r.samples))) if r.samples is not None else None)
           for r in records]
    _,baseline = train_amr(ref,domain,prior["config"]["seed"])
    report = dict(source="simulation",source_commit=source_commit,input_source_commit=prior["source_commit"],
                  input_dataset_sha256=prior["dataset_sha256"],input_cnn_sha256=prior["model_sha256"],
                  input_report_sha256=_sha256(Path(source_dir)/"report.json"),
                  model_type="iq_recurrent_comparison",domain=domain,classes=list(cnn.classes),
                  window=WINDOWS[domain],block=BLOCK,hidden=HIDDEN,rows=len(records),
                  epochs=epochs,learning_rate=learning_rate,seed=seed,groups_per_batch=groups_per_batch,
                  fit_split="train",score_calibration="uncalibrated",numpy=np.__version__,
                  scikit_learn=sklearn.__version__,models=metadata,cnn_baseline=cnn_metrics,
                  extra_trees_baseline=baseline)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        for kind,model in models.items():
            p = stage/(kind+"_model.json")
            p.write_text(json.dumps(model_to_dict(model),indent=2,allow_nan=False)+"\n",encoding="utf-8")
            report["models"][kind]["model_sha256"] = _sha256(p)
        p = stage/"decisions.csv"
        with p.open("w",newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=("model","group_id","split","modulation_label",
                "nominal_snr_db","scenario","acquired","predicted","score"))
            writer.writeheader()
            writer.writerows(decisions)
        report["decisions_sha256"] = _sha256(p)
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("recurrent output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--domain",required=True,choices=tuple(WINDOWS))
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--learning-rate",type=float,default=.001)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--groups-per-batch",type=int,default=8)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before recurrent training")
    result=run_recurrent(args.input,args.output,commit,args.epochs,args.learning_rate,
                         args.seed,args.device,args.groups_per_batch,args.domain)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
