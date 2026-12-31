"""Phase 8.13 — convolutional automatic modulation recognition from IQ.

Separate raw single-carrier and equalized OFDM models; PyTorch training,
portable numeric NumPy inference, and group-disjoint baseline comparison.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, SCENARIOS, groups
from adaptive_sdr.intelligence.modulation_recognition import (
    OFDM_MODES, SINGLE_CARRIER_MODES, SPLITS, AMRObservation,
    simulate_observation, amr_features, amr_vector, train_amr)

WINDOWS = {"ofdm": 480, "single_carrier": 1024}
MODES = {"ofdm": OFDM_MODES, "single_carrier": SINGLE_CARRIER_MODES}
ARCH = ((16, 9), (32, 7), (48, 5))
STRIDE = 2


def _domain(domain):
    if domain not in WINDOWS:
        raise ValueError("unknown CNN observation domain")
    return WINDOWS[domain]


def iq_tensor(samples, domain):
    """Fixed-length, RMS-normalized I/Q; no labels or channel metadata."""
    x = np.asarray(samples, dtype=np.complex128)
    if x.shape != (_domain(domain),) or not np.isfinite(x).all():
        raise ValueError("invalid IQ observation")
    peak = np.max(np.abs(x))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("zero or nonfinite IQ energy")
    x = x / peak
    x = x / np.sqrt(np.mean(np.abs(x)**2))
    return np.stack((x.real, x.imag)).astype(np.float32)


@dataclass(frozen=True)
class IQObservation:
    group_id: str
    split: str
    label: str
    nominal_snr_db: float
    scenario: str
    samples: np.ndarray | None


def generate_iq(config, domain, labels):
    _domain(domain)
    labels = tuple(labels)
    if len(labels) < 2 or len(set(labels)) != len(labels) or any(c not in MODES[domain] for c in labels):
        raise ValueError("invalid CNN classes")
    for group in groups(config):
        for label in labels:
            x = simulate_observation(group, label, domain)
            if x is not None:
                x = np.asarray(x, dtype=np.complex64)
                iq_tensor(x, domain)
            yield IQObservation(group.group_id, group.split, label,
                                float(group.channel.snr_db), group.scenario, x)


def validate_records(records, domain):
    _domain(domain)
    records = list(records)
    if not records:
        raise ValueError("no IQ observations")
    classes = tuple(sorted({r.label for r in records}))
    if len(classes) < 2 or any(c not in MODES[domain] for c in classes):
        raise ValueError("invalid CNN classes")
    group_meta = {}
    group_labels = {}
    for r in records:
        if (not isinstance(r.group_id,str) or not r.group_id
                or r.split not in SPLITS or r.scenario not in SCENARIOS
                or not math.isfinite(r.nominal_snr_db)):
            raise ValueError("invalid IQ observation metadata")
        meta = (r.split, r.nominal_snr_db, r.scenario)
        if group_meta.setdefault(r.group_id, meta) != meta:
            raise ValueError("group leakage or inconsistent metadata")
        labels = group_labels.setdefault(r.group_id, set())
        if r.label in labels:
            raise ValueError("duplicate IQ realization")
        labels.add(r.label)
        if r.samples is not None:
            iq_tensor(r.samples, domain)
    if any(labels != set(classes) for labels in group_labels.values()):
        raise ValueError("incomplete class coverage in group")
    if {r.split for r in records} != set(SPLITS):
        raise ValueError("missing group-disjoint split; increase repetitions")
    if {r.label for r in records if r.split == "train" and r.samples is not None} != set(classes):
        raise ValueError("training acquisition missing a class")
    return records, classes


def _numeric(value, shape):
    arr = np.array(value, dtype=np.float32, copy=True)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError("invalid CNN parameter array")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class IQCNN:
    domain: str
    classes: tuple
    conv_weights: tuple
    conv_biases: tuple
    output_weight: np.ndarray
    output_bias: np.ndarray

    def __post_init__(self):
        _domain(self.domain)
        classes = tuple(self.classes)
        if (len(classes) < 2 or classes != tuple(sorted(set(classes)))
                or any(c not in MODES[self.domain] for c in classes)):
            raise ValueError("invalid CNN class order")
        object.__setattr__(self,"classes",classes)
        if len(self.conv_weights) != len(ARCH) or len(self.conv_biases) != len(ARCH):
            raise ValueError("invalid CNN architecture")
        weights, biases = [], []
        channels = 2
        for (out,k),w,b in zip(ARCH,self.conv_weights,self.conv_biases):
            weights.append(_numeric(w,(out,channels,k)))
            biases.append(_numeric(b,(out,)))
            channels = out
        object.__setattr__(self,"conv_weights",tuple(weights))
        object.__setattr__(self,"conv_biases",tuple(biases))
        object.__setattr__(self,"output_weight",_numeric(self.output_weight,(len(classes),2*channels)))
        object.__setattr__(self,"output_bias",_numeric(self.output_bias,(len(classes),)))

    def _logits_batch(self,x):
        for w,b in zip(self.conv_weights,self.conv_biases):
            # Cross-correlation, matching torch Conv1d padding=0, stride=2.
            windows = np.lib.stride_tricks.sliding_window_view(x,w.shape[2],axis=2)[:,:,::STRIDE,:]
            n, cin, length, k = windows.shape
            windows = windows.transpose(0,2,1,3).reshape(n*length,cin*k)
            x = (windows @ w.reshape(len(b),-1).T + b).reshape(n,length,len(b)).transpose(0,2,1)
            x = np.maximum(x,0.)
        pooled = np.concatenate((x.mean(axis=2),x.max(axis=2)),axis=1)
        return pooled @ self.output_weight.T + self.output_bias

    def logits(self, tensors):
        x=np.asarray(tensors,dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (2,WINDOWS[self.domain]) or not np.isfinite(x).all():
            raise ValueError("invalid normalized IQ batch")
        if len(x)==0:
            return np.empty((0,len(self.classes)),dtype=np.float32)
        logits=np.concatenate([self._logits_batch(x[i:i+32]) for i in range(0,len(x),32)])
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite CNN logits")
        return logits

    def predict_proba(self, tensors):
        z=self.logits(tensors).astype(float)
        z=np.exp(z-z.max(axis=1,keepdims=True))
        return z/z.sum(axis=1,keepdims=True)

    def classify(self,samples,domain):
        if domain != self.domain:
            raise ValueError("CNN observation domain mismatch")
        p=self.predict_proba(iq_tensor(samples,domain)[None])[0]
        i=int(np.argmax(p))
        return dict(label=self.classes[i],score=float(p[i]),
                    class_scores={c:float(v) for c,v in zip(self.classes,p)})


def model_to_dict(model):
    return dict(schema_version=1,model_type="iq_cnn",domain=model.domain,
                classes=list(model.classes),window=WINDOWS[model.domain],
                normalization="per_window_complex_rms",architecture=[list(v) for v in ARCH],
                stride=STRIDE,pooling="global_mean_and_max",score_calibration="uncalibrated",
                conv_weights=[a.tolist() for a in model.conv_weights],
                conv_biases=[a.tolist() for a in model.conv_biases],
                output_weight=model.output_weight.tolist(),output_bias=model.output_bias.tolist())


def model_from_dict(data):
    if (data.get("schema_version") != 1 or data.get("model_type") != "iq_cnn"
            or data.get("window") != _domain(data.get("domain"))
            or data.get("normalization") != "per_window_complex_rms"
            or data.get("architecture") != [list(v) for v in ARCH]
            or data.get("stride") != STRIDE or data.get("pooling") != "global_mean_and_max"):
        raise ValueError("CNN model schema mismatch")
    return IQCNN(data["domain"],tuple(data["classes"]),tuple(data["conv_weights"]),
                 tuple(data["conv_biases"]),data["output_weight"],data["output_bias"])


def fit_cnn(records, domain, epochs=40, learning_rate=.001, seed=42,
            device="auto", groups_per_batch=8):
    import torch
    from torch import nn
    if (type(epochs) is not int or epochs < 1 or type(seed) is not int or seed < 0
            or type(groups_per_batch) is not int or groups_per_batch < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("invalid CNN training parameters")
    if device not in ("auto","cpu","cuda"):
        raise ValueError("invalid CNN device")
    device=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    records,classes=validate_records(records,domain)
    train=[r for r in records if r.split=="train" and r.samples is not None]
    x=np.stack([iq_tensor(r.samples,domain) for r in train])
    y=np.asarray([classes.index(r.label) for r in train],dtype=np.int64)
    ids,inverse,counts=np.unique([r.group_id for r in train],return_inverse=True,return_counts=True)
    row_ids=[np.flatnonzero(inverse==i) for i in range(len(ids))]
    xt=torch.as_tensor(x,device=device)
    yt=torch.as_tensor(y,device=device)
    wt=torch.as_tensor(1/counts[inverse],dtype=torch.float32,device=device)
    rng=np.random.default_rng(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            channels=2
            self.convs=nn.ModuleList()
            for out,k in ARCH:
                self.convs.append(nn.Conv1d(channels,out,k,stride=STRIDE))
                channels=out
            self.output=nn.Linear(2*channels,len(classes))

        def forward(self,z):
            for conv in self.convs:
                z=torch.relu(conv(z))
            return self.output(torch.cat((z.mean(dim=2),z.amax(dim=2)),dim=1))

    threads=torch.get_num_threads()
    if device=="cpu":
        torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=="cuda" else []), \
                torch.backends.cudnn.flags(allow_tf32=False):
            torch.manual_seed(seed)
            net=Net().to(device)
            optimizer=torch.optim.AdamW(net.parameters(),lr=learning_rate)
            losses=[]
            for _ in range(epochs):
                order=rng.permutation(len(ids))
                total=0.
                for start in range(0,len(ids),groups_per_batch):
                    rows=np.concatenate([row_ids[i] for i in order[start:start+groups_per_batch]])
                    batch=torch.as_tensor(rows,device=device)
                    loss=nn.functional.cross_entropy(net(xt[batch]),yt[batch],reduction="none")
                    weighted=(loss*wt[batch]).sum()
                    optimizer.zero_grad(set_to_none=True)
                    (weighted/wt[batch].sum()).backward()
                    optimizer.step()
                    total+=weighted.detach().item()
                losses.append(total/len(ids))
            if not np.isfinite(losses).all():
                raise ValueError("nonfinite CNN training loss")
            net.eval()
            model=IQCNN(domain,classes,
                        tuple(c.weight.detach().cpu().numpy() for c in net.convs),
                        tuple(c.bias.detach().cpu().numpy() for c in net.convs),
                        net.output.weight.detach().cpu().numpy(),net.output.bias.detach().cpu().numpy())
            with torch.no_grad():
                native=net(xt[:16]).detach().cpu().numpy()
            np.testing.assert_allclose(model.logits(x[:16]),native,atol=1e-4,rtol=1e-4)
    finally:
        if device=="cpu":
            torch.set_num_threads(threads)
    return model,dict(device=device,torch=str(torch.__version__),cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                      training_groups=len(ids),training_rows=len(train),
                      initial_epoch_loss=losses[0],final_epoch_loss=losses[-1])


def evaluate_cnn(model,records):
    """Count rejects as failures for end-to-end recognition, not for conditional accuracy."""
    from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score, classification_report
    if not records:
        raise ValueError("empty CNN split")
    valid=[r for r in records if r.samples is not None]
    y=np.asarray([r.label for r in valid],dtype=str)
    p=model.predict_proba(np.stack([iq_tensor(r.samples,model.domain) for r in valid])) if valid else np.empty((0,len(model.classes)))
    pred=np.asarray(model.classes)[p.argmax(axis=1)] if valid else np.empty(0,dtype=str)
    correct=int(np.sum(y==pred))
    lookup={(r.group_id,r.label):(str(c),float(s)) for r,c,s in zip(valid,pred,p.max(axis=1))} if valid else {}
    decisions=[]
    for r in records:
        label,score=lookup.get((r.group_id,r.label),(None,None))
        decisions.append(dict(group_id=r.group_id,split=r.split,modulation_label=r.label,
                              nominal_snr_db=r.nominal_snr_db,scenario=r.scenario,
                              acquired=int(r.samples is not None),predicted=label,score=score))
    n=len(records)
    m=dict(total=n,accepted=len(valid),rejected=n-len(valid),coverage=len(valid)/n,
           accuracy=correct/len(valid) if valid else None,end_to_end_correct=correct/n,
           confusion_matrix=confusion_matrix(y,pred,labels=model.classes).tolist() if valid else np.zeros((len(model.classes),len(model.classes)),dtype=int).tolist(),
           macro_f1=float(f1_score(y,pred,labels=model.classes,average="macro",zero_division=0)) if valid else None,
           balanced_accuracy=float(balanced_accuracy_score(y,pred)) if valid and len(np.unique(y)) > 1 else None,
           per_class=classification_report(y,pred,labels=model.classes,output_dict=True,zero_division=0) if valid else {},
           rejected_by_class={c:sum(r.label==c and r.samples is None for r in records) for c in model.classes})
    return m,decisions


def run_cnn(output_dir, config, domain, labels, source_commit, epochs=40,
            learning_rate=.001, device="auto", groups_per_batch=8, progress_every=200):
    import sklearn
    dest=Path(output_dir)
    if dest.exists():
        raise FileExistsError("CNN output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    if type(progress_every) is not int or progress_every < 0:
        raise ValueError("invalid progress interval")
    records=[]
    total=config.group_count*len(labels)
    for r in generate_iq(config,domain,labels):
        records.append(r)
        if progress_every and len(records)%progress_every==0:
            print(f"CNN {domain} observations: {len(records)}/{total}",flush=True)
    model,info=fit_cnn(records,domain,epochs,learning_rate,config.seed,device,groups_per_batch)
    baseline_records=[AMRObservation(r.group_id,r.split,r.label,r.nominal_snr_db,r.scenario,
                       tuple(amr_vector(amr_features(r.samples))) if r.samples is not None else None)
                       for r in records]
    _,baseline=train_amr(baseline_records,domain,config.seed)
    report=dict(source="simulation",source_commit=source_commit,domain=domain,
                classes=list(model.classes),window=WINDOWS[domain],config=asdict(config),
                numpy=np.__version__,scikit_learn=sklearn.__version__,rows=len(records),**info,
                model_type="iq_cnn",architecture=[list(v) for v in ARCH],stride=STRIDE,
                epochs=epochs,learning_rate=learning_rate,groups_per_batch=groups_per_batch,
                fit_split="train",score_calibration="uncalibrated",splits={},
                test_by_nominal_snr={},extra_trees_baseline=baseline)
    decisions=[]
    for split in SPLITS:
        metrics,rows=evaluate_cnn(model,[r for r in records if r.split==split])
        report["splits"][split]=metrics
        decisions.extend(rows)
    test=[r for r in records if r.split=="test"]
    for snr in sorted({r.nominal_snr_db for r in test}):
        m,_=evaluate_cnn(model,[r for r in test if r.nominal_snr_db==snr])
        report["test_by_nominal_snr"][str(snr)]={k:m[k] for k in ("total","accepted","coverage","accuracy","end_to_end_correct")}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        model_path=stage/"model.json"
        model_path.write_text(json.dumps(model_to_dict(model),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        # Numeric fixed-size raw IQ and explicit acquisition mask; no pickle.
        raw=np.zeros((len(records),WINDOWS[domain]),dtype=np.complex64)
        acquired=np.asarray([r.samples is not None for r in records],dtype=bool)
        for i,r in enumerate(records):
            if acquired[i]:
                raw[i]=r.samples
        iq_path=stage/"iq_observations.npz"
        np.savez_compressed(iq_path,iq=raw,acquired=acquired,
                            group_id=np.asarray([r.group_id for r in records]),
                            split=np.asarray([r.split for r in records]),
                            label=np.asarray([r.label for r in records]),
                            nominal_snr_db=np.asarray([r.nominal_snr_db for r in records]),
                            scenario=np.asarray([r.scenario for r in records]),domain=np.asarray(domain))
        decision_path=stage/"decisions.csv"
        with decision_path.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=("group_id","split","modulation_label","nominal_snr_db",
                                                 "scenario","acquired","predicted","score"))
            writer.writeheader()
            writer.writerows(decisions)
        report.update(model_sha256=_sha256(model_path),dataset_sha256=_sha256(iq_path),
                      decisions_sha256=_sha256(decision_path))
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("CNN output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--domain",choices=tuple(WINDOWS),default="ofdm")
    p.add_argument("--modulations",nargs="+",choices=SINGLE_CARRIER_MODES)
    p.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=DatasetConfig.scenarios)
    p.add_argument("--snr-db",nargs="+",type=float,default=DatasetConfig.snr_values)
    p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--learning-rate",type=float,default=.001)
    p.add_argument("--groups-per-batch",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    args=p.parse_args(argv)
    labels=tuple(args.modulations) if args.modulations else MODES[args.domain]
    config=DatasetConfig(snr_values=tuple(args.snr_db),scenarios=tuple(args.scenarios),
                         modulations=("BPSK",),codings=("none",),payload_sizes=(32,),
                         repeats=args.repeats,seed=args.seed)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before CNN training")
    report=run_cnn(args.output,config,args.domain,labels,commit,args.epochs,args.learning_rate,
                   args.device,args.groups_per_batch)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
