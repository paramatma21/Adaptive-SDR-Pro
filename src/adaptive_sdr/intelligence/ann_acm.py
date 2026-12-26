"""Phase 8.12: group-weighted ANN packet-success prediction.

PyTorch is required only for training. Numeric JSON inference uses NumPy.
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

from adaptive_sdr.intelligence.acm_learning import (
    CANDIDATE_FIELDS, LearnedACMController, training_rows, evaluate_learned)
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.decision_tree_acm import train_tree
from adaptive_sdr.intelligence.random_forest_acm import train_forest
from adaptive_sdr.intelligence.threshold_acm import (
    ACMProfile, SPLITS, read_trials, calibrate_thresholds, evaluate_controller)
from adaptive_sdr.intelligence.xgboost_acm import train_xgboost

N_FEATURES = len(CANDIDATE_FIELDS)
N_CHANNEL = len(CLASSIFIER_FEATURES)
PAYLOAD = CANDIDATE_FIELDS.index("payload_bytes")
RATE = CANDIDATE_FIELDS.index("sample_rate")


def _array(value, shape=None):
    a = np.array(value, dtype=np.float32, copy=True)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError("invalid ANN numeric array")
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class DenseLayer:
    weight: np.ndarray
    bias: np.ndarray

    def __post_init__(self):
        w = _array(self.weight)
        if w.ndim != 2 or not all(w.shape):
            raise ValueError("invalid ANN layer shape")
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "bias", _array(self.bias, (w.shape[0],)))


@dataclass(frozen=True)
class SupportBank:
    payload_bytes: int
    sample_rate: float
    observations: np.ndarray

    def __post_init__(self):
        a = _array(self.observations)
        if (type(self.payload_bytes) is not int or self.payload_bytes < 1
                or not math.isfinite(self.sample_rate) or self.sample_rate <= 0
                or a.ndim != 2 or a.shape[1] != N_CHANNEL or not len(a)):
            raise ValueError("invalid ANN support bank")
        object.__setattr__(self, "observations", a)


@dataclass(frozen=True)
class PacketANN:
    mean: np.ndarray
    scale: np.ndarray
    layers: tuple
    banks: tuple
    radius: float = 2.

    def __post_init__(self):
        object.__setattr__(self, "mean", _array(self.mean, (N_FEATURES,)))
        object.__setattr__(self, "scale", _array(self.scale, (N_FEATURES,)))
        if np.any(self.scale <= 0) or not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("invalid ANN scaler or support radius")
        if not self.layers or any(not isinstance(l, DenseLayer) for l in self.layers):
            raise ValueError("invalid ANN layers")
        n = N_FEATURES
        for layer in self.layers:
            if layer.weight.shape[1] != n:
                raise ValueError("incompatible ANN layer dimensions")
            n = layer.weight.shape[0]
        if n != 1:
            raise ValueError("ANN must have one binary logit")
        if not self.banks or any(not isinstance(b, SupportBank) for b in self.banks):
            raise ValueError("invalid ANN support banks")
        contexts = {(b.payload_bytes, b.sample_rate) for b in self.banks}
        if len(contexts) != len(self.banks):
            raise ValueError("duplicate ANN support context")

    def standardized(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != N_FEATURES or not np.isfinite(x).all():
            raise ValueError("invalid ANN candidate matrix")
        z = ((x - self.mean) / self.scale).astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite standardized features")
        return z

    def logits(self, features):
        z = self.standardized(features)
        for i, layer in enumerate(self.layers):
            z = z @ layer.weight.T + layer.bias
            if i != len(self.layers) - 1:
                z = np.maximum(z, 0.)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite ANN output")
        return z[:, 0]

    def group_support(self, features):
        x = np.asarray(features, dtype=np.float64)
        z = self.standardized(x)
        support = np.zeros(len(x), dtype=int)
        for bank in self.banks:
            rows = np.flatnonzero((x[:, PAYLOAD] == bank.payload_bytes)
                                  & (x[:, RATE] == bank.sample_rate))
            if not len(rows):
                continue
            # All candidates in a group share the same receiver observation.
            unique, inverse = np.unique(z[rows, :N_CHANNEL], axis=0, return_inverse=True)
            counts = np.zeros(len(unique), dtype=int)
            reference = bank.observations.astype(np.float64)
            threshold = self.radius ** 2 * N_CHANNEL
            # Bound temporary memory even for larger training datasets.
            for start in range(0, len(unique), 128):
                u = unique[start:start+128].astype(np.float64)
                for first in range(0, len(reference), 4096):
                    r = reference[first:first+4096]
                    distance = (np.sum(u*u, axis=1)[:, None] + np.sum(r*r, axis=1)[None, :]
                                - 2*u @ r.T)
                    counts[start:start+len(u)] += np.sum(distance <= threshold, axis=1)
            support[rows] = counts[inverse]
        return support

    def predict_scores(self, features):
        margin = self.logits(features).astype(float)
        return 1/(1+np.exp(-np.clip(margin, -700., 700.))), self.group_support(features)


def fit_ann(trials, target_success=.9, min_groups=3, epochs=100,
            learning_rate=.003, seed=42, bin_width_db=5., device="auto",
            radius=2., groups_per_batch=8):
    import torch
    from torch import nn
    if (type(epochs) is not int or epochs < 1 or type(seed) is not int or seed < 0
            or type(groups_per_batch) is not int or groups_per_batch < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(radius) or radius <= 0):
        raise ValueError("invalid ANN training parameters")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("invalid ANN training device")
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    x, y, groups, weights, profiles, ranges = training_rows(trials, bin_width_db)
    mean = np.average(x, axis=0, weights=weights).astype(np.float32)
    scale = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights))
    # Do not turn rounding noise on constant features into large inputs.
    scale = np.where(scale <= np.maximum(1e-8, np.abs(mean)*1e-7), 1., scale).astype(np.float32)
    z = ((x-mean)/scale).astype(np.float32)
    ids, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    bank_rows = {}
    for i in first:
        key = (int(x[i, PAYLOAD]), float(x[i, RATE]))
        bank_rows.setdefault(key, []).append(z[i, :N_CHANNEL])
    banks = tuple(SupportBank(k[0], k[1], np.stack(v)) for k, v in sorted(bank_rows.items()))
    row_ids = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    xt = torch.as_tensor(z, device=selected)
    yt = torch.as_tensor(y, dtype=torch.float32, device=selected)
    wt = torch.as_tensor(weights, dtype=torch.float32, device=selected)
    threads = torch.get_num_threads()
    if selected == "cpu":
        torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if selected == "cuda" else []):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(N_FEATURES, 128), nn.ReLU(),
                                nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(selected)
            optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate)
            losses = []
            for epoch in range(epochs):
                order = rng.permutation(len(ids))
                total_loss = 0.
                for start in range(0, len(ids), groups_per_batch):
                    rows = np.concatenate([row_ids[i] for i in order[start:start+groups_per_batch]])
                    batch = torch.as_tensor(rows, device=selected)
                    logits = net(xt[batch]).reshape(-1)
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, yt[batch], reduction="none")
                    weighted = (loss*wt[batch]).sum()
                    objective = weighted/wt[batch].sum()
                    optimizer.zero_grad(set_to_none=True)
                    objective.backward()
                    optimizer.step()
                    total_loss += weighted.detach().item()
                losses.append(total_loss/len(ids))
            if not np.isfinite(losses).all():
                raise ValueError("nonfinite ANN loss")
            net.eval()
            layers = tuple(DenseLayer(l.weight.detach().cpu().numpy(), l.bias.detach().cpu().numpy())
                           for l in net if isinstance(l, nn.Linear))
            model = PacketANN(mean, scale, layers, banks, radius)
            with torch.no_grad():
                native = net(xt).reshape(-1).cpu().numpy()
            np.testing.assert_allclose(model.logits(x), native, atol=5e-5, rtol=5e-5)
    finally:
        if selected == "cpu":
            torch.set_num_threads(threads)
    metadata = dict(device=selected, torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name() if selected == "cuda" else None,
                    independent_training_groups=len(ids), initial_epoch_loss=losses[0],
                    final_epoch_loss=losses[-1])
    return LearnedACMController(model, profiles, ranges, target_success, min_groups), metadata


def train_ann(trials, **kwargs):
    return fit_ann(trials, **kwargs)[0]


def controller_to_dict(controller):
    p = controller.predictor
    return dict(schema_version=1, model_type="ann_acm", feature_names=list(CANDIDATE_FIELDS),
                score_calibration="uncalibrated", support_method="same_context_channel_rms_radius",
                mean=p.mean.tolist(), scale=p.scale.tolist(), radius=p.radius,
                layers=[dict(weight=l.weight.tolist(), bias=l.bias.tolist()) for l in p.layers],
                banks=[dict(payload_bytes=b.payload_bytes, sample_rate=b.sample_rate,
                            observations=b.observations.tolist()) for b in p.banks],
                target_success=controller.target_success, min_groups=controller.min_groups,
                profiles=[asdict(p) for p in controller.profiles],
                quality_ranges=[dict(payload_bytes=k[0], sample_rate=k[1], lower_db=v[0], upper_db=v[1])
                                for k,v in sorted(controller.quality_ranges.items())])


def controller_from_dict(data):
    if (data.get("schema_version") != 1 or data.get("model_type") != "ann_acm"
            or data.get("feature_names") != list(CANDIDATE_FIELDS)
            or data.get("support_method") != "same_context_channel_rms_radius"):
        raise ValueError("ANN model schema mismatch")
    model = PacketANN(data["mean"], data["scale"], tuple(DenseLayer(**l) for l in data["layers"]),
                      tuple(SupportBank(**b) for b in data["banks"]), data["radius"])
    ranges = {}
    for r in data["quality_ranges"]:
        key = (r["payload_bytes"], r["sample_rate"])
        if key in ranges:
            raise ValueError("duplicate quality context")
        ranges[key] = (r["lower_db"], r["upper_db"])
    profiles = tuple(ACMProfile(**p) for p in data["profiles"])
    if {(b.payload_bytes,b.sample_rate) for b in model.banks} != set(ranges):
        raise ValueError("ANN support contexts differ from training quality ranges")
    return LearnedACMController(model, profiles, ranges, data["target_success"], data["min_groups"])


def run_experiment(input_csv, output_dir, source_commit, target_success=.9, min_groups=3,
                   epochs=100, learning_rate=.003, seed=42, bin_width_db=5., device="auto",
                   radius=2., groups_per_batch=8, threshold_min_samples=3):
    import sklearn
    import xgboost
    dest = Path(output_dir)
    if dest.exists():
        raise FileExistsError("ANN output already exists")
    if not isinstance(source_commit, str) or not source_commit.strip():
        raise ValueError("source commit required")
    trials = read_trials(input_csv)
    controller, info = fit_ann(trials, target_success, min_groups, epochs, learning_rate,
                               seed, bin_width_db, device, radius, groups_per_batch)
    baselines = {
        "decision_tree_baseline": train_tree(trials,target_success,min_groups,seed=seed,bin_width_db=bin_width_db),
        "random_forest_baseline": train_forest(trials,target_success,min_groups,seed=seed,bin_width_db=bin_width_db),
        "xgboost_baseline": train_xgboost(trials,target_success=target_success,min_groups=min_groups,seed=seed,bin_width_db=bin_width_db),
    }
    threshold = calibrate_thresholds(trials,target_success,bin_width_db,threshold_min_samples)
    manifest = Path(input_csv).with_suffix(".manifest.json")
    provenance = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    report = dict(source="simulation", source_commit=source_commit, input_sha256=_sha256(input_csv),
                  input_source_commit=provenance.get("source_commit"), numpy=np.__version__,
                  scikit_learn=sklearn.__version__, xgboost=xgboost.__version__, **info,
                  feature_count=N_FEATURES, input_rows=len(trials), profiles=len(controller.profiles),
                  fit_split="train", score_calibration="uncalibrated", hidden_layers=[128,64],
                  target_success=target_success, min_groups=min_groups, epochs=epochs,
                  learning_rate=learning_rate, seed=seed, groups_per_batch=groups_per_batch,
                  support_radius=radius, quality_bin_width_db=bin_width_db,
                  threshold_min_samples=threshold_min_samples, splits={}, threshold_baseline={},
                  **{k:{} for k in baselines})
    decisions = []
    for split in SPLITS:
        m = evaluate_learned(controller,trials,split)
        decisions.extend(m.pop("decisions"))
        report["splits"][split] = m
        for name, other in baselines.items():
            m = evaluate_learned(other,trials,split)
            m.pop("decisions")
            report[name][split] = m
        m = evaluate_controller(threshold,trials,split)
        m.pop("decisions")
        report["threshold_baseline"][split] = m
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        model = stage/"model.json"
        model.write_text(json.dumps(controller_to_dict(controller),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        report["model_sha256"] = _sha256(model)
        with (stage/"decisions.csv").open("w",newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=("group_id","split","selected","detected","sinr_db",
                                                 "predicted_success","support_groups","success","goodput_bps"))
            writer.writeheader()
            writer.writerows(decisions)
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("ANN output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--learning-rate",type=float,default=.003)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--target-success",type=float,default=.9)
    p.add_argument("--min-groups",type=int,default=3)
    p.add_argument("--radius",type=float,default=2.)
    p.add_argument("--groups-per-batch",type=int,default=8)
    p.add_argument("--bin-width-db",type=float,default=5.)
    p.add_argument("--threshold-min-samples",type=int,default=3)
    args = p.parse_args(argv)
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before ANN training")
    report = run_experiment(args.input,args.output,commit,args.target_success,args.min_groups,
                            args.epochs,args.learning_rate,args.seed,args.bin_width_db,args.device,
                            args.radius,args.groups_per_batch,args.threshold_min_samples)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
