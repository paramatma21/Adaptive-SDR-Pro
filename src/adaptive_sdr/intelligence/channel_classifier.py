"""Supervised baseline classifier for the eight simulated channel scenarios.

Training and inference consume only the Phase 8.3/8.4/8.5 receiver features.
Labels are simulator scenario categories; they are not uniquely identifiable
physical channel parameters from a short sounding observation.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import inspect
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.intelligence.channel_features import FEATURE_NAMES, extract_features, simulate_probe, _sha256
from adaptive_sdr.intelligence.link_quality import QUALITY_FIELDS, estimate_probe_quality
from adaptive_sdr.intelligence.evm_quality import EVM_FIELDS, estimate_probe_evm
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, SCENARIOS, groups

CLASSIFIER_FEATURES = FEATURE_NAMES + QUALITY_FIELDS + EVM_FIELDS
SPLITS = ("train", "validation", "test")


def observation_features(samples, sample_rate=4e6):
    """Same sounding IQ and feature definitions used by previous milestones."""
    values = extract_features(samples, sample_rate)
    values.update(estimate_probe_quality(samples, sample_rate).features())
    values.update(estimate_probe_evm(samples, sample_rate).features())
    return values


def observation_vector(features):
    vector = np.asarray([features[k] for k in CLASSIFIER_FEATURES], dtype=np.float64)
    if vector.shape != (len(CLASSIFIER_FEATURES),) or not np.isfinite(vector).all():
        raise ValueError("invalid channel feature vector")
    return vector


@dataclass(frozen=True)
class ChannelObservation:
    group_id: str
    split: str
    label: str
    nominal_snr_db: float
    features: tuple


def generate_observations(config):
    """One independent sounding record per group; no payload or packet decode."""
    for group in groups(config):
        values = observation_features(simulate_probe(group), group.channel.sample_rate)
        yield ChannelObservation(group.group_id, group.split, group.scenario,
                                 float(group.channel.snr_db), tuple(observation_vector(values)))


@dataclass(frozen=True)
class ChannelClassifier:
    """Portable standardized logistic classifier, represented by numeric JSON.

    The probability-like scores are uncalibrated. No pickle loading is needed.
    """
    classes: tuple
    mean: tuple
    scale: tuple
    coefficients: tuple
    intercept: tuple

    def __post_init__(self):
        if len(self.classes)<2 or len(set(self.classes))!=len(self.classes):
            raise ValueError("expected at least two unique classes")
        if any(c not in SCENARIOS for c in self.classes):
            raise ValueError("unknown channel class")
        n=len(CLASSIFIER_FEATURES)
        k=1 if len(self.classes)==2 else len(self.classes)
        for values,shape in ((self.mean,(n,)),(self.scale,(n,)),
                             (self.coefficients,(k,n)),(self.intercept,(k,))):
            a=np.asarray(values,dtype=float)
            if a.shape!=shape or not np.isfinite(a).all():
                raise ValueError("invalid classifier parameter shape or values")
        if np.any(np.asarray(self.scale)<=0):
            raise ValueError("invalid feature scales")

    def predict_proba(self, features):
        x=np.asarray(features,dtype=float)
        if x.ndim not in (1,2) or x.shape[-1]!=len(CLASSIFIER_FEATURES) or not np.isfinite(x).all():
            raise ValueError("invalid channel feature input")
        z=((x-np.asarray(self.mean))/np.asarray(self.scale))@np.asarray(self.coefficients).T+np.asarray(self.intercept)
        if len(self.classes)==2:
            z=np.concatenate((np.zeros_like(z),z),axis=-1)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite classifier score")
        e=np.exp(z-np.max(z,axis=-1,keepdims=True))
        return e/e.sum(axis=-1,keepdims=True)

    def predict(self, features):
        scores=self.predict_proba(features)
        return np.asarray(self.classes)[np.argmax(scores,axis=-1)]

    def classify(self, samples, sample_rate=4e6):
        features=observation_features(samples,sample_rate)
        scores=self.predict_proba(observation_vector(features))
        best=int(np.argmax(scores))
        return dict(label=self.classes[best],score=float(scores[best]),
                    class_scores={c:float(p) for c,p in zip(self.classes,scores)},
                    probe_detected=bool(features["probe_detected"]))

    def to_dict(self):
        return dict(schema_version=1,model_type="standardized_logistic_regression",
                    feature_names=list(CLASSIFIER_FEATURES),score_calibration="uncalibrated",**asdict(self))

    @classmethod
    def from_dict(cls, data):
        if data.get("schema_version")!=1 or data.get("model_type")!="standardized_logistic_regression":
            raise ValueError("unsupported classifier format")
        if data.get("feature_names")!=list(CLASSIFIER_FEATURES):
            raise ValueError("classifier feature schema mismatch")
        return cls(tuple(data["classes"]),tuple(data["mean"]),tuple(data["scale"]),
                   tuple(tuple(r) for r in data["coefficients"]),tuple(data["intercept"]))


def _validated_records(records):
    records=list(records)
    if not records or len({r.group_id for r in records})!=len(records):
        raise ValueError("expected unique nonempty observation groups")
    if any(r.split not in SPLITS or r.label not in SCENARIOS or not math.isfinite(r.nominal_snr_db) for r in records):
        raise ValueError("invalid observation metadata")
    x=np.asarray([r.features for r in records],dtype=float)
    if x.shape!=(len(records),len(CLASSIFIER_FEATURES)) or not np.isfinite(x).all():
        raise ValueError("invalid observation features")
    y=np.asarray([r.label for r in records])
    split=np.asarray([r.split for r in records])
    classes=set(y)
    if len(classes)<2:
        raise ValueError("at least two classes required")
    for name in SPLITS:
        if set(y[split==name])!=classes:
            raise ValueError(f"{name} is missing a class; increase independent realizations")
    return records,x,y,split


def evaluate_classifier(model, x, y):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, classification_report
    predicted=model.predict(x)
    return dict(samples=len(y),accuracy=float(accuracy_score(y,predicted)),
                balanced_accuracy=float(balanced_accuracy_score(y,predicted)),
                macro_f1=float(f1_score(y,predicted,labels=model.classes,average="macro",zero_division=0)),
                confusion_matrix=confusion_matrix(y,predicted,labels=model.classes).tolist(),
                per_class=classification_report(y,predicted,labels=model.classes,output_dict=True,zero_division=0))


def train_classifier(records, seed=42):
    """Fit scaler and model on train only; independent validation and final test."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    records,x,y,split=_validated_records(records)
    train=split=="train"
    scaler=StandardScaler().fit(x[train])
    # scikit-learn 1.10 deprecated C in favour of alpha; retain compatibility
    # with older supported releases without emitting a FutureWarning on 1.10+.
    logistic_params=inspect.signature(LogisticRegression).parameters
    regularization={"alpha":1.0} if "alpha" in logistic_params else {"C":1.0}
    fit=LogisticRegression(**regularization,max_iter=3000,class_weight="balanced",random_state=seed)
    fit.fit(scaler.transform(x[train]),y[train])
    model=ChannelClassifier(tuple(str(c) for c in fit.classes_),tuple(scaler.mean_.tolist()),
                            tuple(scaler.scale_.tolist()),tuple(tuple(row) for row in fit.coef_.tolist()),
                            tuple(fit.intercept_.tolist()))
    # Portable numerical inference must match the training implementation.
    np.testing.assert_allclose(model.predict_proba(x),fit.predict_proba(scaler.transform(x)),atol=1e-10,rtol=1e-10)
    report=dict(classes=list(model.classes),features=len(CLASSIFIER_FEATURES),
                score_calibration="uncalibrated",splits={})
    for name in SPLITS:
        mask=split==name
        report["splits"][name]=evaluate_classifier(model,x[mask],y[mask])
    test=split=="test"
    snr=np.asarray([r.nominal_snr_db for r in records])
    report["test_by_nominal_snr"]={}
    for level in sorted(set(snr[test])):
        mask=test & (snr==level)
        report["test_by_nominal_snr"][str(float(level))]=dict(samples=int(mask.sum()),
            accuracy=float(np.mean(model.predict(x[mask])==y[mask])))
    return model,report


def run_experiment(output_dir, config, source_commit, progress_every=100):
    """Generate, train, evaluate and save a complete local research run."""
    import sklearn
    output=Path(output_dir)
    if output.exists():
        raise FileExistsError("experiment output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    if type(progress_every) is not int or progress_every<0:
        raise ValueError("invalid progress interval")
    output.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    for r in generate_observations(config):
        records.append(r)
        if progress_every and len(records)%progress_every==0:
            print(f"Observations: {len(records)}/{config.group_count}",flush=True)
    model,report=train_classifier(records,config.seed)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        dataset=stage/"observations.csv"
        with dataset.open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(("group_id","split","scenario_label","nominal_snr_db")+CLASSIFIER_FEATURES)
            writer.writerows((r.group_id,r.split,r.label,r.nominal_snr_db,*r.features) for r in records)
        model_path=stage/"model.json"
        model_path.write_text(json.dumps(model.to_dict(),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        report.update(source="simulation",source_commit=source_commit,numpy=np.__version__,
                      scikit_learn=sklearn.__version__,config=asdict(config),
                      rows=len(records),dataset_sha256=_sha256(dataset),model_sha256=_sha256(model_path),
                      interpretation="scenario preset classification, not unique physical impairment identification")
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists():
            raise FileExistsError("experiment directory appeared during training")
        stage.replace(output)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--snr-db",nargs="+",type=float,default=DatasetConfig.snr_values)
    p.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=DatasetConfig.scenarios)
    p.add_argument("--repeats",type=int,default=30)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args(argv)
    config=DatasetConfig(snr_values=tuple(args.snr_db),scenarios=tuple(args.scenarios),
                         modulations=("BPSK",),codings=("none",),payload_sizes=(32,),
                         repeats=args.repeats,seed=args.seed)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before classifier training")
    print(f"Generating {config.group_count} independent sounding observations",flush=True)
    report=run_experiment(args.output,config,commit)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
