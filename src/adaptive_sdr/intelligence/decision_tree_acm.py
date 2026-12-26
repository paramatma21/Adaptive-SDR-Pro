"""Decision tree packet-success predictor and ACM controller (Phase 8.9)."""
import argparse
import csv
from dataclasses import asdict,dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.intelligence.acm_learning import CANDIDATE_FIELDS, LearnedACMController, training_rows, evaluate_learned
from adaptive_sdr.intelligence.threshold_acm import ACMProfile, SPLITS, read_trials, calibrate_thresholds, evaluate_controller
from adaptive_sdr.intelligence.channel_features import _sha256


@dataclass(frozen=True)
class PacketDecisionTree:
    """Portable numeric tree with independent training-group support in leaves."""
    left: tuple
    right: tuple
    feature: tuple
    threshold: tuple
    success_probability: tuple
    group_support: tuple

    def __post_init__(self):
        n=len(self.left)
        if n<1 or any(len(v)!=n for v in (self.right,self.feature,self.threshold,self.success_probability,self.group_support)):
            raise ValueError("invalid tree array lengths")
        incoming=np.zeros(n,dtype=int)
        for i,(a,b,k,t,p,s) in enumerate(zip(self.left,self.right,self.feature,self.threshold,
                                              self.success_probability,self.group_support)):
            if not math.isfinite(t) or not math.isfinite(p) or not 0<=p<=1 or type(s) is not int or s<0:
                raise ValueError("invalid tree threshold, probability or support")
            if a==b==-1:
                if k!=-2:
                    raise ValueError("invalid tree leaf")
            else:
                if any(type(v) is not int for v in (a,b,k)) or not i<a<n or not i<b<n or a==b or not 0<=k<len(CANDIDATE_FIELDS):
                    raise ValueError("invalid tree child or feature")
                incoming[a]+=1
                incoming[b]+=1
        if incoming[0]!=0 or np.any(incoming[1:]!=1):
            raise ValueError("tree contains disconnected or shared children")

    def leaves(self,features):
        # sklearn decision trees compare float32 input with stored thresholds.
        x=np.asarray(features,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=len(CANDIDATE_FIELDS) or not np.isfinite(x).all():
            raise ValueError("invalid candidate matrix")
        nodes=np.zeros(len(x),dtype=int)
        left,right=np.asarray(self.left),np.asarray(self.right)
        feature=np.asarray(self.feature)
        thresholds=np.asarray(self.threshold)
        while True:
            active=np.flatnonzero(left[nodes]!=-1)
            if not active.size:
                break
            old=nodes[active]
            nodes[active]=np.where(x[active,feature[old]]<=thresholds[old],left[old],right[old])
        return nodes

    def predict_scores(self,features):
        leaf=self.leaves(features)
        return np.asarray(self.success_probability)[leaf],np.asarray(self.group_support)[leaf]


def train_tree(trials,target_success=.9,min_groups=3,max_depth=8,min_samples_leaf=20,seed=42,bin_width_db=5.):
    from sklearn.tree import DecisionTreeClassifier
    if type(max_depth) is not int or max_depth<1 or type(min_samples_leaf) is not int or min_samples_leaf<1:
        raise ValueError("invalid tree dimensions")
    x,y,groups,weights,profiles,ranges=training_rows(trials,bin_width_db)
    tree=DecisionTreeClassifier(max_depth=max_depth,min_samples_leaf=min_samples_leaf,random_state=seed)
    tree.fit(x,y,sample_weight=weights)
    t=tree.tree_
    values=t.value[:,0,:]
    classes=list(tree.classes_)
    probabilities=values[:,classes.index(1)]/values.sum(axis=1) if 1 in classes else np.zeros(t.node_count)
    supports=[set() for _ in range(t.node_count)]
    for group,index in zip(groups,tree.apply(x)):
        supports[int(index)].add(str(group))
    model=PacketDecisionTree(tuple(int(v) for v in t.children_left),tuple(int(v) for v in t.children_right),
                             tuple(int(v) for v in t.feature),tuple(float(v) for v in t.threshold),
                             tuple(float(v) for v in probabilities),tuple(len(s) for s in supports))
    expected=tree.predict_proba(x)[:,classes.index(1)] if 1 in classes else np.zeros(len(x))
    np.testing.assert_array_equal(model.leaves(x),tree.apply(x))
    np.testing.assert_allclose(model.predict_scores(x)[0],expected,atol=1e-12,rtol=1e-12)
    return LearnedACMController(model,profiles,ranges,target_success,min_groups)


def controller_to_dict(controller):
    return dict(schema_version=1,model_type="decision_tree_acm",feature_names=list(CANDIDATE_FIELDS),
                score_calibration="uncalibrated",target_success=controller.target_success,
                min_groups=controller.min_groups,profiles=[asdict(p) for p in controller.profiles],
                quality_ranges=[dict(payload_bytes=k[0],sample_rate=k[1],lower_db=v[0],upper_db=v[1])
                                for k,v in sorted(controller.quality_ranges.items())],
                tree=asdict(controller.predictor))


def controller_from_dict(data):
    if data.get("schema_version")!=1 or data.get("model_type")!="decision_tree_acm" or data.get("feature_names")!=list(CANDIDATE_FIELDS):
        raise ValueError("decision tree model schema mismatch")
    keys=("left","right","feature","threshold","success_probability","group_support")
    tree=PacketDecisionTree(**{k:tuple(data["tree"][k]) for k in keys})
    profiles=tuple(ACMProfile(**p) for p in data["profiles"])
    ranges={}
    for r in data["quality_ranges"]:
        k=(r["payload_bytes"],r["sample_rate"])
        if k in ranges:
            raise ValueError("duplicate quality context")
        ranges[k]=(r["lower_db"],r["upper_db"])
    return LearnedACMController(tree,profiles,ranges,data["target_success"],data["min_groups"])


def run_experiment(input_csv,output_dir,source_commit,target_success=.9,min_groups=3,max_depth=8,
                   min_samples_leaf=20,seed=42,bin_width_db=5.,threshold_min_samples=3):
    import sklearn
    dest=Path(output_dir)
    if dest.exists():
        raise FileExistsError("decision tree output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    trials=read_trials(input_csv)
    controller=train_tree(trials,target_success,min_groups,max_depth,min_samples_leaf,seed,bin_width_db)
    baseline=calibrate_thresholds(trials,target_success,bin_width_db,threshold_min_samples)
    source_manifest=Path(input_csv).with_suffix(".manifest.json")
    provenance=json.loads(source_manifest.read_text(encoding="utf-8")) if source_manifest.exists() else {}
    report=dict(source="simulation",source_commit=source_commit,input_sha256=_sha256(input_csv),
                input_source_commit=provenance.get("source_commit"),numpy=np.__version__,scikit_learn=sklearn.__version__,
                feature_count=len(CANDIDATE_FIELDS),input_rows=len(trials),profiles=len(controller.profiles),
                fit_split="train",score_calibration="uncalibrated",target_success=target_success,
                min_groups=min_groups,max_depth=max_depth,min_samples_leaf=min_samples_leaf,seed=seed,
                quality_bin_width_db=bin_width_db,threshold_min_samples=threshold_min_samples,
                tree_nodes=len(controller.predictor.left),splits={},threshold_baseline={})
    decisions=[]
    for split in SPLITS:
        result=evaluate_learned(controller,trials,split)
        decisions.extend(result.pop("decisions"))
        report["splits"][split]=result
        comparison=evaluate_controller(baseline,trials,split)
        comparison.pop("decisions")
        report["threshold_baseline"][split]=comparison
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        model=stage/"model.json"
        model.write_text(json.dumps(controller_to_dict(controller),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        report["model_sha256"]=_sha256(model)
        with (stage/"decisions.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=("group_id","split","selected","detected","sinr_db",
                                               "predicted_success","support_groups","success","goodput_bps"))
            writer.writeheader()
            writer.writerows(decisions)
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("decision tree output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--target-success",type=float,default=.9)
    p.add_argument("--min-groups",type=int,default=3)
    p.add_argument("--max-depth",type=int,default=8)
    p.add_argument("--min-samples-leaf",type=int,default=20)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bin-width-db",type=float,default=5.)
    p.add_argument("--threshold-min-samples",type=int,default=3)
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before tree training")
    report=run_experiment(args.input,args.output,commit,args.target_success,args.min_groups,
                          args.max_depth,args.min_samples_leaf,args.seed,args.bin_width_db,args.threshold_min_samples)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
