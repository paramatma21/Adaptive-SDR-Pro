"""Group-bootstrapped Random Forest packet prediction for ACM (Phase 8.10).

Each tree samples independent training channel groups with replacement,
keeping all candidate outcomes in a sampled group together. Random feature
subsets decorrelate the trees. No row-wise out-of-bag reliability is claimed.
"""
import argparse
import csv
from dataclasses import asdict,dataclass
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.intelligence.acm_learning import CANDIDATE_FIELDS, LearnedACMController, training_rows, evaluate_learned
from adaptive_sdr.intelligence.decision_tree_acm import PacketDecisionTree, train_tree
from adaptive_sdr.intelligence.threshold_acm import ACMProfile, SPLITS, read_trials, calibrate_thresholds, evaluate_controller
from adaptive_sdr.intelligence.channel_features import _sha256


@dataclass(frozen=True)
class PacketRandomForest:
    """Numeric forest; prediction averages tree success probabilities.

    Support is the lower quartile of distinct in-bag groups in reached
    leaves, not the sum across trees. It is a conservative support heuristic.
    """
    trees: tuple

    def __post_init__(self):
        if not self.trees or any(not isinstance(t,PacketDecisionTree) for t in self.trees):
            raise ValueError("invalid or empty forest")

    def predict_scores(self,features):
        x=np.asarray(features,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=len(CANDIDATE_FIELDS) or not np.isfinite(x).all():
            raise ValueError("invalid candidate matrix")
        probabilities=[]
        counts=[]
        for tree in self.trees:
            p,n=tree.predict_scores(x)
            probabilities.append(p)
            counts.append(n)
        # Lower order statistic, without treating a repeated group as new evidence.
        support=np.quantile(np.asarray(counts),.25,axis=0,method="lower").astype(int)
        return np.clip(np.mean(probabilities,axis=0),0.,1.),support


def train_forest(trials,target_success=.9,min_groups=3,n_estimators=64,max_depth=8,
                 min_samples_leaf=20,seed=42,bin_width_db=5.):
    from sklearn.tree import DecisionTreeClassifier
    if any(type(v) is not int or v<1 for v in (n_estimators,max_depth,min_samples_leaf)):
        raise ValueError("invalid forest dimensions")
    if type(seed) is not int or seed<0:
        raise ValueError("invalid forest seed")
    x,y,groups,weights,profiles,ranges=training_rows(trials,bin_width_db)
    unique=np.unique(groups)
    indices={g:np.flatnonzero(groups==g) for g in unique}
    rng=np.random.default_rng(seed)
    models=[]
    reference=np.zeros(len(x))
    for _ in range(n_estimators):
        sampled=rng.choice(unique,size=len(unique),replace=True)
        # Bootstrap independent realizations, not individual candidate rows.
        selected=np.concatenate([indices[g] for g in sampled])
        tree=DecisionTreeClassifier(max_depth=max_depth,min_samples_leaf=min_samples_leaf,
                                    max_features="sqrt",random_state=int(rng.integers(0,2**31-1)))
        tree.fit(x[selected],y[selected],sample_weight=weights[selected])
        t=tree.tree_
        values=t.value[:,0,:]
        classes=list(tree.classes_)
        probability=values[:,classes.index(1)]/values.sum(axis=1) if 1 in classes else np.zeros(t.node_count)
        supports=[set() for _ in range(t.node_count)]
        for group,index in zip(groups[selected],tree.apply(x[selected])):
            supports[int(index)].add(str(group))
        portable=PacketDecisionTree(tuple(int(v) for v in t.children_left),tuple(int(v) for v in t.children_right),
                                    tuple(int(v) for v in t.feature),tuple(float(v) for v in t.threshold),
                                    tuple(float(v) for v in probability),tuple(len(s) for s in supports))
        np.testing.assert_array_equal(portable.leaves(x),tree.apply(x))
        expected=tree.predict_proba(x)[:,classes.index(1)] if 1 in classes else np.zeros(len(x))
        np.testing.assert_allclose(portable.predict_scores(x)[0],expected,atol=1e-12,rtol=1e-12)
        reference+=expected
        models.append(portable)
    model=PacketRandomForest(tuple(models))
    np.testing.assert_allclose(model.predict_scores(x)[0],reference/n_estimators,atol=1e-12,rtol=1e-12)
    return LearnedACMController(model,profiles,ranges,target_success,min_groups)


def controller_to_dict(controller):
    return dict(schema_version=1,model_type="group_bootstrap_random_forest_acm",feature_names=list(CANDIDATE_FIELDS),
                score_calibration="uncalibrated",support_method="lower_quartile_distinct_inbag_groups",
                target_success=controller.target_success,min_groups=controller.min_groups,
                profiles=[asdict(p) for p in controller.profiles],
                quality_ranges=[dict(payload_bytes=k[0],sample_rate=k[1],lower_db=v[0],upper_db=v[1])
                                for k,v in sorted(controller.quality_ranges.items())],
                trees=[asdict(t) for t in controller.predictor.trees])


def controller_from_dict(data):
    if data.get("schema_version")!=1 or data.get("model_type")!="group_bootstrap_random_forest_acm" or data.get("feature_names")!=list(CANDIDATE_FIELDS) or data.get("support_method")!="lower_quartile_distinct_inbag_groups":
        raise ValueError("random forest model schema mismatch")
    keys=("left","right","feature","threshold","success_probability","group_support")
    model=PacketRandomForest(tuple(PacketDecisionTree(**{k:tuple(t[k]) for k in keys}) for t in data["trees"]))
    profiles=tuple(ACMProfile(**p) for p in data["profiles"])
    ranges={}
    for r in data["quality_ranges"]:
        key=(r["payload_bytes"],r["sample_rate"])
        if key in ranges:
            raise ValueError("duplicate quality context")
        ranges[key]=(r["lower_db"],r["upper_db"])
    return LearnedACMController(model,profiles,ranges,data["target_success"],data["min_groups"])


def run_experiment(input_csv,output_dir,source_commit,target_success=.9,min_groups=3,n_estimators=64,
                   max_depth=8,min_samples_leaf=20,seed=42,bin_width_db=5.,threshold_min_samples=3):
    import sklearn
    dest=Path(output_dir)
    if dest.exists():
        raise FileExistsError("random forest output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    trials=read_trials(input_csv)
    forest=train_forest(trials,target_success,min_groups,n_estimators,max_depth,min_samples_leaf,seed,bin_width_db)
    tree=train_tree(trials,target_success,min_groups,max_depth,min_samples_leaf,seed,bin_width_db)
    baseline=calibrate_thresholds(trials,target_success,bin_width_db,threshold_min_samples)
    source_manifest=Path(input_csv).with_suffix(".manifest.json")
    provenance=json.loads(source_manifest.read_text(encoding="utf-8")) if source_manifest.exists() else {}
    report=dict(source="simulation",source_commit=source_commit,input_sha256=_sha256(input_csv),
                input_source_commit=provenance.get("source_commit"),numpy=np.__version__,scikit_learn=sklearn.__version__,
                feature_count=len(CANDIDATE_FIELDS),input_rows=len(trials),profiles=len(forest.profiles),
                fit_split="train",score_calibration="uncalibrated",target_success=target_success,
                min_groups=min_groups,n_estimators=n_estimators,max_depth=max_depth,min_samples_leaf=min_samples_leaf,
                max_features="sqrt",bootstrap="independent_channel_groups",seed=seed,
                quality_bin_width_db=bin_width_db,threshold_min_samples=threshold_min_samples,
                tree_nodes=sum(len(t.left) for t in forest.predictor.trees),
                splits={},decision_tree_baseline={},threshold_baseline={})
    decisions=[]
    for split in SPLITS:
        result=evaluate_learned(forest,trials,split)
        decisions.extend(result.pop("decisions"))
        report["splits"][split]=result
        comparison=evaluate_learned(tree,trials,split)
        comparison.pop("decisions")
        report["decision_tree_baseline"][split]=comparison
        comparison=evaluate_controller(baseline,trials,split)
        comparison.pop("decisions")
        report["threshold_baseline"][split]=comparison
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        model=stage/"model.json"
        model.write_text(json.dumps(controller_to_dict(forest),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        report["model_sha256"]=_sha256(model)
        with (stage/"decisions.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=("group_id","split","selected","detected","sinr_db",
                                               "predicted_success","support_groups","success","goodput_bps"))
            writer.writeheader()
            writer.writerows(decisions)
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("random forest output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--target-success",type=float,default=.9)
    p.add_argument("--min-groups",type=int,default=3)
    p.add_argument("--n-estimators",type=int,default=64)
    p.add_argument("--max-depth",type=int,default=8)
    p.add_argument("--min-samples-leaf",type=int,default=20)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bin-width-db",type=float,default=5.)
    p.add_argument("--threshold-min-samples",type=int,default=3)
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before forest training")
    report=run_experiment(args.input,args.output,commit,args.target_success,args.min_groups,
                          args.n_estimators,args.max_depth,args.min_samples_leaf,args.seed,args.bin_width_db,
                          args.threshold_min_samples)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
