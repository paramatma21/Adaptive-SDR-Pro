"""Gradient-boosted packet-success prediction for ACM (Phase 8.11).

Training requires XGBoost in asdr-ai. The validated numeric inference
format uses only NumPy, preserving the separate SDR environment.
"""
import argparse
import csv
from dataclasses import asdict,dataclass,replace
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.intelligence.acm_learning import CANDIDATE_FIELDS, LearnedACMController, training_rows, evaluate_learned
from adaptive_sdr.intelligence.decision_tree_acm import train_tree
from adaptive_sdr.intelligence.random_forest_acm import train_forest
from adaptive_sdr.intelligence.threshold_acm import ACMProfile,SPLITS,read_trials,calibrate_thresholds,evaluate_controller
from adaptive_sdr.intelligence.channel_features import _sha256


@dataclass(frozen=True)
class BoostTree:
    node_ids: tuple
    yes: tuple
    no: tuple
    feature: tuple
    threshold: tuple
    leaf_value: tuple
    group_support: tuple

    def __post_init__(self):
        n=len(self.node_ids)
        if not n or self.node_ids[0]!=0 or len(set(self.node_ids))!=n or any(type(i) is not int or i<0 for i in self.node_ids):
            raise ValueError("invalid boosted node IDs")
        if any(len(v)!=n for v in (self.yes,self.no,self.feature,self.threshold,self.leaf_value,self.group_support)):
            raise ValueError("invalid boosted tree arrays")
        incoming=np.zeros(n,dtype=int)
        for i,(a,b,k,t,v,s) in enumerate(zip(self.yes,self.no,self.feature,self.threshold,self.leaf_value,self.group_support)):
            if any(type(z) is not int for z in (a,b,k,s)) or s<0 or not math.isfinite(t) or not math.isfinite(v):
                raise ValueError("invalid boosted node")
            if a==b==-1:
                if k!=-1:
                    raise ValueError("invalid boosted leaf")
            else:
                if not i<a<n or not i<b<n or a==b or not 0<=k<len(CANDIDATE_FIELDS):
                    raise ValueError("invalid boosted split")
                incoming[a]+=1
                incoming[b]+=1
        if incoming[0] or np.any(incoming[1:]!=1):
            raise ValueError("cycle or disconnected tree")

    def leaves(self,features):
        x=np.asarray(features,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=len(CANDIDATE_FIELDS) or not np.isfinite(x).all():
            raise ValueError("invalid candidate matrix")
        nodes=np.zeros(len(x),dtype=int)
        yes,no,f=np.asarray(self.yes),np.asarray(self.no),np.asarray(self.feature)
        thresholds=np.asarray(self.threshold,dtype=np.float32)
        while True:
            active=np.flatnonzero(yes[nodes]!=-1)
            if not len(active):
                break
            old=nodes[active]
            # XGBoost routes numerical values strictly below split_condition to yes.
            nodes[active]=np.where(x[active,f[old]]<thresholds[old],yes[old],no[old])
        return nodes


def parse_boost_tree(tree_json):
    """Parse a numeric XGBoost JSON tree dump, no executable deserialization."""
    root=json.loads(tree_json) if isinstance(tree_json,str) else tree_json
    nodes={}
    def visit(node):
        node_id=node["nodeid"]
        if type(node_id) is not int or node_id<0 or node_id in nodes:
            raise ValueError("duplicate or invalid boosted node ID")
        nodes[node_id]=node
        for child in node.get("children",()):
            visit(child)
    visit(root)
    ids=tuple(sorted(nodes))
    pos={node_id:i for i,node_id in enumerate(ids)}
    fieldmap={name:i for i,name in enumerate(CANDIDATE_FIELDS)}
    yes=[];no=[];feature=[];threshold=[];value=[]
    for node_id in ids:
        node=nodes[node_id]
        if "leaf" in node:
            if node.get("children"):
                raise ValueError("leaf has children")
            yes.append(-1);no.append(-1);feature.append(-1);threshold.append(0.);value.append(float(node["leaf"]))
        else:
            name=node["split"]
            if name in fieldmap:
                f=fieldmap[name]
            elif isinstance(name,str) and name.startswith("f") and name[1:].isdigit():
                f=int(name[1:])
            else:
                raise ValueError("unknown boosted split feature")
            a,b=node["yes"],node["no"]
            if node.get("missing") not in (a,b) or {c["nodeid"] for c in node.get("children",())}!={a,b}:
                raise ValueError("invalid boosted split children")
            yes.append(pos[a]);no.append(pos[b]);feature.append(f)
            threshold.append(float(node["split_condition"]));value.append(0.)
    return BoostTree(ids,tuple(yes),tuple(no),tuple(feature),tuple(threshold),tuple(value),(0,)*len(ids))


@dataclass(frozen=True)
class PacketXGBoost:
    trees: tuple
    base_margin: float=0.

    def __post_init__(self):
        if not self.trees or any(not isinstance(t,BoostTree) for t in self.trees) or self.base_margin!=0.:
            raise ValueError("invalid binary boosted model")

    def margins_and_support(self,features):
        x=np.asarray(features,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=len(CANDIDATE_FIELDS) or not np.isfinite(x).all():
            raise ValueError("invalid candidate matrix")
        margin=np.full(len(x),self.base_margin,dtype=np.float32)
        support=[]
        for tree in self.trees:
            leaf=tree.leaves(x)
            margin+=np.asarray(tree.leaf_value,dtype=np.float32)[leaf]
            support.append(np.asarray(tree.group_support)[leaf])
        if not np.isfinite(margin).all():
            raise ValueError("nonfinite boosted margin")
        n=np.quantile(support,.25,axis=0,method="lower").astype(int)
        return margin,n

    def predict_scores(self,features):
        margin,support=self.margins_and_support(features)
        probability=1/(1+np.exp(-np.clip(margin.astype(float),-700.,700.)))
        return probability,support


def fit_xgboost(trials,target_success=.9,min_groups=3,rounds=120,max_depth=4,
                learning_rate=.12,seed=42,bin_width_db=5.):
    import xgboost as xgb
    if type(rounds) is not int or rounds<1 or type(max_depth) is not int or max_depth<1:
        raise ValueError("invalid booster dimensions")
    if not math.isfinite(learning_rate) or not 0<learning_rate<=1 or type(seed) is not int or seed<0:
        raise ValueError("invalid booster training parameters")
    x,y,groups,weights,profiles,ranges=training_rows(trials,bin_width_db)
    d=xgb.DMatrix(x,label=y,weight=weights,feature_names=list(CANDIDATE_FIELDS),nthread=1)
    # base_score=.5 explicitly disables automatic prior estimation, so the
    # binary logistic margin starts at logit(.5)=0 for portable inference.
    params=dict(objective="binary:logistic",base_score=.5,tree_method="hist",device="cpu",
                max_depth=max_depth,eta=learning_rate,min_child_weight=.05,reg_lambda=.5,
                subsample=1.,colsample_bytree=.8,seed=seed,nthread=1)
    booster=xgb.train(params,d,num_boost_round=rounds)
    dumps=booster.get_dump(dump_format="json")
    if len(dumps)!=rounds:
        raise ValueError("unexpected boosted tree count")
    native_leaves=np.asarray(booster.predict(d,pred_leaf=True)).reshape(len(x),rounds)
    trees=[]
    for i,dump in enumerate(dumps):
        tree=parse_boost_tree(dump)
        leaf=tree.leaves(x)
        np.testing.assert_array_equal(np.asarray(tree.node_ids)[leaf],native_leaves[:,i])
        groups_by_node=[set() for _ in tree.node_ids]
        for g,k in zip(groups,leaf):
            groups_by_node[int(k)].add(str(g))
        trees.append(replace(tree,group_support=tuple(len(v) for v in groups_by_node)))
    model=PacketXGBoost(tuple(trees))
    margin,support=model.margins_and_support(x)
    np.testing.assert_allclose(margin,booster.predict(d,output_margin=True),atol=2e-5,rtol=2e-5)
    np.testing.assert_allclose(model.predict_scores(x)[0],booster.predict(d),atol=2e-6,rtol=2e-6)
    return LearnedACMController(model,profiles,ranges,target_success,min_groups),booster


def train_xgboost(trials,**kwargs):
    return fit_xgboost(trials,**kwargs)[0]


def controller_to_dict(controller):
    return dict(schema_version=1,model_type="xgboost_acm",feature_names=list(CANDIDATE_FIELDS),
                score_calibration="uncalibrated",support_method="lower_quartile_distinct_training_groups",
                base_margin=controller.predictor.base_margin,target_success=controller.target_success,
                min_groups=controller.min_groups,profiles=[asdict(p) for p in controller.profiles],
                quality_ranges=[dict(payload_bytes=k[0],sample_rate=k[1],lower_db=v[0],upper_db=v[1])
                                for k,v in sorted(controller.quality_ranges.items())],
                trees=[asdict(t) for t in controller.predictor.trees])


def controller_from_dict(data):
    if data.get("schema_version")!=1 or data.get("model_type")!="xgboost_acm" or data.get("feature_names")!=list(CANDIDATE_FIELDS) or data.get("support_method")!="lower_quartile_distinct_training_groups":
        raise ValueError("boosted model schema mismatch")
    keys=("node_ids","yes","no","feature","threshold","leaf_value","group_support")
    trees=tuple(BoostTree(**{k:tuple(t[k]) for k in keys}) for t in data["trees"])
    model=PacketXGBoost(trees,data["base_margin"])
    profiles=tuple(ACMProfile(**p) for p in data["profiles"])
    ranges={}
    for r in data["quality_ranges"]:
        key=(r["payload_bytes"],r["sample_rate"])
        if key in ranges:
            raise ValueError("duplicate quality context")
        ranges[key]=(r["lower_db"],r["upper_db"])
    return LearnedACMController(model,profiles,ranges,data["target_success"],data["min_groups"])


def run_experiment(input_csv,output_dir,source_commit,target_success=.9,min_groups=3,rounds=120,
                   max_depth=4,learning_rate=.12,seed=42,bin_width_db=5.,threshold_min_samples=3):
    import xgboost
    import sklearn
    dest=Path(output_dir)
    if dest.exists():
        raise FileExistsError("XGBoost output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    trials=read_trials(input_csv)
    controller,native=fit_xgboost(trials,target_success,min_groups,rounds,max_depth,learning_rate,seed,bin_width_db)
    forest=train_forest(trials,target_success,min_groups,seed=seed,bin_width_db=bin_width_db)
    tree=train_tree(trials,target_success,min_groups,seed=seed,bin_width_db=bin_width_db)
    threshold=calibrate_thresholds(trials,target_success,bin_width_db,threshold_min_samples)
    source_manifest=Path(input_csv).with_suffix(".manifest.json")
    provenance=json.loads(source_manifest.read_text(encoding="utf-8")) if source_manifest.exists() else {}
    report=dict(source="simulation",source_commit=source_commit,input_sha256=_sha256(input_csv),
                input_source_commit=provenance.get("source_commit"),numpy=np.__version__,scikit_learn=sklearn.__version__,
                xgboost=xgboost.__version__,feature_count=len(CANDIDATE_FIELDS),input_rows=len(trials),
                profiles=len(controller.profiles),fit_split="train",score_calibration="uncalibrated",
                target_success=target_success,min_groups=min_groups,rounds=rounds,max_depth=max_depth,
                learning_rate=learning_rate,seed=seed,tree_method="hist",device="cpu",
                subsample=1.,colsample_bytree=.8,reg_lambda=.5,min_child_weight=.05,
                quality_bin_width_db=bin_width_db,threshold_min_samples=threshold_min_samples,
                comparator_settings=dict(decision_tree_max_depth=8,decision_tree_min_leaf=20,
                                         random_forest_trees=64,random_forest_max_depth=8,random_forest_min_leaf=20),
                tree_nodes=sum(len(t.node_ids) for t in controller.predictor.trees),
                splits={},decision_tree_baseline={},random_forest_baseline={},threshold_baseline={})
    decisions=[]
    for split in SPLITS:
        m=evaluate_learned(controller,trials,split)
        decisions.extend(m.pop("decisions"))
        report["splits"][split]=m
        for name,predictor in (("decision_tree_baseline",tree),("random_forest_baseline",forest)):
            other=evaluate_learned(predictor,trials,split)
            other.pop("decisions")
            report[name][split]=other
        other=evaluate_controller(threshold,trials,split)
        other.pop("decisions")
        report["threshold_baseline"][split]=other
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        model=stage/"model.json"
        model.write_text(json.dumps(controller_to_dict(controller),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        native_path=stage/"native_xgboost.json"
        native.save_model(str(native_path))
        report["model_sha256"]=_sha256(model)
        report["native_model_sha256"]=_sha256(native_path)
        with (stage/"decisions.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=("group_id","split","selected","detected","sinr_db",
                                               "predicted_success","support_groups","success","goodput_bps"))
            writer.writeheader()
            writer.writerows(decisions)
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("XGBoost output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--target-success",type=float,default=.9)
    p.add_argument("--min-groups",type=int,default=3)
    p.add_argument("--rounds",type=int,default=120)
    p.add_argument("--max-depth",type=int,default=4)
    p.add_argument("--learning-rate",type=float,default=.12)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bin-width-db",type=float,default=5.)
    p.add_argument("--threshold-min-samples",type=int,default=3)
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before boosted training")
    report=run_experiment(args.input,args.output,commit,args.target_success,args.min_groups,args.rounds,
                          args.max_depth,args.learning_rate,args.seed,args.bin_width_db,args.threshold_min_samples)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
