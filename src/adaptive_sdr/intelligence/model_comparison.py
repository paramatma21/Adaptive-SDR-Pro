"""Phase 8.16: compare frozen ACM/AMR artifacts, calibrate on validation only.

All held-out metrics are computed after validation selection. Numeric JSON
models remain portable; no untrusted joblib or pickle is loaded.
"""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.intelligence import decision_tree_acm, random_forest_acm, xgboost_acm, ann_acm, rl_acm
from adaptive_sdr.intelligence.acm_learning import (
    CANDIDATE_FIELDS, candidate_vector, LearnedACMController, evaluate_learned)
from adaptive_sdr.intelligence.threshold_acm import (
    SPLITS, ThresholdController, calibrate_thresholds, evaluate_controller, read_trials, validate_trials)
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.score_calibration import ScoreCalibrator, fit_calibrator, probability_metrics
from adaptive_sdr.intelligence.cnn_iq import WINDOWS, MODES, iq_tensor, model_from_dict as cnn_from_dict, model_to_dict as cnn_to_dict
from adaptive_sdr.intelligence.recurrent_iq import load_cnn_run, model_from_dict as rnn_from_dict, model_to_dict as rnn_to_dict
from adaptive_sdr.intelligence.modulation_recognition import (
    AMR_FIELDS, AMRObservation, amr_features, amr_vector, train_amr)

ACM_READERS = {
    "decision_tree": ("decision_tree_acm",decision_tree_acm.controller_from_dict),
    "random_forest": ("group_bootstrap_random_forest_acm",random_forest_acm.controller_from_dict),
    "xgboost": ("xgboost_acm",xgboost_acm.controller_from_dict),
    "ann": ("ann_acm",ann_acm.controller_from_dict),
    "rl": ("contextual_bandit_acm",rl_acm.controller_from_dict),
}
ACM_TYPES = {v[0]:k for k,v in ACM_READERS.items()}
PAYLOAD = CANDIDATE_FIELDS.index("payload_bytes")
RATE = CANDIDATE_FIELDS.index("sample_rate")
OFFERED = CANDIDATE_FIELDS.index("offered_bps")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def _verified_json(path,expected_hash):
    if not isinstance(expected_hash,str) or _sha256(path)!=expected_hash:
        raise ValueError(f"artifact hash mismatch: {path}")
    return _json(path)


def _reports(root):
    """Newest report first; ignore other generated result folders."""
    items=[]
    for path in Path(root).glob("*/report.json"):
        report=_json(path)
        items.append((path.parent,report,path.stat().st_mtime_ns))
    return [(p,r) for p,r,_ in sorted(items,key=lambda a:(a[2],str(a[0])),reverse=True)]


def find_acm_artifacts(reports,dataset_sha):
    result={}
    for path,report in reports:
        if report.get("input_sha256")!=dataset_sha or report.get("fit_split")!="train":
            continue
        model_path=path/"model.json"
        if not model_path.is_file():
            continue
        model=_json(model_path)
        name=ACM_TYPES.get(model.get("model_type"))
        if name is None or name in result:
            continue
        data=_verified_json(model_path,report.get("model_sha256"))
        result[name]=(path,report,data)
    missing=set(ACM_READERS)-set(result)
    if missing:
        raise ValueError("missing matching ACM runs: "+", ".join(sorted(missing)))
    return result


def find_amr_artifacts(reports,domain):
    for path,report in reports:
        if report.get("model_type")!="iq_recurrent_comparison" or report.get("domain")!=domain:
            continue
        for cnn_path,cnn in reports:
            if (cnn.get("model_type")=="iq_cnn" and cnn.get("domain")==domain
                    and cnn.get("dataset_sha256")==report.get("input_dataset_sha256")
                    and cnn.get("model_sha256")==report.get("input_cnn_sha256")
                    and _sha256(cnn_path/"report.json")==report.get("input_report_sha256")):
                return cnn_path,path,report
    raise ValueError(f"missing matching CNN and recurrent runs for {domain}")


class CalibratedPredictor:
    def __init__(self,base,calibrator,min_groups):
        if calibrator.kind!="binary":
            raise ValueError("ACM requires binary calibration")
        self.base,self.calibrator,self.min_groups=base,calibrator,min_groups

    def predict_scores(self,x):
        p,n=self.base.predict_scores(x)
        p,n=np.asarray(p,dtype=float).copy(),np.asarray(n)
        supported=n>=self.min_groups
        p[supported]=self.calibrator.transform(p[supported])
        return p,n


class CalibratedBanditPredictor(CalibratedPredictor):
    def scores(self,x):
        p,n=self.predict_scores(x)
        q=np.zeros(len(p),dtype=float)
        for i,row in enumerate(np.asarray(x)):
            rate=self.base._rates.get((int(row[PAYLOAD]),float(row[RATE])))
            if rate is not None and n[i]>0:
                q[i]=p[i]*row[OFFERED]/rate-(1-p[i])*self.base.failure_penalty
        return p,n,q


def calibrated_controller(base,calibrator):
    if isinstance(base,rl_acm.BanditACMController):
        predictor=CalibratedBanditPredictor(base.predictor,calibrator,base.min_groups)
        cls=rl_acm.BanditACMController
    else:
        predictor=CalibratedPredictor(base.predictor,calibrator,base.min_groups)
        cls=LearnedACMController
    return cls(predictor,base.profiles,base.quality_ranges,base.target_success,base.min_groups)


def _eligible_scores(base,trials,split):
    rows=[]
    for t in trials:
        bounds=base.quality_ranges.get(t.profile.context)
        if (t.split==split and t.detected and bounds is not None
                and bounds[0]<=t.sinr_db<bounds[1]):
            rows.append(t)
    if not rows:
        return np.empty(0),np.empty(0,dtype=int),np.empty(0,dtype=str)
    p,n=base.predictor.predict_scores(np.stack([candidate_vector(t.features,t.profile) for t in rows]))
    mask=np.asarray(n)>=base.min_groups
    return (np.asarray(p)[mask],np.asarray([t.success for t in rows],dtype=int)[mask],
            np.asarray([t.group_id for t in rows])[mask])


def choose_acm(validation,target_success,min_attempts):
    """Rank on validation only, prefer simpler/raw on an exact tie."""
    if type(min_attempts) is not int or min_attempts<1:
        raise ValueError("invalid selection support")
    order={name:i for i,name in enumerate(validation)}
    rank=sorted(validation,key=lambda k:(-validation[k]["mean_group_goodput_bps"],
                -validation[k]["delivery_rate"],order[k]))
    eligible=[k for k in rank if validation[k]["attempted"]>=min_attempts
              and validation[k]["attempted_success_rate"] is not None
              and validation[k]["attempted_success_rate"]>=target_success]
    return dict(selected=eligible[0] if eligible else None,validation_rank=rank,
                eligible=eligible,selection_split="validation",min_validation_attempts=min_attempts,
                target_success=target_success)


def load_acm_selection(bundle,variant=None):
    """Recover a frozen raw/calibrated controller from the portable bundle."""
    if bundle.get("schema_version")!=1 or bundle.get("model_type")!="acm_comparison_bundle":
        raise ValueError("ACM bundle schema mismatch")
    variant=bundle["selection"]["selected"] if variant is None else variant
    if variant is None:
        raise ValueError("no validation-eligible ACM controller")
    if variant=="threshold":
        return ThresholdController.from_dict(bundle["threshold"])
    name,mode=variant.rsplit(":",1)
    if name not in ACM_READERS or mode not in ("raw","calibrated"):
        raise ValueError("unknown ACM variant")
    base=ACM_READERS[name][1](bundle["models"][name]["model"])
    if mode=="raw":
        return base
    return calibrated_controller(base,ScoreCalibrator(**bundle["models"][name]["calibrator"]))


def compare_acm(trials,artifacts,target_success=.9,min_groups=3,min_validation_attempts=3):
    validate_trials(trials)
    expected_profiles={t.profile for t in trials if t.split=="train"}
    threshold=calibrate_thresholds(trials,target_success,5.,min_groups)
    controllers={"threshold":threshold}
    bundle=dict(schema_version=1,model_type="acm_comparison_bundle",threshold=threshold.to_dict(),models={})
    info={}
    for name,(kind,read) in ACM_READERS.items():
        path,prior,data=artifacts[name]
        base=read(data)
        if (set(base.profiles)!=expected_profiles or base.target_success!=target_success
                or base.min_groups!=min_groups or prior.get("input_rows")!=len(trials)
                or prior.get("fit_split")!="train"):
            raise ValueError(f"ACM profile, row, fit split or reliability settings mismatch: {name}")
        p,y,g=_eligible_scores(base,trials,"validation")
        cal,metrics=fit_calibrator(p,y,g,"binary",min_groups)
        controllers[name+":raw"]=base
        controllers[name+":calibrated"]=calibrated_controller(base,cal)
        bundle["models"][name]=dict(model=data,calibrator=asdict(cal))
        info[name]=dict(source_run=str(path.name),source_commit=prior.get("source_commit"),
                        model_sha256=prior.get("model_sha256"),calibration=metrics,parameters=asdict(cal))
    def evaluate(k,split):
        c=controllers[k]
        m=evaluate_controller(c,trials,split) if k=="threshold" else evaluate_learned(c,trials,split)
        m.pop("decisions")
        return m
    # Selection is finalized before computing test results.
    validation={k:evaluate(k,"validation") for k in controllers}
    selection=choose_acm(validation,target_success,min_validation_attempts)
    bundle["selection"]=selection
    test={k:evaluate(k,"test") for k in controllers}
    for name in ACM_READERS:
        raw=controllers[name+":raw"]
        p,y,g=_eligible_scores(raw,trials,"test")
        cal=ScoreCalibrator(**bundle["models"][name]["calibrator"])
        info[name]["test_probability_metrics"]=dict(raw=probability_metrics(p,y,g,"binary"),
            calibrated=probability_metrics(cal.transform(p),y,g,"binary"))
    return dict(selection=selection,validation=validation,test=test,models=info),bundle


class PortableAMRForest:
    """Numeric multiclass Extra Trees model, only trusted local fit exported."""
    def __init__(self,domain,classes,trees):
        self.domain,self.classes=domain,tuple(classes)
        if (domain not in WINDOWS or len(self.classes)<2 or self.classes!=tuple(sorted(set(self.classes)))
                or any(c not in MODES[domain] for c in self.classes)):
            raise ValueError("invalid AMR forest schema")
        self.trees=[]
        for t in trees:
            left,right,feature=(np.asarray(t[k]) for k in ("left","right","feature"))
            threshold=np.asarray(t["threshold"],dtype=float)
            values=np.asarray(t["probabilities"],dtype=float)
            n=len(left)
            if (not n or any(a.shape!=(n,) or a.dtype.kind not in "iu" for a in (left,right,feature))
                    or threshold.shape!=(n,) or values.shape!=(n,len(self.classes))
                    or not np.isfinite(threshold).all() or not np.isfinite(values).all()
                    or np.any((values<0)|(values>1))):
                raise ValueError("invalid AMR tree arrays")
            incoming=np.zeros(n,dtype=int)
            for i,(a,b,k) in enumerate(zip(left,right,feature)):
                if a==b==-1:
                    if k!=-2 or not np.isclose(values[i].sum(),1.):
                        raise ValueError("invalid AMR tree leaf")
                else:
                    if not i<a<n or not i<b<n or a==b or not 0<=k<len(AMR_FIELDS):
                        raise ValueError("invalid AMR tree split")
                    incoming[a]+=1
                    incoming[b]+=1
            if incoming[0]!=0 or np.any(incoming[1:]!=1):
                raise ValueError("invalid AMR tree structure")
            self.trees.append((left,right,feature,threshold,values))
        if not self.trees:
            raise ValueError("empty AMR forest")

    @classmethod
    def from_native(cls,model,domain):
        trees=[]
        for estimator in model.estimators_:
            t=estimator.tree_
            v=t.value[:,0,:].astype(float)
            v=v/v.sum(axis=1,keepdims=True)
            v[t.children_left!=-1]=0.
            trees.append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),
                              feature=t.feature.tolist(),threshold=t.threshold.tolist(),probabilities=v.tolist()))
        return cls(domain,tuple(str(c) for c in model.classes_),trees)

    def to_dict(self):
        keys=("left","right","feature","threshold","probabilities")
        return dict(schema_version=1,model_type="amr_extra_trees",domain=self.domain,
                    classes=list(self.classes),feature_names=list(AMR_FIELDS),
                    trees=[{k:a.tolist() for k,a in zip(keys,t)} for t in self.trees])

    @classmethod
    def from_dict(cls,data):
        if (data.get("schema_version")!=1 or data.get("model_type")!="amr_extra_trees"
                or data.get("feature_names")!=list(AMR_FIELDS)):
            raise ValueError("AMR forest schema mismatch")
        return cls(data["domain"],data["classes"],data["trees"])

    def predict_proba(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=len(AMR_FIELDS) or not np.isfinite(x).all():
            raise ValueError("invalid AMR feature matrix")
        out=np.zeros((len(x),len(self.classes)))
        for left,right,feature,threshold,prob in self.trees:
            ids=np.zeros(len(x),dtype=int)
            while True:
                active=np.flatnonzero(left[ids]!=-1)
                if not len(active):
                    break
                node=ids[active]
                ids[active]=np.where(x[active,feature[node]]<=threshold[node],left[node],right[node])
            out+=prob[ids]
        return out/len(self.trees)


def _amr_probs(model,records,kind,domain):
    rows=[r for r in records if r.samples is not None]
    if not rows:
        return np.empty((0,len(model.classes)))
    x=np.stack([amr_vector(amr_features(r.samples)) if kind=="extra_trees" else iq_tensor(r.samples,domain)
                for r in rows])
    return model.predict_proba(x)


def _amr_metrics(p,records,classes):
    from sklearn.metrics import confusion_matrix,f1_score
    rows=[r for r in records if r.samples is not None]
    y=np.asarray([classes.index(r.label) for r in rows],dtype=int)
    groups=np.asarray([r.group_id for r in rows])
    pred=p.argmax(axis=1)
    correct=int(np.sum(pred==y))
    return dict(total=len(records),accepted=len(rows),rejected=len(records)-len(rows),
                coverage=len(rows)/len(records),accuracy=correct/len(rows) if rows else None,
                end_to_end_correct=correct/len(records),
                macro_f1=float(f1_score(y,pred,labels=range(len(classes)),average="macro",zero_division=0)) if rows else None,
                confusion_matrix=confusion_matrix(y,pred,labels=range(len(classes))).tolist(),
                probability=probability_metrics(p,y,groups,"multiclass"))


def compare_amr(cnn_path,rnn_path,prior,domain,min_groups=3):
    records,cnn,cnn_report=load_cnn_run(cnn_path,domain)
    if (prior["input_dataset_sha256"]!=cnn_report["dataset_sha256"]
            or prior["input_cnn_sha256"]!=cnn_report["model_sha256"]
            or prior.get("input_report_sha256")!=_sha256(cnn_path/"report.json")
            or prior.get("fit_split")!="train" or prior.get("classes")!=list(cnn.classes)
            or prior.get("rows")!=len(records)):
        raise ValueError("recurrent input provenance mismatch")
    reference=[AMRObservation(r.group_id,r.split,r.label,r.nominal_snr_db,r.scenario,
                  tuple(amr_vector(amr_features(r.samples))) if r.samples is not None else None) for r in records]
    native,_=train_amr(reference,domain,cnn_report["config"]["seed"])
    forest=PortableAMRForest.from_native(native,domain)
    training=np.asarray([r.features for r in reference if r.split=="train" and r.features is not None])
    np.testing.assert_allclose(forest.predict_proba(training),native.predict_proba(training),atol=1e-10,rtol=1e-10)
    models={"extra_trees":forest,"cnn":cnn}
    hashes={"cnn":cnn_report["model_sha256"]}
    for kind in ("lstm","gru"):
        hashes[kind]=prior["models"][kind]["model_sha256"]
        model=rnn_from_dict(_verified_json(rnn_path/(kind+"_model.json"),hashes[kind]))
        if model.domain!=domain or model.classes!=cnn.classes or model.kind!=kind:
            raise ValueError("recurrent model domain/class mismatch")
        models[kind]=model
    if forest.classes!=cnn.classes:
        raise ValueError("AMR forest class order mismatch")
    classes=cnn.classes
    val=[r for r in records if r.split=="validation"]
    y=np.asarray([classes.index(r.label) for r in val if r.samples is not None],dtype=int)
    g=np.asarray([r.group_id for r in val if r.samples is not None])
    calibration={}
    validation={}
    calibrators={}
    for k,m in models.items():
        p=_amr_probs(m,val,k,domain)
        cal,info=fit_calibrator(p,y,g,"multiclass",min_groups)
        calibrators[k]=cal
        calibration[k]=dict(parameters=asdict(cal),**info)
        validation[k]=dict(raw=_amr_metrics(p,val,classes),calibrated=_amr_metrics(cal.transform(p),val,classes))
    rank=sorted(models,key=lambda k:(-validation[k]["calibrated"]["end_to_end_correct"],
                 -(validation[k]["calibrated"]["macro_f1"] or 0.),
                 validation[k]["calibrated"]["probability"]["log_loss"] if len(y) else math.inf))
    selected=rank[0] if len(set(g))>=min_groups else None
    # Test results cannot influence the above choice.
    test_records=[r for r in records if r.split=="test"]
    test={}
    for k,m in models.items():
        p=_amr_probs(m,test_records,k,domain)
        test[k]=dict(raw=_amr_metrics(p,test_records,classes),
                     calibrated=_amr_metrics(calibrators[k].transform(p),test_records,classes))
    data=None
    if selected is not None:
        m=models[selected]
        data=m.to_dict() if selected=="extra_trees" else cnn_to_dict(m) if selected=="cnn" else rnn_to_dict(m)
    bundle=dict(schema_version=1,model_type="amr_selection",domain=domain,selected=selected,
                classes=list(classes),model=data,calibrator=asdict(calibrators[selected]) if selected else None)
    return dict(domain=domain,source_cnn_run=cnn_path.name,source_recurrent_run=rnn_path.name,
                dataset_sha256=cnn_report["dataset_sha256"],model_hashes=hashes,selection_split="validation",
                validation_groups=len(set(g)),selected=selected,validation_rank=rank,
                calibration=calibration,validation=validation,test=test),bundle


def classify_selected_amr(bundle,samples,domain):
    if bundle.get("schema_version")!=1 or bundle.get("model_type")!="amr_selection" or bundle.get("domain")!=domain:
        raise ValueError("AMR selection schema/domain mismatch")
    selected=bundle.get("selected")
    if selected is None:
        raise ValueError("no validation-eligible AMR model")
    data=bundle["model"]
    x=iq_tensor(samples,domain)
    if selected=="extra_trees":
        model=PortableAMRForest.from_dict(data)
        p=model.predict_proba(amr_vector(amr_features(samples))[None])
    elif selected=="cnn":
        model=cnn_from_dict(data)
        p=model.predict_proba(x[None])
    elif selected in ("lstm","gru"):
        model=rnn_from_dict(data)
        if model.kind!=selected:
            raise ValueError("recurrent model kind mismatch")
        p=model.predict_proba(x[None])
    else:
        raise ValueError("unknown AMR model")
    if model.domain!=domain or list(model.classes)!=bundle["classes"]:
        raise ValueError("AMR model class/domain mismatch")
    cal=ScoreCalibrator(**bundle["calibrator"])
    if cal.kind!="multiclass":
        raise ValueError("AMR requires multiclass calibration")
    scores=cal.transform(p)[0]
    i=int(np.argmax(scores))
    return dict(label=model.classes[i],score=float(scores[i]),
                class_scores={k:float(v) for k,v in zip(model.classes,scores)})


def run_comparison(input_csv,runs_root,output_dir,source_commit,target_success=.9,min_groups=3,
                   min_validation_attempts=3):
    from threadpoolctl import threadpool_limits
    dest=Path(output_dir)
    if dest.exists():
        raise FileExistsError("comparison output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    digest=_sha256(input_csv)
    trials=read_trials(input_csv)
    reports=_reports(runs_root)
    artifacts=find_acm_artifacts(reports,digest)
    pairs={d:find_amr_artifacts(reports,d) for d in WINDOWS}
    with threadpool_limits(limits=1,user_api="blas"):
        print("Comparing ACM controllers",flush=True)
        acm,bundle=compare_acm(trials,artifacts,target_success,min_groups,min_validation_attempts)
        amr,amr_bundles={},{}
        for domain,(cnn,rnn,prior) in pairs.items():
            print(f"Comparing AMR models: {domain}",flush=True)
            amr[domain],amr_bundles[domain]=compare_amr(cnn,rnn,prior,domain,min_groups)
    report=dict(source="simulation",source_commit=source_commit,input_sha256=digest,
                input_rows=len(trials),model_type="ai_model_comparison",numpy=np.__version__,
                calibration_split="validation",selection_split="validation",test_used_for_selection=False,
                acm=acm,amr=amr)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        p=stage/"acm_bundle.json"
        _write(p,bundle)
        report["acm_bundle_sha256"]=_sha256(p)
        report["amr_selection_sha256"]={}
        for d,b in amr_bundles.items():
            p=stage/("amr_"+d+"_selection.json")
            _write(p,b)
            report["amr_selection_sha256"][d]=_sha256(p)
        with (stage/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f)
            w.writerow(("task","domain","model","split","metric","value"))
            for split in ("validation","test"):
                for name,m in acm[split].items():
                    for key in ("groups","attempted","delivered","outage_rate","attempted_success_rate","mean_group_goodput_bps"):
                        w.writerow(("acm","link",name,split,key,m[key]))
                for d,r in amr.items():
                    for name,variants in r[split].items():
                        for mode,m in variants.items():
                            for key in ("coverage","accuracy","end_to_end_correct","macro_f1"):
                                w.writerow(("amr",d,name+":"+mode,split,key,m[key]))
                            for key in ("brier","log_loss","ece"):
                                w.writerow(("amr",d,name+":"+mode,split,key,m["probability"][key]))
        report["comparison_sha256"]=_sha256(stage/"comparison.csv")
        _write(stage/"report.json",report)
        if dest.exists():
            raise FileExistsError("comparison output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--runs-root",default=Path("results/runs"),type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--target-success",type=float,default=.9)
    p.add_argument("--min-groups",type=int,default=3)
    p.add_argument("--min-validation-attempts",type=int,default=3)
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before model comparison")
    report=run_comparison(args.input,args.runs_root,args.output,commit,args.target_success,
                          args.min_groups,args.min_validation_attempts)
    print(json.dumps(dict(acm_selection=report["acm"]["selection"],
                          amr_selection={d:m["selected"] for d,m in report["amr"].items()},
                          report=str(args.output/"report.json")),indent=2))


if __name__=="__main__":
    main()
