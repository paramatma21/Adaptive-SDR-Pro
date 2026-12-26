"""Feature-based automatic modulation recognition (AMR) research baseline.

OFDM recognition operates on receiver-equalized data symbols, not raw OFDM
time-domain IQ. The single-carrier classifier uses fixed-length raw IQ.
Neither feature path consumes a decoded header or a true modulation label.
"""
import argparse
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.intelligence.channel_features import raw_features, _sha256
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, SCENARIOS, groups
from adaptive_sdr.phy import amplitude, analog, frequency, phase
from adaptive_sdr.phy.constellation import psk, qam
from adaptive_sdr.phy.pulse import shape
from adaptive_sdr.phy.transceiver_config import MODULATIONS
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.automatic_sync import AutomaticSync
from adaptive_sdr.phy.channel_tracking import ChannelTracker
from adaptive_sdr.phy.common_modulation import Modulation

OFDM_MODES = tuple(MODULATIONS)
SINGLE_CARRIER_MODES = OFDM_MODES + ("16PSK","32PSK","64PSK","2048QAM","4096QAM",
    "OOK","4ASK","8ASK","FSK","GFSK","MSK","GMSK","OQPSK","AM","FM","PM","SSB")
SPLITS = ("train","validation","test")
RAW = ("papr_db","amplitude_cv","fourth_moment","dc_fraction","iq_circularity",
       "spectral_entropy","spectral_flatness","autocorr_lag1","autocorr_lag4",
       "autocorr_lag16","autocorr_lag32")
AMR_FIELDS = RAW + ("sixth_moment","c40_abs","c42_abs") + tuple(
    f"amp_q{p}" for p in (5,10,25,50,75,90,95,99)) + tuple(
    f"phase_harmonic{k}" for k in (2,4,8,16,32,64)) + tuple(
    f"diff_harmonic_l{lag}_k{k}" for lag in (1,2,4) for k in (1,2,4,8)) + tuple(
    f"amp_hist{i}" for i in range(12))


def amr_features(samples):
    """Blind, RMS-normalized statistics; no label, header, or true channel metadata."""
    x=np.asarray(samples,dtype=np.complex128)
    if x.ndim!=1 or x.size<64 or not np.isfinite(x).all():
        raise ValueError("expected at least 64 finite IQ samples")
    peak=float(np.max(abs(x)))
    if peak<=0:
        raise ValueError("zero-energy observation")
    z=x/peak
    power=float(np.mean(abs(z)**2))
    z=z/np.sqrt(power)
    a=abs(z)
    raw=raw_features(z,1.)
    result={k:raw[k] for k in RAW}
    m20=np.mean(z**2)
    m21=np.mean(a**2)
    result.update(sixth_moment=float(np.mean(a**6)),
                  c40_abs=float(abs(np.mean(z**4)-3*m20**2)),
                  c42_abs=float(abs(np.mean(a**4)-abs(m20)**2-2*m21**2)))
    for p,v in zip((5,10,25,50,75,90,95,99),np.percentile(a,(5,10,25,50,75,90,95,99))):
        result[f"amp_q{p}"]=float(v)
    unit=np.divide(z,a,out=np.zeros_like(z),where=a>1e-8)
    for k in (2,4,8,16,32,64):
        result[f"phase_harmonic{k}"]=float(abs(np.mean(unit**k)))
    for lag in (1,2,4):
        d=unit[lag:]*unit[:-lag].conj()
        for k in (1,2,4,8):
            result[f"diff_harmonic_l{lag}_k{k}"]=float(abs(np.mean(d**k)))
    hist,_=np.histogram(np.minimum(a,2.999999),bins=np.linspace(0,3,13))
    for i,v in enumerate(hist/len(a)):
        result[f"amp_hist{i}"]=float(v)
    return result


def amr_vector(features):
    x=np.asarray([features[k] for k in AMR_FIELDS],dtype=np.float64)
    if x.shape!=(len(AMR_FIELDS),) or not np.isfinite(x).all():
        raise ValueError("invalid AMR feature vector")
    return x


def _rng(group, tag):
    seed=int.from_bytes(hashlib.sha256((group.group_id+":"+tag).encode("utf-8")).digest()[:8],"big")
    return np.random.default_rng(seed)


def _single_tx(label,rng,window=1024,sps=4):
    # Extra symbols cover transmit filter transients and random sample offset.
    n=window//sps+32
    if label in OFDM_MODES or label in ("16PSK","32PSK","64PSK","2048QAM","4096QAM","4ASK","8ASK"):
        if label=="BPSK": c=psk(2)
        elif label=="QPSK": c=psk(4)
        elif label.endswith("PSK"): c=psk(int(label[:-3]))
        elif label.endswith("QAM"): c=qam(int(label[:-3]))
        else: c=amplitude.ask(int(label[:-3]))
        bits=rng.integers(0,2,n*c.bits_per_symbol)
        tx=shape(c.modulate(bits),sps=sps,rolloff=.35,span=12)
    elif label=="OOK":
        tx=shape(amplitude.ook_modulate(rng.integers(0,2,n)),sps=sps,rolloff=.35,span=12)
    elif label=="OQPSK":
        tx=phase.oqpsk_modulate(rng.integers(0,2,2*n),sps=sps)
    elif label in ("FSK","GFSK","MSK","GMSK"):
        tx=getattr(frequency,label.lower())(rng.integers(0,2,n),sps=sps)
    elif label in ("AM","FM","PM","SSB"):
        # Same random multitone message distribution for every analog class.
        t=np.arange(n*sps)
        message=sum(rng.uniform(.2,1.)*np.sin(2*np.pi*rng.uniform(.005,.06)*t+rng.uniform(0,2*np.pi))
                    for _ in range(5))
        message=message/np.max(abs(message))
        if label=="AM": tx=analog.am_modulate(message,.8)
        elif label=="FM": tx=analog.fm_modulate(message,1.,.10)
        elif label=="PM": tx=analog.pm_modulate(message,1.8)
        else: tx=analog.ssb_modulate(message,"usb" if rng.integers(0,2) else "lsb")
    else:
        raise ValueError("unknown single-carrier mode")
    start=(len(tx)-window)//2+int(rng.integers(0,sps))
    return tx[start:start+window]


def simulate_observation(group,label,domain="ofdm"):
    """Independent random data per label, common channel realization per group.

    The OFDM path performs actual training-based acquisition and equalization.
    Returns None when receiver acquisition fails; failures stay in evaluation.
    """
    rng=_rng(group,"payload:"+label)
    nuisance=_rng(group,"nuisance")
    gain=nuisance.uniform(.6,1.4)*np.exp(1j*nuisance.uniform(0,2*np.pi))
    channel=replace(group.channel,cfo_hz=group.channel.cfo_hz+float(nuisance.uniform(-1800,1800)))
    if domain=="single_carrier":
        if label not in SINGLE_CARRIER_MODES:
            raise ValueError("unknown single-carrier class")
        tx=_single_tx(label,rng)
        tx=tx/np.sqrt(np.mean(abs(tx)**2))
        return channel.apply(tx*gain)[:1024]
    if domain!="ofdm" or label not in OFDM_MODES:
        raise ValueError("unknown OFDM class or domain")
    tx=AdvancedOFDMTransmitter()
    m=Modulation(label)
    nblocks=8
    bits=rng.integers(0,2,nblocks*len(tx.data_bins)*m.bits_per_symbol)
    waveform=np.concatenate((tx.training(),tx.symbols(bits,label)),axis=0).ravel()
    received=channel.apply(waveform*gain)
    sync=AutomaticSync(sample_rate=channel.sample_rate)
    candidates=[d for d in sync.detect(received) if d.index+len(waveform)<=len(received)]
    if not candidates:
        return None
    corrected=sync.correct(received,max(candidates,key=lambda d:d.score))[:len(waveform)]
    blocks=corrected.reshape(2+nblocks,80)
    tracker=ChannelTracker()
    try:
        tracker.train(blocks[1])
        symbols,_,_=tracker.track(blocks[2:])
    except ValueError:
        return None
    z=symbols.ravel()
    return z if np.isfinite(z).all() and np.any(abs(z)>0) else None


@dataclass(frozen=True)
class AMRObservation:
    group_id: str
    split: str
    label: str
    nominal_snr_db: float
    scenario: str
    features: tuple | None


def generate_amr(config,domain,labels):
    allowed=OFDM_MODES if domain=="ofdm" else SINGLE_CARRIER_MODES if domain=="single_carrier" else ()
    if len(labels)<2 or len(set(labels))!=len(labels) or any(label not in allowed for label in labels):
        raise ValueError("invalid or duplicate modulation classes")
    for group in groups(config):
        for label in labels:
            iq=simulate_observation(group,label,domain)
            features=None if iq is None else tuple(amr_vector(amr_features(iq)))
            yield AMRObservation(group.group_id,group.split,label,float(group.channel.snr_db),
                                 group.scenario,features)


def _validate_records(records):
    records=list(records)
    if not records:
        raise ValueError("no observations")
    keys=set()
    partitions={}
    for r in records:
        if (r.group_id,r.label) in keys:
            raise ValueError("duplicate modulation realization")
        keys.add((r.group_id,r.label))
        if r.split not in SPLITS or not math.isfinite(r.nominal_snr_db) or r.scenario not in SCENARIOS:
            raise ValueError("invalid observation metadata")
        previous=partitions.setdefault(r.group_id,(r.split,r.nominal_snr_db,r.scenario))
        if previous!=(r.split,r.nominal_snr_db,r.scenario):
            raise ValueError("group leakage or inconsistent settings")
        if r.features is not None:
            row=np.asarray(r.features,dtype=float)
            if row.shape!=(len(AMR_FIELDS),) or not np.isfinite(row).all():
                raise ValueError("invalid AMR features")
    return records


def evaluate_amr(model,records,classes):
    from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score, classification_report
    accepted=[r for r in records if r.features is not None]
    y=np.asarray([r.label for r in accepted],dtype=str)
    pred=model.predict(np.asarray([r.features for r in accepted])) if accepted else np.empty(0,dtype=str)
    correct=int(np.sum(y==pred))
    metrics=dict(total=len(records),accepted=len(accepted),rejected=len(records)-len(accepted),
                 coverage=len(accepted)/len(records),accuracy=correct/len(accepted) if accepted else None,
                 end_to_end_correct=correct/len(records),confusion_matrix=confusion_matrix(y,pred,labels=classes).tolist() if accepted else np.zeros((len(classes),len(classes)),dtype=int).tolist(),
                 rejected_by_class={c:sum(r.label==c and r.features is None for r in records) for c in classes})
    metrics["macro_f1"]=float(f1_score(y,pred,labels=classes,average="macro",zero_division=0)) if accepted else None
    metrics["balanced_accuracy"]=float(balanced_accuracy_score(y,pred)) if accepted else None
    metrics["per_class"]=classification_report(y,pred,labels=classes,output_dict=True,zero_division=0) if accepted else {}
    return metrics


def train_amr(records,domain,seed=42):
    from sklearn.ensemble import ExtraTreesClassifier
    records=_validate_records(records)
    allowed=OFDM_MODES if domain=="ofdm" else SINGLE_CARRIER_MODES if domain=="single_carrier" else ()
    classes=sorted({r.label for r in records})
    if len(classes)<2 or any(c not in allowed for c in classes):
        raise ValueError("invalid AMR classes")
    for split in SPLITS:
        if {r.label for r in records if r.split==split}!=set(classes):
            raise ValueError(f"{split} missing a class; increase independent realizations")
    train=[r for r in records if r.split=="train" and r.features is not None]
    if {r.label for r in train}!=set(classes):
        raise ValueError("training acquisition missing a class")
    model=ExtraTreesClassifier(n_estimators=64,max_depth=14,min_samples_leaf=2,
                               class_weight="balanced",random_state=seed,n_jobs=1)
    model.fit(np.asarray([r.features for r in train]),[r.label for r in train])
    model.amr_domain_=domain
    model.amr_feature_names_=AMR_FIELDS
    report=dict(domain=domain,classes=classes,feature_names=list(AMR_FIELDS),
                model_type="ExtraTreesClassifier",score_calibration="uncalibrated",splits={})
    for split in SPLITS:
        report["splits"][split]=evaluate_amr(model,[r for r in records if r.split==split],classes)
    report["test_by_nominal_snr"]={}
    test=[r for r in records if r.split=="test"]
    for snr in sorted({r.nominal_snr_db for r in test}):
        subset=[r for r in test if r.nominal_snr_db==snr]
        m=evaluate_amr(model,subset,classes)
        report["test_by_nominal_snr"][str(snr)]={k:m[k] for k in ("total","accepted","coverage","accuracy","end_to_end_correct")}
    return model,report


def classify_amr(model,samples,domain):
    """For the model's declared domain only: IQ or already equalized OFDM symbols."""
    if getattr(model,"amr_domain_",None)!=domain or getattr(model,"amr_feature_names_",None)!=AMR_FIELDS:
        raise ValueError("AMR model domain or schema mismatch")
    expected=480 if domain=="ofdm" else 1024 if domain=="single_carrier" else 0
    if np.asarray(samples).shape!=(expected,):
        raise ValueError("incorrect observation length for AMR domain")
    scores=model.predict_proba(amr_vector(amr_features(samples)).reshape(1,-1))[0]
    i=int(np.argmax(scores))
    return dict(label=str(model.classes_[i]),score=float(scores[i]),
                class_scores={str(c):float(p) for c,p in zip(model.classes_,scores)})


def run_amr(output_dir,config,domain,labels,source_commit,progress_every=100):
    import joblib
    import sklearn
    dest=Path(output_dir)
    if dest.exists():
        raise FileExistsError("AMR output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    if type(progress_every) is not int or progress_every<0:
        raise ValueError("invalid progress interval")
    records=[]
    total=config.group_count*len(labels)
    for r in generate_amr(config,domain,labels):
        records.append(r)
        if progress_every and len(records)%progress_every==0:
            print(f"AMR observations: {len(records)}/{total}",flush=True)
    model,report=train_amr(records,domain,config.seed)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        csv_path=stage/"observations.csv"
        with csv_path.open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(("group_id","split","modulation_label","nominal_snr_db","scenario","acquired")+AMR_FIELDS)
            for r in records:
                writer.writerow((r.group_id,r.split,r.label,r.nominal_snr_db,r.scenario,int(r.features is not None),
                                 *(r.features if r.features is not None else ("",)*len(AMR_FIELDS))))
        # Only load self-generated, trusted artifacts. Joblib is not safe for untrusted files.
        path=stage/"model.joblib"
        joblib.dump(model,path,compress=3)
        report.update(source="simulation",source_commit=source_commit,numpy=np.__version__,
                      scikit_learn=sklearn.__version__,config=asdict(config),rows=len(records),
                      dataset_sha256=_sha256(csv_path),model_sha256=_sha256(path),
                      model_loading="trusted locally generated model only")
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("AMR output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--domain",choices=("ofdm","single_carrier"),default="ofdm")
    p.add_argument("--modulations",nargs="+",choices=SINGLE_CARRIER_MODES)
    p.add_argument("--scenarios",nargs="+",choices=SCENARIOS,default=DatasetConfig.scenarios)
    p.add_argument("--snr-db",nargs="+",type=float,default=DatasetConfig.snr_values)
    p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args(argv)
    labels=tuple(args.modulations) if args.modulations else OFDM_MODES if args.domain=="ofdm" else SINGLE_CARRIER_MODES
    config=DatasetConfig(snr_values=tuple(args.snr_db),scenarios=tuple(args.scenarios),
                         modulations=("BPSK",),codings=("none",),payload_sizes=(32,),
                         repeats=args.repeats,seed=args.seed)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before AMR training")
    print(f"Generating {config.group_count*len(labels)} {args.domain} observations",flush=True)
    report=run_amr(args.output,config,args.domain,labels,commit)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
