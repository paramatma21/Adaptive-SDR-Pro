"""Conventional measured-SINR threshold ACM reference for AI comparison.

Calibration consumes train-group packet outcomes only. Selection consumes
receiver-observed quality and known payload/rate context, never true SNR or
future packet outcomes. Outages are explicit rather than hidden fallback.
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

from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES, observation_features, observation_vector
from adaptive_sdr.intelligence.channel_features import simulate_probe, _sha256
from adaptive_sdr.intelligence.link_dataset import group_from_row
from adaptive_sdr.phy.transceiver_config import MODULATIONS, CODINGS

SPLITS=("train","validation","test")
DETECTED=CLASSIFIER_FEATURES.index("quality_detected")
SINR=CLASSIFIER_FEATURES.index("sinr_estimate_db")


@dataclass(frozen=True)
class ACMProfile:
    modulation: str
    coding: str
    information_bits: int
    coded_bits: int
    payload_bytes: int
    sample_rate: float
    tx_samples: int

    def __post_init__(self):
        if self.modulation not in MODULATIONS or self.coding not in CODINGS:
            raise ValueError("unknown ACM profile")
        if any(type(v) is not int or v<1 for v in
               (self.information_bits,self.coded_bits,self.payload_bytes,self.tx_samples)):
            raise ValueError("invalid profile dimensions")
        if self.information_bits>self.coded_bits or self.payload_bytes>1048576:
            raise ValueError("invalid coding rate or payload length")
        if not math.isfinite(self.sample_rate) or self.sample_rate<=0:
            raise ValueError("invalid sample rate")

    @property
    def context(self):
        return (self.payload_bytes,self.sample_rate)

    @property
    def key(self):
        return (self.modulation,self.coding,self.information_bits,self.coded_bits)

    @property
    def code_rate(self):
        return self.information_bits/self.coded_bits

    @property
    def offered_bps(self):
        return self.payload_bytes*8*self.sample_rate/self.tx_samples


@dataclass(frozen=True)
class ACMTrial:
    group_id: str
    split: str
    scenario: str
    nominal_snr_db: float
    profile: ACMProfile
    features: tuple
    success: int

    @property
    def detected(self):
        return self.features[DETECTED]==1.

    @property
    def sinr_db(self):
        return self.features[SINR]


def read_trials(path):
    """Join independent common receiver observations to Phase 8.2 outcomes.

    Recreate IQ just once per group. Ground truth is used to simulate
    the sounding observation and label outcomes, not to extract features.
    """
    path=Path(path)
    manifest_path=path.with_suffix(".manifest.json")
    provenance=json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    if provenance is not None and provenance.get("sha256")!=_sha256(path):
        raise ValueError("input dataset hash mismatch")
    seen={}
    trials=[]
    with path.open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            g=group_from_row(row)
            if g.group_id in seen:
                previous,features=seen[g.group_id]
                if previous!=g:
                    raise ValueError("inconsistent group metadata")
            else:
                features=tuple(observation_vector(observation_features(simulate_probe(g),g.channel.sample_rate)))
                seen[g.group_id]=(g,features)
            profile=ACMProfile(row["modulation"],row["coding"],int(row["information_bits"]),
                               int(row["coded_bits"]),int(row["payload_bytes"]),float(row["sample_rate"]),
                               int(row["tx_samples"]))
            if profile.context!=(g.payload_bytes,g.channel.sample_rate):
                raise ValueError("inconsistent profile context")
            if not math.isclose(profile.code_rate,float(row["code_rate"]),rel_tol=1e-9):
                raise ValueError("inconsistent code rate")
            if not math.isclose(profile.offered_bps,float(row["offered_bps"]),rel_tol=1e-9):
                raise ValueError("inconsistent offered bitrate")
            success=int(row["packet_success"])
            if success not in (0,1) or int(row["packet_error"])!=1-success:
                raise ValueError("invalid packet outcome")
            trials.append(ACMTrial(g.group_id,g.split,g.scenario,float(g.channel.snr_db),profile,features,success))
    if provenance is not None and (provenance.get("rows")!=len(trials) or provenance.get("groups")!=len(seen)):
        raise ValueError("input manifest counts do not match dataset")
    validate_trials(trials)
    return trials


def validate_trials(trials):
    """Verify complete profile coverage, unique outcomes and group partition integrity."""
    groups={}
    if not trials:
        raise ValueError("empty ACM dataset")
    for t in trials:
        if t.split not in SPLITS or t.success not in (0,1) or not math.isfinite(t.nominal_snr_db):
            raise ValueError("invalid ACM trial metadata")
        if np.asarray(t.features).shape!=(len(CLASSIFIER_FEATURES),) or not np.isfinite(t.features).all():
            raise ValueError("invalid ACM observation vector")
        if t.features[DETECTED] not in (0.,1.):
            raise ValueError("invalid quality mask")
        group=groups.setdefault(t.group_id,[])
        if group:
            a=group[0]
            if (t.split,t.scenario,t.nominal_snr_db,t.profile.context,t.features)!=(a.split,a.scenario,a.nominal_snr_db,a.profile.context,a.features):
                raise ValueError("inconsistent observations or split within group")
        group.append(t)
    profiles_by_context={}
    for entries in groups.values():
        context=entries[0].profile.context
        profiles={t.profile for t in entries}
        if len(profiles)!=len(entries) or len({p.key for p in profiles})!=len(profiles):
            raise ValueError("duplicate candidate outcome")
        previous=profiles_by_context.setdefault(context,profiles)
        if previous!=profiles:
            raise ValueError("incomplete or inconsistent candidate set")
    for context in profiles_by_context:
        if {entries[0].split for entries in groups.values() if entries[0].profile.context==context}!=set(SPLITS):
            raise ValueError("calibration context lacks train/validation/test groups; increase realizations")
    return groups


@dataclass(frozen=True)
class ThresholdRule:
    profile: ACMProfile
    threshold_db: float
    upper_db: float
    samples: int
    successes: int

    def __post_init__(self):
        if not math.isfinite(self.threshold_db) or not math.isfinite(self.upper_db) or self.upper_db<=self.threshold_db:
            raise ValueError("invalid SINR threshold range")
        if type(self.samples) is not int or type(self.successes) is not int or not 0<=self.successes<=self.samples or self.samples<1:
            raise ValueError("invalid calibration counts")

    @property
    def probability(self):
        return self.successes/self.samples

    @property
    def expected_goodput_bps(self):
        return self.profile.offered_bps*self.probability


@dataclass(frozen=True)
class ThresholdController:
    rules: tuple
    target_success: float=.9
    bin_width_db: float=5.
    min_samples: int=3

    def __post_init__(self):
        if not math.isfinite(self.target_success) or not 0<self.target_success<=1:
            raise ValueError("invalid reliability target")
        if not math.isfinite(self.bin_width_db) or self.bin_width_db<=0:
            raise ValueError("invalid quality bin width")
        if type(self.min_samples) is not int or self.min_samples<1:
            raise ValueError("invalid minimum support")
        if len({r.profile for r in self.rules})!=len(self.rules):
            raise ValueError("duplicate threshold rule")
        if any(r.samples<self.min_samples or r.probability<self.target_success for r in self.rules):
            raise ValueError("rule does not meet calibration constraints")

    def select(self, sinr_db, payload_bytes, sample_rate=4e6, detected=True):
        """Only calibrated contexts and SINR ranges are eligible for selection."""
        if not math.isfinite(sinr_db) or type(payload_bytes) is not int or not 1<=payload_bytes<=1048576:
            raise ValueError("invalid selector input")
        if not math.isfinite(sample_rate) or sample_rate<=0:
            raise ValueError("invalid sample rate")
        if not detected:
            return None
        candidates=[r for r in self.rules if r.profile.context==(payload_bytes,sample_rate)
                    and r.threshold_db<=sinr_db<r.upper_db]
        return max(candidates,key=lambda r:(r.expected_goodput_bps,r.probability,r.profile.key),default=None)

    def select_features(self, features, payload_bytes, sample_rate=4e6):
        vector=observation_vector(features)
        if vector[DETECTED] not in (0.,1.):
            raise ValueError("invalid quality availability mask")
        return self.select(float(vector[SINR]),payload_bytes,sample_rate,bool(vector[DETECTED]))

    def encode(self,payload,features,sample_rate=4e6,sequence=0,backend="cpu"):
        """Reuse Phase 7 transmitter without performing RF transmission."""
        from adaptive_sdr.phy.backend_transceiver import BackendTransmitter
        if not isinstance(payload,bytes):
            raise ValueError("payload must be bytes")
        rule=self.select_features(features,len(payload),sample_rate)
        if rule is None:
            return None,None
        p=rule.profile
        # Current Phase 8.2 dataset contains native FEC rates only.
        from adaptive_sdr.phy.bit_pipeline import BitPipeline
        fec=BitPipeline(p.coding).fec
        if (fec.k,fec.n)!=(p.information_bits,p.coded_bits):
            raise ValueError("non-native rate not supported by this baseline")
        wave=BackendTransmitter(backend=backend).encode(payload,p.modulation,p.coding,sequence=sequence)
        if wave.size!=p.tx_samples:
            raise ValueError("calibration waveform length mismatch")
        return rule,wave

    def to_dict(self):
        return dict(schema_version=1,quality="estimated_effective_sinr_db",
                    target_success=self.target_success,bin_width_db=self.bin_width_db,
                    min_samples=self.min_samples,rules=[asdict(r) for r in self.rules])

    @classmethod
    def from_dict(cls,data):
        if data.get("schema_version")!=1 or data.get("quality")!="estimated_effective_sinr_db":
            raise ValueError("unsupported threshold model")
        rules=tuple(ThresholdRule(ACMProfile(**r["profile"]),r["threshold_db"],r["upper_db"],
                                  r["samples"],r["successes"]) for r in data["rules"])
        return cls(rules,data["target_success"],data["bin_width_db"],data["min_samples"])


def calibrate_thresholds(trials,target_success=.9,bin_width_db=5.,min_samples=3):
    """Smallest populated SINR bin whose observed training tail meets target.

    This is an empirical success estimate, not a statistical reliability
    guarantee. No validation/test labels participate in threshold fitting.
    """
    validate_trials(trials)
    empty=ThresholdController((),target_success,bin_width_db,min_samples)
    by_profile={}
    for t in trials:
        if t.split=="train" and t.detected:
            by_profile.setdefault(t.profile,[]).append(t)
    rules=[]
    for profile,rows in sorted(by_profile.items(),key=lambda v:(v[0].context,v[0].key)):
        bins={}
        for t in rows:
            b=math.floor(t.sinr_db/bin_width_db)*bin_width_db
            n,s=bins.get(b,(0,0))
            bins[b]=(n+1,s+t.success)
        top=max(bins)+bin_width_db
        # Scan high to low once, retaining every feasible lower edge.
        n=s=0
        candidate=None
        for edge in sorted(bins,reverse=True):
            count,successes=bins[edge]
            n+=count
            s+=successes
            if n>=min_samples and s/n>=target_success:
                candidate=ThresholdRule(profile,edge,top,n,s)
        if candidate is not None:
            rules.append(candidate)
    return ThresholdController(tuple(rules),empty.target_success,empty.bin_width_db,empty.min_samples)


def evaluate_controller(controller,trials,split):
    if split not in SPLITS:
        raise ValueError("invalid split")
    groups=validate_trials(trials)
    groups={gid:rows for gid,rows in groups.items() if rows[0].split==split}
    if not groups:
        raise ValueError("empty evaluation split")
    attempted=delivered=0
    bits=airtime=goodput_sum=oracle_sum=0.
    profile_counts={}
    decisions=[]
    for gid,rows in groups.items():
        obs=rows[0]
        p=obs.profile
        rule=controller.select(obs.sinr_db,p.payload_bytes,p.sample_rate,obs.detected)
        oracle_sum+=max((r.profile.offered_bps for r in rows if r.success),default=0.)
        if rule is None:
            decisions.append(dict(group_id=gid,split=split,selected=None,detected=obs.detected,
                                  sinr_db=obs.sinr_db,success=0,goodput_bps=0.))
            continue
        outcome=next((r for r in rows if r.profile==rule.profile),None)
        if outcome is None:
            raise ValueError("selected profile has no matching offline outcome")
        attempted+=1
        delivered+=outcome.success
        bits+=outcome.success*p.payload_bytes*8
        airtime+=outcome.profile.tx_samples/p.sample_rate
        goodput=outcome.success*outcome.profile.offered_bps
        goodput_sum+=goodput
        name=rule.profile.modulation+":"+rule.profile.coding
        profile_counts[name]=profile_counts.get(name,0)+1
        decisions.append(dict(group_id=gid,split=split,selected=name,detected=obs.detected,
                              sinr_db=obs.sinr_db,success=outcome.success,goodput_bps=goodput))
    count=len(groups)
    return dict(groups=count,attempted=attempted,delivered=delivered,outages=count-attempted,
                outage_rate=(count-attempted)/count,attempted_success_rate=delivered/attempted if attempted else None,
                attempted_per=1-delivered/attempted if attempted else None,delivery_rate=delivered/count,
                mean_group_goodput_bps=goodput_sum/count,airtime_goodput_bps=bits/airtime if airtime else 0.,
                oracle_mean_group_goodput_bps=oracle_sum/count,profile_counts=profile_counts,
                decisions=decisions)


def run_experiment(input_csv,output_dir,source_commit,target_success=.9,bin_width_db=5.,min_samples=3):
    dest=Path(output_dir)
    if dest.exists():
        raise FileExistsError("ACM output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    trials=read_trials(input_csv)
    controller=calibrate_thresholds(trials,target_success,bin_width_db,min_samples)
    source_manifest=Path(input_csv).with_suffix(".manifest.json")
    provenance=json.loads(source_manifest.read_text(encoding="utf-8")) if source_manifest.exists() else {}
    report=dict(source="simulation",source_commit=source_commit,input_sha256=_sha256(input_csv),
                input_source_commit=provenance.get("source_commit"),numpy=np.__version__,
                quality="estimated_effective_sinr_db",fit_split="train",input_rows=len(trials),
                profile_contexts=len({t.profile for t in trials}),enabled_rules=len(controller.rules),
                target_success=target_success,bin_width_db=bin_width_db,min_samples=min_samples,splits={})
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        decisions=[]
        for split in SPLITS:
            metrics=evaluate_controller(controller,trials,split)
            decisions.extend(metrics.pop("decisions"))
            report["splits"][split]=metrics
        model=stage/"thresholds.json"
        model.write_text(json.dumps(controller.to_dict(),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        report["model_sha256"]=_sha256(model)
        with (stage/"decisions.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=("group_id","split","selected","detected","sinr_db","success","goodput_bps"))
            writer.writeheader()
            writer.writerows(decisions)
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("ACM output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--target-success",type=float,default=.9)
    p.add_argument("--bin-width-db",type=float,default=5.)
    p.add_argument("--min-samples",type=int,default=3)
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before calibration")
    report=run_experiment(args.input,args.output,commit,args.target_success,args.bin_width_db,args.min_samples)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
