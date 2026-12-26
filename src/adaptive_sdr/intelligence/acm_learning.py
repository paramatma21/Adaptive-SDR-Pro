"""Shared receiver-observable candidate features and evaluation for learned ACM."""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES, observation_vector
from adaptive_sdr.intelligence.threshold_acm import ACMProfile, DETECTED, SINR, SPLITS, validate_trials
from adaptive_sdr.phy.transceiver_config import MODULATIONS, CODINGS

CANDIDATE_FIELDS=CLASSIFIER_FEATURES+tuple("modulation_"+m for m in MODULATIONS)+tuple(
    "coding_"+c for c in sorted(CODINGS))+("bits_per_symbol","native_code_rate","payload_bytes",
                                         "sample_rate","tx_samples","offered_bps")


def candidate_vector(observation,profile):
    """Channel observation plus known candidate parameters; no outcome metadata."""
    x=np.asarray(observation,dtype=float)
    if x.shape!=(len(CLASSIFIER_FEATURES),) or not np.isfinite(x).all():
        raise ValueError("invalid receiver observation")
    if x[DETECTED] not in (0.,1.):
        raise ValueError("invalid availability mask")
    p=profile
    extra=[float(p.modulation==m) for m in MODULATIONS]+[float(p.coding==c) for c in sorted(CODINGS)]
    extra.extend((MODULATIONS[p.modulation],p.code_rate,p.payload_bytes,p.sample_rate,p.tx_samples,p.offered_bps))
    return np.r_[x,np.asarray(extra,dtype=float)]


def training_rows(trials,bin_width_db=5.):
    """Train-only candidate examples and common quality support by context."""
    validate_trials(trials)
    if not math.isfinite(bin_width_db) or bin_width_db<=0:
        raise ValueError("invalid quality range bin width")
    train=[t for t in trials if t.split=="train" and t.detected]
    if not train:
        raise ValueError("no acquired training observations")
    x=np.stack([candidate_vector(t.features,t.profile) for t in train])
    y=np.asarray([t.success for t in train],dtype=int)
    groups=np.asarray([t.group_id for t in train])
    counts=Counter(groups)
    weights=np.asarray([1/counts[g] for g in groups],dtype=float)
    profiles=tuple(sorted({t.profile for t in trials if t.split=="train"},key=lambda p:(p.context,p.key)))
    values={}
    for t in train:
        values.setdefault(t.profile.context,[]).append(t.sinr_db)
    ranges={k:(math.floor(min(v)/bin_width_db)*bin_width_db,
               (math.floor(max(v)/bin_width_db)+1)*bin_width_db) for k,v in values.items()}
    return x,y,groups,weights,profiles,ranges


@dataclass(frozen=True)
class LearnedDecision:
    profile: ACMProfile
    probability: float
    support_groups: int

    @property
    def expected_goodput_bps(self):
        return self.profile.offered_bps*self.probability


class LearnedACMController:
    """Predict success for available candidates, then select under reliability constraint."""
    def __init__(self,predictor,profiles,quality_ranges,target_success=.9,min_groups=3):
        self.predictor=predictor
        self.profiles=tuple(profiles)
        self.quality_ranges=dict(quality_ranges)
        self.target_success=float(target_success)
        self.min_groups=min_groups
        if not self.profiles or len(set(self.profiles))!=len(self.profiles):
            raise ValueError("empty or duplicate candidate profiles")
        if not math.isfinite(self.target_success) or not 0<self.target_success<=1:
            raise ValueError("invalid reliability target")
        if type(min_groups) is not int or min_groups<1:
            raise ValueError("invalid independent-group support")
        if not set(self.quality_ranges)<=set(p.context for p in self.profiles):
            raise ValueError("quality range has unknown context")
        for lower,upper in self.quality_ranges.values():
            if not math.isfinite(lower) or not math.isfinite(upper) or lower>=upper:
                raise ValueError("invalid quality range")

    def select(self,observation,payload_bytes,sample_rate=4e6):
        x=np.asarray(observation,dtype=float)
        if x.shape!=(len(CLASSIFIER_FEATURES),) or not np.isfinite(x).all() or x[DETECTED] not in (0.,1.):
            raise ValueError("invalid receiver observation")
        if type(payload_bytes) is not int or not 1<=payload_bytes<=1048576 or not math.isfinite(sample_rate) or sample_rate<=0:
            raise ValueError("invalid transmission context")
        context=(payload_bytes,sample_rate)
        bounds=self.quality_ranges.get(context)
        if x[DETECTED]!=1. or bounds is None or not bounds[0]<=x[SINR]<bounds[1]:
            return None
        candidates=[p for p in self.profiles if p.context==context]
        matrix=np.stack([candidate_vector(x,p) for p in candidates])
        probabilities,support=self.predictor.predict_scores(matrix)
        probabilities=np.asarray(probabilities,dtype=float)
        support=np.asarray(support)
        if probabilities.shape!=(len(candidates),) or support.shape!=probabilities.shape or not np.isfinite(probabilities).all() or np.any((probabilities<0)|(probabilities>1)) or not np.isfinite(support).all() or np.any(support<0) or np.any(support!=np.floor(support)):
            raise ValueError("invalid predicted probabilities or support")
        feasible=[LearnedDecision(p,float(q),int(n)) for p,q,n in zip(candidates,probabilities,support)
                  if q>=self.target_success and n>=self.min_groups]
        return max(feasible,key=lambda d:(d.expected_goodput_bps,d.probability,d.support_groups,d.profile.key),default=None)

    def select_features(self,features,payload_bytes,sample_rate=4e6):
        return self.select(observation_vector(features),payload_bytes,sample_rate)

    def encode(self,payload,features,sample_rate=4e6,sequence=0,backend="cpu"):
        from adaptive_sdr.phy.backend_transceiver import BackendTransmitter
        from adaptive_sdr.phy.bit_pipeline import BitPipeline
        if not isinstance(payload,bytes):
            raise ValueError("payload must be bytes")
        decision=self.select_features(features,len(payload),sample_rate)
        if decision is None:
            return None,None
        p=decision.profile
        fec=BitPipeline(p.coding).fec
        if (fec.k,fec.n)!=(p.information_bits,p.coded_bits):
            raise ValueError("non-native rate unavailable in reference dataset")
        wave=BackendTransmitter(backend=backend).encode(payload,p.modulation,p.coding,sequence=sequence)
        if wave.size!=p.tx_samples:
            raise ValueError("reference frame length mismatch")
        return decision,wave


def evaluate_learned(controller,trials,split):
    """Same group-level delivery, outage and goodput definitions as Phase 8.8."""
    if split not in SPLITS:
        raise ValueError("invalid evaluation split")
    grouped=validate_trials(trials)
    groups={gid:rows for gid,rows in grouped.items() if rows[0].split==split}
    if not groups:
        raise ValueError("empty evaluation split")
    attempted=delivered=0
    bits=airtime=goodput_sum=oracle_sum=0.
    profile_counts={}
    decisions=[]
    for gid,rows in groups.items():
        obs=rows[0]
        p=obs.profile
        decision=controller.select(obs.features,p.payload_bytes,p.sample_rate)
        oracle_sum+=max((t.profile.offered_bps for t in rows if t.success),default=0.)
        if decision is None:
            decisions.append(dict(group_id=gid,split=split,selected=None,detected=obs.detected,
                                  sinr_db=obs.sinr_db,predicted_success=None,support_groups=None,
                                  success=0,goodput_bps=0.))
            continue
        outcome=next((t for t in rows if t.profile==decision.profile),None)
        if outcome is None:
            raise ValueError("selected profile lacks held-out outcome")
        attempted+=1
        delivered+=outcome.success
        bits+=outcome.success*p.payload_bytes*8
        airtime+=outcome.profile.tx_samples/p.sample_rate
        goodput=outcome.success*outcome.profile.offered_bps
        goodput_sum+=goodput
        name=decision.profile.modulation+":"+decision.profile.coding
        profile_counts[name]=profile_counts.get(name,0)+1
        decisions.append(dict(group_id=gid,split=split,selected=name,detected=obs.detected,
                              sinr_db=obs.sinr_db,predicted_success=decision.probability,
                              support_groups=decision.support_groups,success=outcome.success,goodput_bps=goodput))
    count=len(groups)
    # Candidate-prediction metrics are on acquired observations, even if selector abstains.
    observed=[t for rows in groups.values() for t in rows if t.detected]
    prediction={}
    if observed:
        x=np.stack([candidate_vector(t.features,t.profile) for t in observed])
        y=np.asarray([t.success for t in observed],dtype=float)
        scores,support=controller.predictor.predict_scores(x)
        scores=np.asarray(scores,dtype=float)
        if scores.shape!=y.shape or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
            raise ValueError("invalid evaluation probabilities")
        clipped=np.clip(scores,1e-12,1-1e-12)
        prediction=dict(candidate_rows=len(y),brier=float(np.mean((scores-y)**2)),
                        log_loss=float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))),
                        accuracy=float(np.mean((scores>=.5)==y)),
                        supported_candidates=int(np.sum(np.asarray(support)>=controller.min_groups)))
    else:
        prediction=dict(candidate_rows=0,brier=None,log_loss=None,accuracy=None,supported_candidates=0)
    return dict(groups=count,attempted=attempted,delivered=delivered,outages=count-attempted,
                outage_rate=(count-attempted)/count,attempted_success_rate=delivered/attempted if attempted else None,
                attempted_per=1-delivered/attempted if attempted else None,delivery_rate=delivered/count,
                mean_group_goodput_bps=goodput_sum/count,airtime_goodput_bps=bits/airtime if airtime else 0.,
                oracle_mean_group_goodput_bps=oracle_sum/count,profile_counts=profile_counts,
                candidate_prediction=prediction,decisions=decisions)
