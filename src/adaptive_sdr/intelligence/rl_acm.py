"""Phase 8.15 — offline contextual-bandit reinforcement learning for ACM.

Independent packet trials are one-step episodes (discount factor zero).
Replay only selected actions from acquired TRAIN groups, and never count
a repeated group/action as independent support. Evaluation is frozen.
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
    CANDIDATE_FIELDS, LearnedACMController, LearnedDecision, candidate_vector,
    evaluate_learned)
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.threshold_acm import (
    ACMProfile, SPLITS, DETECTED, SINR, validate_trials, read_trials,
    calibrate_thresholds, evaluate_controller)
from adaptive_sdr.intelligence.decision_tree_acm import train_tree
from adaptive_sdr.intelligence.random_forest_acm import train_forest

N_CHANNEL = len(CLASSIFIER_FEATURES)


def quality_bin(sinr_db, width):
    if not math.isfinite(width) or width<=0 or not math.isfinite(sinr_db):
        raise ValueError("invalid bandit quality bin")
    return math.floor(sinr_db/width)


def context_rates(profiles):
    rates = {}
    for profile in profiles:
        offered = profile.offered_bps
        if not math.isfinite(offered) or offered<=0:
            raise ValueError("invalid bandit offered bitrate")
        rates[profile.context] = max(rates.get(profile.context,0.),offered)
    return rates


def packet_reward(profile,success,max_offered_bps,failure_penalty=1.):
    if (success not in (0,1) or not math.isfinite(max_offered_bps)
            or max_offered_bps<profile.offered_bps or max_offered_bps<=0
            or not math.isfinite(failure_penalty) or failure_penalty<=0):
        raise ValueError("invalid bandit reward parameters")
    return profile.offered_bps/max_offered_bps if success else -failure_penalty


@dataclass(frozen=True)
class BanditArm:
    profile_index: int
    sinr_bin: int
    groups: int
    successes: int
    q_value: float

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.profile_index,self.sinr_bin,self.groups,self.successes))
                or self.profile_index<0 or self.groups<1 or not 0<=self.successes<=self.groups
                or not math.isfinite(self.q_value)):
            raise ValueError("invalid bandit arm statistics")


class PacketBandit:
    """Portable tabular policy: only observed quality state, context and action."""
    def __init__(self,profiles,arms,bin_width_db=10.,failure_penalty=1.):
        self.profiles = tuple(profiles)
        self.arms = tuple(arms)
        self.bin_width_db = float(bin_width_db)
        self.failure_penalty = float(failure_penalty)
        if (not self.profiles or len(set(self.profiles))!=len(self.profiles)
                or len({(p.context,p.key) for p in self.profiles})!=len(self.profiles)
                or not math.isfinite(self.bin_width_db) or self.bin_width_db<=0
                or not math.isfinite(self.failure_penalty) or self.failure_penalty<=0):
            raise ValueError("invalid bandit policy parameters")
        self._rates = context_rates(self.profiles)
        # Match the existing shared candidate schema; no outcome inputs.
        zero = np.zeros(N_CHANNEL)
        self._candidate_ids = {tuple(candidate_vector(zero,p)[N_CHANNEL:]):i
                               for i,p in enumerate(self.profiles)}
        if len(self._candidate_ids)!=len(self.profiles):
            raise ValueError("indistinguishable bandit profile parameters")
        self._arms = {}
        for arm in self.arms:
            if not isinstance(arm,BanditArm) or arm.profile_index>=len(self.profiles):
                raise ValueError("invalid bandit arm profile")
            key = (arm.profile_index,arm.sinr_bin)
            if key in self._arms:
                raise ValueError("duplicate bandit arm")
            p = self.profiles[arm.profile_index]
            expected = (arm.successes*p.offered_bps/self._rates[p.context]
                        -(arm.groups-arm.successes)*self.failure_penalty)/arm.groups
            if not math.isclose(arm.q_value,expected,rel_tol=1e-10,abs_tol=1e-10):
                raise ValueError("bandit reward and counts disagree")
            self._arms[key] = arm

    def scores(self,features):
        x = np.asarray(features,dtype=float)
        if (x.ndim!=2 or x.shape[1]!=len(CANDIDATE_FIELDS) or not np.isfinite(x).all()
                or np.any((x[:,DETECTED]!=0)&(x[:,DETECTED]!=1))):
            raise ValueError("invalid bandit candidate matrix")
        probabilities = np.zeros(len(x),dtype=float)
        support = np.zeros(len(x),dtype=int)
        qvalues = np.zeros(len(x),dtype=float)
        for i,row in enumerate(x):
            if row[DETECTED]!=1.:
                continue
            action = self._candidate_ids.get(tuple(row[N_CHANNEL:]))
            arm = self._arms.get((action,quality_bin(row[SINR],self.bin_width_db)))
            if arm is not None:
                probabilities[i] = arm.successes/arm.groups
                support[i] = arm.groups
                qvalues[i] = arm.q_value
        return probabilities,support,qvalues

    def predict_scores(self,features):
        p,n,_ = self.scores(features)
        return p,n


@dataclass(frozen=True)
class BanditDecision(LearnedDecision):
    q_value: float


class BanditACMController(LearnedACMController):
    """Exploration-free policy with empirical reliability and support guards."""
    def select(self,observation,payload_bytes,sample_rate=4e6):
        x = np.asarray(observation,dtype=float)
        if x.shape!=(N_CHANNEL,) or not np.isfinite(x).all() or x[DETECTED] not in (0.,1.):
            raise ValueError("invalid receiver observation")
        if (type(payload_bytes) is not int or not 1<=payload_bytes<=1048576
                or not math.isfinite(sample_rate) or sample_rate<=0):
            raise ValueError("invalid transmission context")
        context = (payload_bytes,sample_rate)
        bounds = self.quality_ranges.get(context)
        if x[DETECTED]!=1. or bounds is None or not bounds[0]<=x[SINR]<bounds[1]:
            return None
        candidates = [p for p in self.profiles if p.context==context]
        p,n,q = self.predictor.scores(np.stack([candidate_vector(x,a) for a in candidates]))
        feasible = [BanditDecision(a,float(prob),int(count),float(value))
                    for a,prob,count,value in zip(candidates,p,n,q)
                    if prob>=self.target_success and count>=self.min_groups and value>0.]
        return max(feasible,key=lambda d:(d.q_value,d.expected_goodput_bps,d.probability,
                                           d.support_groups,d.profile.key),default=None)


def fit_bandit(trials,target_success=.9,min_groups=3,bin_width_db=10.,failure_penalty=1.,
               epsilon=.2,rounds=None,seed=42):
    """One-step Q updates from logged simulation feedback, without replacement.

    Each acquired training group/action can be replayed once. A round
    visits each group once and chooses one of its as-yet-unseen actions.
    This keeps support counts independent even if rounds exceed action count.
    """
    grouped = validate_trials(trials)
    if (not math.isfinite(bin_width_db) or bin_width_db<=0
            or not math.isfinite(failure_penalty) or failure_penalty<=0
            or not math.isfinite(epsilon) or not 0<=epsilon<=1
            or type(seed) is not int or seed<0
            or (rounds is not None and (type(rounds) is not int or rounds<1))):
        raise ValueError("invalid contextual-bandit training parameters")
    profiles = tuple(sorted({t.profile for t in trials if t.split=="train"},key=lambda a:(a.context,a.key)))
    index = {p:i for i,p in enumerate(profiles)}
    rates = context_rates(profiles)
    train = {gid:rows for gid,rows in grouped.items() if rows[0].split=="train" and rows[0].detected}
    if not train:
        raise ValueError("no acquired training groups")
    gids = sorted(train)
    remaining = {g:sorted(index[t.profile] for t in train[g]) for g in gids}
    outcomes = {g:{index[t.profile]:t.success for t in train[g]} for g in gids}
    bins = {g:quality_bin(train[g][0].sinr_db,bin_width_db) for g in gids}
    max_rounds = max(map(len,remaining.values()))
    actual_rounds = max_rounds if rounds is None else min(rounds,max_rounds)
    rng = np.random.default_rng(seed)
    table = {}
    explore = exploit = 0
    rewards = []
    for _ in range(actual_rounds):
        for j in rng.permutation(len(gids)):
            g = gids[int(j)]
            available = remaining[g]
            if not available:
                continue
            b = bins[g]
            stats = [table.get((a,b),(0,0,0.)) for a in available]
            if rng.random()<epsilon:
                # Favor underrepresented actions in this measured state.
                least = min(s[0] for s in stats)
                choices = [a for a,s in zip(available,stats) if s[0]==least]
                explore += 1
            else:
                best = max(s[2] for s in stats)
                choices = [a for a,s in zip(available,stats) if s[2]==best]
                exploit += 1
            a = int(rng.choice(choices))
            available.remove(a)
            success = outcomes[g][a]  # only the chosen action is revealed
            reward = packet_reward(profiles[a],success,rates[profiles[a].context],failure_penalty)
            n,s,q = table.get((a,b),(0,0,0.))
            n += 1
            q += (reward-q)/n  # one-step TD update, gamma=0, alpha=1/n
            table[(a,b)] = (n,s+success,q)
            rewards.append(reward)
    arms = tuple(BanditArm(a,b,n,s,q) for (a,b),(n,s,q) in sorted(table.items()))
    predictor = PacketBandit(profiles,arms,bin_width_db,failure_penalty)
    context_bins = {}
    for g in gids:
        context_bins.setdefault(train[g][0].profile.context,[]).append(bins[g])
    ranges = {k:(min(v)*bin_width_db,(max(v)+1)*bin_width_db) for k,v in context_bins.items()}
    controller = BanditACMController(predictor,profiles,ranges,target_success,min_groups)
    total = sum(len(rows) for rows in train.values())
    return controller,dict(independent_training_groups=len(train),available_logged_actions=total,
                           replayed_actions=len(rewards),unreplayed_actions=total-len(rewards),
                           exploration_actions=explore,exploitation_actions=exploit,
                           replay_rounds=actual_rounds,mean_training_reward=float(np.mean(rewards)),
                           observed_state_actions=len(arms))


def train_bandit(trials,**kwargs):
    return fit_bandit(trials,**kwargs)[0]


def controller_to_dict(controller):
    p = controller.predictor
    return dict(schema_version=1,model_type="contextual_bandit_acm",
                state="estimated_sinr_bin_and_payload_sample_rate",feature_names=list(CANDIDATE_FIELDS),
                reward="normalized_delivered_frame_bitrate_minus_failure_penalty",
                score_calibration="empirical_uncalibrated",
                bin_width_db=p.bin_width_db,failure_penalty=p.failure_penalty,
                target_success=controller.target_success,min_groups=controller.min_groups,
                profiles=[asdict(a) for a in controller.profiles],
                quality_ranges=[dict(payload_bytes=k[0],sample_rate=k[1],lower_db=v[0],upper_db=v[1])
                                for k,v in sorted(controller.quality_ranges.items())],
                arms=[asdict(a) for a in p.arms])


def controller_from_dict(data):
    if (data.get("schema_version")!=1 or data.get("model_type")!="contextual_bandit_acm"
            or data.get("state")!="estimated_sinr_bin_and_payload_sample_rate"
            or data.get("reward")!="normalized_delivered_frame_bitrate_minus_failure_penalty"
            or data.get("feature_names")!=list(CANDIDATE_FIELDS)):
        raise ValueError("bandit model schema mismatch")
    profiles = tuple(ACMProfile(**p) for p in data["profiles"])
    predictor = PacketBandit(profiles,tuple(BanditArm(**a) for a in data["arms"]),
                             data["bin_width_db"],data["failure_penalty"])
    ranges = {}
    for r in data["quality_ranges"]:
        k = (r["payload_bytes"],r["sample_rate"])
        if k in ranges:
            raise ValueError("duplicate bandit quality context")
        ranges[k] = (r["lower_db"],r["upper_db"])
    for arm in predictor.arms:
        context = profiles[arm.profile_index].context
        bounds = ranges.get(context)
        if bounds is None or not bounds[0]<=arm.sinr_bin*predictor.bin_width_db<bounds[1]:
            raise ValueError("bandit arm outside trained quality context")
    return BanditACMController(predictor,profiles,ranges,data["target_success"],data["min_groups"])


def evaluate_bandit(controller,trials,split):
    metrics = evaluate_learned(controller,trials,split)
    groups = validate_trials(trials)
    rates = controller.predictor._rates
    rewards = []
    for row in metrics["decisions"]:
        available = groups[row["group_id"]]
        t = available[0]
        decision = controller.select(t.features,t.profile.payload_bytes,t.profile.sample_rate)
        if decision is None:
            reward = 0.
            row["q_value"] = None
        else:
            reward = packet_reward(decision.profile,row["success"],rates[decision.profile.context],
                                   controller.predictor.failure_penalty)
            row["q_value"] = decision.q_value
        row["realized_reward"] = reward
        rewards.append(reward)
    metrics["mean_group_reward"] = float(np.mean(rewards))
    return metrics


def run_experiment(input_csv,output_dir,source_commit,target_success=.9,min_groups=3,
                   bin_width_db=10.,failure_penalty=1.,epsilon=.2,rounds=None,seed=42):
    import sklearn
    dest = Path(output_dir)
    if dest.exists():
        raise FileExistsError("bandit output already exists")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    trials = read_trials(input_csv)
    controller,info = fit_bandit(trials,target_success,min_groups,bin_width_db,
                                 failure_penalty,epsilon,rounds,seed)
    # Same threshold/trees defaults and independent group partitions as 8.8–8.12.
    threshold = calibrate_thresholds(trials,target_success,5.,min_groups)
    tree = train_tree(trials,target_success,min_groups,seed=seed)
    forest = train_forest(trials,target_success,min_groups,seed=seed)
    manifest = Path(input_csv).with_suffix(".manifest.json")
    provenance = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    report = dict(source="simulation",source_commit=source_commit,input_sha256=_sha256(input_csv),
                  input_source_commit=provenance.get("source_commit"),numpy=np.__version__,
                  scikit_learn=sklearn.__version__,model_type="contextual_bandit_acm",
                  input_rows=len(trials),profiles=len(controller.profiles),fit_split="train",
                  state="estimated_sinr_bin_and_payload_sample_rate",discount_factor=0.,
                  reward="normalized_delivered_frame_bitrate_minus_failure_penalty",
                  score_calibration="empirical_uncalibrated",bin_width_db=bin_width_db,
                  failure_penalty=failure_penalty,epsilon=epsilon,seed=seed,**info,
                  target_success=target_success,min_groups=min_groups,threshold_bin_width_db=5.,
                  splits={},threshold_baseline={},decision_tree_baseline={},random_forest_baseline={})
    decisions = []
    for split in SPLITS:
        m = evaluate_bandit(controller,trials,split)
        decisions.extend(m.pop("decisions"))
        report["splits"][split] = m
        for name,other in (("decision_tree_baseline",tree),("random_forest_baseline",forest)):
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
        p = stage/"model.json"
        p.write_text(json.dumps(controller_to_dict(controller),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        report["model_sha256"] = _sha256(p)
        p = stage/"decisions.csv"
        with p.open("w",newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=("group_id","split","selected","detected","sinr_db",
                "predicted_success","support_groups","success","goodput_bps","q_value","realized_reward"))
            writer.writeheader()
            writer.writerows(decisions)
        report["decisions_sha256"] = _sha256(p)
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if dest.exists():
            raise FileExistsError("bandit output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--target-success",type=float,default=.9)
    p.add_argument("--min-groups",type=int,default=3)
    p.add_argument("--bin-width-db",type=float,default=10.)
    p.add_argument("--failure-penalty",type=float,default=1.)
    p.add_argument("--epsilon",type=float,default=.2)
    p.add_argument("--rounds",type=int)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before bandit training")
    report=run_experiment(args.input,args.output,commit,args.target_success,args.min_groups,
                           args.bin_width_db,args.failure_penalty,args.epsilon,args.rounds,args.seed)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
