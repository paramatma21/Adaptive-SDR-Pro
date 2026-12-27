"""Phase 9.14: train and load a portable packet-success tree for compact feedback.

The feature schema is deliberately different from Phase 8's sounding models.
Training uses receiver-measured training IQ of an earlier robust DATA frame
and independently impaired candidate frames, never nominal SNR as a feature.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits
from adaptive_sdr.mac.channel_feedback import QualityMeasurement, TrainingQualityEstimator
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES, MacPacket, PacketKind
from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.phy.advanced_frame import HEADER_SIZE, MAX_PAYLOAD
from adaptive_sdr.phy.bit_pipeline import BitPipeline
from adaptive_sdr.phy.transceiver_config import MODULATIONS, CODINGS
from adaptive_sdr.phy.advanced_channel import WirelessChannel

FEATURES = ('effective_sinr_db','training_evm_db','abs_cfo_hz')
DEFAULT_PROFILES = (('BPSK','repetition'),('QPSK','repetition'),('QPSK','none'),
                    ('16QAM','repetition'),('16QAM','none'),('64QAM','none'),('256QAM','none'))
DEFAULT_BUCKETS = (128,512,1024)
ROBUST = ('BPSK','repetition')
SAMPLE_RATE = 4e6


def profile_samples(profile,wire_bytes):
    """Exact 64 FFT, 16 CP, native-rate reference OFDM frame sample count."""
    if (not isinstance(profile,tuple) or len(profile)!=2 or profile[0] not in MODULATIONS
            or profile[1] not in CODINGS):
        raise ValueError('unknown native PHY profile')
    if type(wire_bytes) is not int or not MAC_OVERHEAD_BYTES <= wire_bytes <= MAX_PAYLOAD:
        raise ValueError('invalid MAC PDU size')
    n=BitPipeline(profile[1]).encoded_length((wire_bytes+4)*8)
    capacity=60*MODULATIONS[profile[0]]
    return 80*(2+(HEADER_SIZE*24+59)//60+(n+capacity-1)//capacity)


def features(q):
    if not isinstance(q,QualityMeasurement):
        raise ValueError('expected compact quality measurement')
    return (q.sinr_db,q.training_evm_db,abs(q.cfo_hz))


@dataclass(frozen=True,slots=True)
class CompactTree:
    left: tuple
    right: tuple
    feature: tuple
    threshold: tuple
    samples: tuple
    successes: tuple
    lower: tuple
    upper: tuple

    def __post_init__(self):
        n=len(self.left)
        if not 1<=n<=1023 or any(len(a)!=n for a in (self.right,self.feature,self.threshold,self.samples,self.successes)):
            raise ValueError('invalid compact tree dimensions')
        if len(self.lower)!=len(FEATURES) or len(self.upper)!=len(FEATURES) or any(
                not math.isfinite(a) or not math.isfinite(b) or a>b for a,b in zip(self.lower,self.upper)):
            raise ValueError('invalid measured feature domain')
        incoming=[0]*n
        for i,(a,b,k,t,s,y) in enumerate(zip(self.left,self.right,self.feature,self.threshold,self.samples,self.successes)):
            if any(type(v) is not int for v in (a,b,k,s,y)) or not math.isfinite(t) or not 0<=y<=s or s<1:
                raise ValueError('invalid compact tree node')
            if a==b==-1:
                if k!=-2: raise ValueError('invalid compact tree leaf')
            else:
                if not i<a<n or not i<b<n or a==b or not 0<=k<len(FEATURES):
                    raise ValueError('invalid compact tree children')
                if self.samples[a]+self.samples[b]!=s or self.successes[a]+self.successes[b]!=y:
                    raise ValueError('inconsistent compact tree counts')
                incoming[a]+=1; incoming[b]+=1
        if incoming[0] or any(v!=1 for v in incoming[1:]):
            raise ValueError('disconnected compact tree')

    def score(self,q):
        x=features(q)
        if any(v<a or v>b for v,a,b in zip(x,self.lower,self.upper)):
            return None
        # Match scikit-learn's float32 decision comparisons at train time.
        x=np.asarray(x,dtype=np.float32)
        i=0
        while self.left[i]!=-1:
            i=self.left[i] if x[self.feature[i]]<=self.threshold[i] else self.right[i]
        return self.successes[i]/self.samples[i],self.samples[i]

    @classmethod
    def fit(cls,x,y):
        from sklearn.tree import DecisionTreeClassifier
        x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=int)
        if x.ndim!=2 or x.shape[1]!=len(FEATURES) or len(x)!=len(y) or len(x)<3 or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():
            raise ValueError('invalid independent group training rows')
        estimator=DecisionTreeClassifier(max_depth=3,min_samples_leaf=3,random_state=914).fit(x,y)
        t=estimator.tree_
        # Count paths explicitly; sklearn versions differ in tree_.value normalization.
        path=estimator.decision_path(x)
        support=np.asarray(path.sum(axis=0)).ravel()
        success=np.asarray(path.T@y).ravel()
        return cls(tuple(map(int,t.children_left)),tuple(map(int,t.children_right)),
                   tuple(map(int,t.feature)),tuple(map(float,t.threshold)),
                   tuple(map(int,support)),tuple(map(int,success)),
                   tuple(map(float,x.min(axis=0))),tuple(map(float,x.max(axis=0))))


@dataclass(frozen=True,slots=True)
class CompactModel:
    sample_rate_hz: float
    buckets: tuple
    profiles: tuple
    trees: tuple  # bucket-major, then profile-major

    def __post_init__(self):
        if not math.isfinite(self.sample_rate_hz) or self.sample_rate_hz<=0:
            raise ValueError('invalid compact model sample rate')
        if (not self.buckets or len(self.buckets)>32 or self.buckets!=tuple(sorted(set(self.buckets)))
                or any(type(b) is not int or not MAC_OVERHEAD_BYTES<b<=MAX_PAYLOAD for b in self.buckets)):
            raise ValueError('invalid trained PDU size buckets')
        if (not self.profiles or len(self.profiles)>90 or len(set(self.profiles))!=len(self.profiles)
                or ROBUST not in self.profiles or len(self.trees)!=len(self.buckets)*len(self.profiles)):
            raise ValueError('invalid compact model profiles or coverage')
        for p in self.profiles: profile_samples(p,self.buckets[0])
        if not all(isinstance(t,CompactTree) for t in self.trees):
            raise ValueError('invalid compact tree model')

    def scores(self,q,wire_bytes,sample_rate_hz):
        features(q)
        if type(wire_bytes) is not int or not MAC_OVERHEAD_BYTES < wire_bytes <= MAX_PAYLOAD:
            raise ValueError('invalid DATA MAC PDU size')
        if sample_rate_hz!=self.sample_rate_hz:
            return ()
        bucket=next((i for i,b in enumerate(self.buckets) if wire_bytes<=b),None)
        if bucket is None:
            return ()
        n=len(self.profiles)
        return tuple((p,score[0],score[1]) for p,t in zip(self.profiles,self.trees[bucket*n:(bucket+1)*n])
                     if (score:=t.score(q)) is not None)

    def to_dict(self):
        from dataclasses import asdict
        return dict(schema_version=1,model_type='phase9_compact_tree',feature_names=list(FEATURES),
                    sample_rate_hz=self.sample_rate_hz,buckets=list(self.buckets),
                    profiles=[list(p) for p in self.profiles],trees=[asdict(t) for t in self.trees])

    @classmethod
    def from_dict(cls,data):
        if data.get('schema_version')!=1 or data.get('model_type')!='phase9_compact_tree' or data.get('feature_names')!=list(FEATURES):
            raise ValueError('compact ACM feature/schema mismatch')
        return cls(data['sample_rate_hz'],tuple(data['buckets']),tuple(tuple(p) for p in data['profiles']),
                   tuple(CompactTree(**{k:tuple(v) for k,v in t.items()}) for t in data['trees']))

    @classmethod
    def load(cls,path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8'))['model'])


def train_experiment(seed=914,levels=(6,10,14,18,22,26,30,36),repeats=5,
                     buckets=DEFAULT_BUCKETS,profiles=DEFAULT_PROFILES):
    """Grouped independent train/test outcomes at every simulated SNR level.

    Last repeat at each level is withheld. Quality is observed only if the
    preceding robust DATA frame actually decodes. Subsequent frame noise is
    independent while nominal AWGN/CFO conditions remain constant.
    """
    if type(seed) is not int or seed<0 or type(repeats) is not int or repeats<4:
        raise ValueError('invalid training seed or repeat count')
    rng=np.random.default_rng(seed)
    tx=AddressedMacPort(11,MacLimits(max_pdu_bytes=max(buckets)))
    rx=AddressedMacPort(22,tx.codec.limits)
    estimator=TrainingQualityEstimator()
    def data(size,pid):
        return MacPacket(11,22,pid,1,PacketKind.DATA,DeliveryPolicy.RELIABLE,
                         rng.bytes(size-MAC_OVERHEAD_BYTES))
    probe=data(min(buckets),0)
    probe_iq=tx.encode(probe,0,*ROBUST)
    rows=[]; missing={'train':0,'test':0}; group=0
    for snr in levels:
        for j in range(repeats):
            group+=1; split='test' if j==repeats-1 else 'train'
            cfo=float(rng.uniform(-1800,1800))
            def impair(iq):
                return WirelessChannel(sample_rate=SAMPLE_RATE,snr_db=float(snr),cfo_hz=cfo,
                                       seed=int(rng.integers(0,2**31))).apply(iq)
            y=impair(probe_iq)
            admitted=rx.receive(y,.01,0).accepted
            if len(admitted)!=1 or admitted[0].packet!=probe:
                missing[split]+=1; continue
            phy=admitted[0].phy
            q=estimator.estimate(y,phy.start_sample,phy.cfo_hz,SAMPLE_RATE)
            if q is None:
                missing[split]+=1; continue
            outcomes=[]
            for b in buckets:
                pkt=data(b,group)
                for p in profiles:
                    x=tx.encode(pkt,group,*p)
                    if x.size!=profile_samples(p,b): raise AssertionError('airtime mismatch')
                    got=rx.receive(impair(x),.01,0).accepted
                    outcomes.append(int(any(r.packet==pkt for r in got)))
            rows.append((group,split,q,tuple(outcomes)))
    train=[r for r in rows if r[1]=='train']; test=[r for r in rows if r[1]=='test']
    trees=tuple(CompactTree.fit([features(r[2]) for r in train],[r[3][i] for r in train])
                for i in range(len(buckets)*len(profiles)))
    model=CompactModel(SAMPLE_RATE,tuple(buckets),tuple(profiles),trees)
    chosen=ok=fallback=0; modes={}
    for _,_,q,outcomes in test:
        for i,b in enumerate(buckets):
            qualified=[(p,prob) for p,prob,support in model.scores(q,b,SAMPLE_RATE) if prob>=.9 and support>=3]
            p=max(qualified,key=lambda v:v[1]/profile_samples(v[0],b))[0] if qualified else ROBUST
            chosen+=1; fallback+=int(not qualified)
            ok+=outcomes[i*len(profiles)+profiles.index(p)]
            key='/'.join(p); modes[key]=modes.get(key,0)+1
    trace=json.dumps([(g,s,features(q),y) for g,s,q,y in rows],separators=(',',':'),allow_nan=False)
    import sklearn
    report=dict(source='simulation',channel='AWGN with constant CFO per group; independent frame noise',
                seed=seed,levels_db=list(levels),repeats=repeats,fit_split='train',
                train_groups=len(train),test_groups=len(test),missing_probe_groups=missing,
                candidate_trials=len(rows)*len(buckets)*len(profiles),heldout_decisions=chosen,
                heldout_crc_successes=ok,heldout_fallbacks=fallback,heldout_profiles=modes,
                target_training_leaf_success=.9,min_training_groups=3,
                trace_sha256=hashlib.sha256(trace.encode()).hexdigest(),numpy=np.__version__,sklearn=sklearn.__version__,
                trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return dict(model=model.to_dict(),training=report)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,default=914)
    args=p.parse_args(argv)
    if args.output.exists(): raise FileExistsError('choose a new model output')
    bundle=train_experiment(seed=args.seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(bundle,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps(bundle['training'],indent=2))


if __name__=='__main__':
    main()
