"""Group-weighted, validation-only probability calibration and metrics."""
from dataclasses import dataclass
import math

import numpy as np

EPS = 1e-6
TEMPERATURES = (.5,.75,1.,1.5,2.,3.,5.)
BIASES = (-2.,-1.,-.5,0.,.5,1.,2.)


def _probabilities(p,multi):
    a=np.asarray(p,dtype=float)
    if (a.ndim!=(2 if multi else 1) or not np.isfinite(a).all()
            or np.any((a<0)|(a>1))):
        raise ValueError("invalid probability array")
    if multi and (a.shape[1]<2 or not np.allclose(a.sum(axis=1),1.,atol=1e-6,rtol=1e-6)):
        raise ValueError("invalid multiclass probabilities")
    return a


def _data(p,y,groups,multi):
    p=_probabilities(p,multi)
    y=np.asarray(y)
    g=np.asarray(groups)
    n=len(p)
    if (y.shape!=(n,) or g.shape!=(n,) or y.dtype.kind not in "biu"
            or np.any(y<0) or np.any(y>=(p.shape[1] if multi else 2))):
        raise ValueError("invalid calibration labels or group IDs")
    if not n:
        return p,y.astype(int),np.empty(0),0
    _,inv,counts=np.unique(g,return_inverse=True,return_counts=True)
    w=1/counts[inv]
    return p,y.astype(int),w/w.sum(),len(counts)


@dataclass(frozen=True)
class ScoreCalibrator:
    kind: str
    temperature: float=1.
    bias: float=0.

    def __post_init__(self):
        if (self.kind not in ("binary","multiclass") or not math.isfinite(self.temperature)
                or not .1<=self.temperature<=10. or not math.isfinite(self.bias)
                or abs(self.bias)>10 or (self.kind=="multiclass" and self.bias!=0.)):
            raise ValueError("invalid calibration parameters")

    def transform(self,p):
        multi=self.kind=="multiclass"
        p=_probabilities(p,multi)
        if self.temperature==1. and self.bias==0.:
            return p.copy()
        if multi:
            z=np.log(np.clip(p,EPS,1.))/self.temperature
            z=np.exp(z-z.max(axis=1,keepdims=True))
            return z/z.sum(axis=1,keepdims=True)
        z=(np.log(np.clip(p,EPS,1-EPS))-np.log1p(-np.clip(p,EPS,1-EPS)))/self.temperature+self.bias
        return 1/(1+np.exp(-np.clip(z,-700,700)))


def probability_metrics(p,y,groups,kind):
    if kind not in ("binary","multiclass"):
        raise ValueError("invalid calibration kind")
    multi=kind=="multiclass"
    p,y,w,n_groups=_data(p,y,groups,multi)
    if not len(y):
        return dict(rows=0,groups=0,brier=None,log_loss=None,ece=None)
    if multi:
        target=np.eye(p.shape[1])[y]
        brier=np.sum((p-target)**2,axis=1)
        nll=-np.log(np.clip(p[np.arange(len(y)),y],EPS,1.))
        confidence=p.max(axis=1)
        observed=(p.argmax(axis=1)==y).astype(float)
    else:
        brier=(p-y)**2
        q=np.clip(p,EPS,1-EPS)
        nll=-(y*np.log(q)+(1-y)*np.log1p(-q))
        confidence=p
        observed=y
    # Fixed equal-width bins; weight by independent group, not row count.
    bins=np.minimum((confidence*10).astype(int),9)
    ece=sum(abs(float(np.sum(w[bins==b]*(confidence[bins==b]-observed[bins==b])))) for b in range(10))
    return dict(rows=len(y),groups=n_groups,brier=float(w@brier),
                log_loss=float(w@nll),ece=ece)


def fit_calibrator(p,y,groups,kind,min_groups=3):
    if kind not in ("binary","multiclass") or type(min_groups) is not int or min_groups<1:
        raise ValueError("invalid calibration configuration")
    multi=kind=="multiclass"
    p,y,w,n_groups=_data(p,y,groups,multi)
    identity=ScoreCalibrator(kind)
    before=probability_metrics(p,y,groups,kind)
    reason="fitted"
    best=identity
    if n_groups<min_groups:
        reason="insufficient_validation_groups"
    elif len(np.unique(y))<2:
        reason="single_validation_class"
    else:
        # Predetermined small grid. Regularize toward identity on small data.
        best_key=(before["log_loss"],0.,0.,0.)
        for t in TEMPERATURES:
            for b in (0.,) if multi else BIASES:
                candidate=ScoreCalibrator(kind,t,b)
                nll=probability_metrics(candidate.transform(p),y,groups,kind)["log_loss"]
                cost=nll+.01*(math.log(t)**2+b*b)
                key=(cost,abs(math.log(t))+abs(b),t,b)
                if key<best_key:
                    best,best_key=candidate,key
    return best,dict(status=reason,fit_split="validation",before=before,
                     after=probability_metrics(best.transform(p),y,groups,kind))
