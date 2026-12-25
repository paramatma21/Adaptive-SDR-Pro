"""Stateful supervised complex LMS, NLMS and RLS FIR equalizers."""
import numpy as np
from .synchronization import _vector


class AdaptiveEqualizer:
    def __init__(self,taps=5,method="nlms",step=0.1,forgetting=0.995,delta=1.0):
        if not isinstance(taps,int) or taps<1 or method not in ("lms","nlms","rls") or not np.isfinite([step,forgetting,delta]).all() or not 0<step<2 or not 0<forgetting<=1 or delta<=0:
            raise ValueError("invalid equalizer parameters")
        self.method,self.step,self.forgetting=method,step,forgetting
        self.weights=np.zeros(taps,dtype=complex)
        self.history=np.zeros(taps,dtype=complex)
        self.inverse_covariance=np.eye(taps,dtype=complex)/delta if method=="rls" else None

    def process(self,iq,desired=None):
        x=_vector(iq)
        d=None if desired is None else _vector(desired)
        if d is not None and d.shape!=x.shape:
            raise ValueError("training length mismatch")
        y=np.empty_like(x)
        for i,s in enumerate(x):
            self.history[1:]=self.history[:-1]
            self.history[0]=s
            u=self.history
            y[i]=np.vdot(self.weights,u)
            if d is None:
                continue
            e=d[i]-y[i]
            if self.method=="rls":
                p=self.inverse_covariance
                v=p@u
                k=v/(self.forgetting+np.vdot(u,v).real)
                self.weights+=k*np.conj(e)
                p=(p-np.outer(k,v.conj()))/self.forgetting
                self.inverse_covariance=(p+p.conj().T)/2
            else:
                mu=self.step
                if self.method=="nlms":
                    mu/=1e-12+np.vdot(u,u).real
                self.weights+=mu*u*np.conj(e)
        return y
