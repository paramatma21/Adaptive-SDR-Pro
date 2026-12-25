"""Reference stateful decision feedback and constant modulus equalizers."""
import numpy as np
from .synchronization import _vector


class DecisionFeedbackEqualizer:
    def __init__(self,feedforward=5,feedback=3,step=0.05,points=(-1,1)):
        if not isinstance(feedforward,int) or not isinstance(feedback,int) or min(feedforward,feedback)<1 or not np.isfinite(step) or not 0<step<1:
            raise ValueError("invalid DFE parameters")
        self.points=_vector(points)
        self.step=step
        self.x=np.zeros(feedforward,dtype=complex)
        self.d=np.zeros(feedback,dtype=complex)
        self.w=np.zeros(feedforward+feedback,dtype=complex)
        self.w[0]=1

    def process(self,iq,desired=None,adapt=True):
        x=_vector(iq)
        d=None if desired is None else _vector(desired)
        if d is not None and d.shape!=x.shape:
            raise ValueError("training length mismatch")
        y=np.empty_like(x)
        for i,s in enumerate(x):
            self.x[1:]=self.x[:-1]
            self.x[0]=s
            u=np.r_[self.x,self.d]
            y[i]=np.vdot(self.w,u)
            decision=self.points[np.argmin(abs(self.points-y[i]))] if d is None else d[i]
            if adapt:
                self.w+=self.step*u*np.conj(decision-y[i])/(1e-12+np.vdot(u,u).real)
            self.d[1:]=self.d[:-1]
            self.d[0]=decision
        return y


class ConstantModulusEqualizer:
    def __init__(self,taps=5,step=0.001,target=1.0):
        if not isinstance(taps,int) or taps<1 or not np.isfinite([step,target]).all() or step<=0 or target<=0:
            raise ValueError("invalid CMA parameters")
        self.step,self.target=step,target
        self.w=np.zeros(taps,dtype=complex)
        self.w[0]=1
        self.x=np.zeros(taps,dtype=complex)

    def process(self,iq,adapt=True):
        x=_vector(iq)
        y=np.empty_like(x)
        for i,s in enumerate(x):
            self.x[1:]=self.x[:-1]
            self.x[0]=s
            z=np.vdot(self.w,self.x)
            y[i]=z
            if adapt:
                self.w+=self.step*self.x*np.conj(z)*(self.target-abs(z)**2)
                if not np.isfinite(self.w).all():
                    raise FloatingPointError("CMA diverged")
        return y
