"""Digital amplitude normalization and stateful automatic gain control."""
import numpy as np
from .synchronization import _vector


def normalize_rms(iq,target=1.0):
    x=_vector(iq)
    if not np.isfinite(target) or target<=0:
        raise ValueError("invalid target")
    rms=np.sqrt(np.mean(np.abs(x)**2))
    return x*(target/rms) if rms>0 else x.copy()


class AutomaticGainControl:
    """Bounded digital gain with asymmetric attack and release."""
    def __init__(self,target=0.5,attack=0.1,release=0.01,min_gain=0.01,max_gain=100.0):
        if not np.isfinite([target,attack,release,min_gain,max_gain]).all() or target<=0 or not 0<attack<=1 or not 0<release<=1 or not 0<min_gain<=1<=max_gain:
            raise ValueError("invalid AGC parameters")
        self.target,self.attack,self.release=target,attack,release
        self.min_gain,self.max_gain=min_gain,max_gain
        self.gain=1.0
        self.power=target**2

    def process(self,iq):
        x=_vector(iq)
        y=np.empty_like(x)
        for i,s in enumerate(x):
            p=abs(s)**2
            rate=self.attack if p>self.power else self.release
            self.power+=(p-self.power)*rate
            self.gain=float(np.clip(self.target/np.sqrt(max(self.power,1e-24)),self.min_gain,self.max_gain))
            y[i]=s*self.gain
        return y
