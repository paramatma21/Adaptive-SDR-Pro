"""Pilot-position sample clock estimation and reference resampling."""
import numpy as np
from .synchronization import _vector


def estimate_clock_ppm(expected,observed):
    x=np.asarray(expected,dtype=float)
    y=np.asarray(observed,dtype=float)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x)<=0) or np.any(np.diff(y)<=0):
        raise ValueError("ordered matching pilot positions required")
    t=x-x.mean()
    return float((np.dot(t,y-y.mean())/np.dot(t,t)-1)*1e6)


class ClockResampler:
    """Streaming linear interpolator; positive ppm means excess RX samples."""
    def __init__(self,ppm):
        if not np.isfinite(ppm) or abs(ppm)>100000:
            raise ValueError("invalid clock offset")
        self.step=1+ppm*1e-6
        self.position=0.0
        self.buffer=np.empty(0,dtype=complex)

    def process(self,iq):
        self.buffer=np.concatenate((self.buffer,_vector(iq)))
        out=[]
        while self.position+1<len(self.buffer):
            i=int(self.position)
            f=self.position-i
            out.append(self.buffer[i]*(1-f)+self.buffer[i+1]*f)
            self.position+=self.step
        drop=min(int(self.position),len(self.buffer)-1)
        self.buffer=self.buffer[drop:]
        self.position-=drop
        return np.asarray(out,dtype=complex)
