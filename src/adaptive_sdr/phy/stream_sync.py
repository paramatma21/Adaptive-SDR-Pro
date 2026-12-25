"""Bounded-state streaming preamble detection and carrier correction."""
import numpy as np
from .synchronization import _vector,preamble_scores


class StreamingPreambleDetector:
    def __init__(self,preamble,threshold=0.85,holdoff=None):
        self.preamble=_vector(preamble).copy()
        if not np.any(self.preamble) or not np.isfinite(threshold) or not 0<threshold<=1:
            raise ValueError("invalid preamble or threshold")
        self.threshold=threshold
        self.holdoff=len(self.preamble) if holdoff is None else holdoff
        if not isinstance(self.holdoff,int) or self.holdoff<1:
            raise ValueError("invalid holdoff")
        self.tail=np.empty(0,dtype=complex)
        self.samples=0
        self.next_allowed=0

    def process(self,iq):
        x=_vector(iq)
        z=np.concatenate((self.tail,x))
        start=self.samples-len(self.tail)
        self.samples+=len(x)
        n=len(self.preamble)
        events=[]
        if len(z)>=n:
            scores=preamble_scores(z,self.preamble)
            for k in np.flatnonzero(scores>=self.threshold):
                index=start+int(k)
                if index>=self.next_allowed:
                    events.append((index,float(scores[k])))
                    self.next_allowed=index+self.holdoff
        self.tail=z[-(n-1):].copy() if n>1 else np.empty(0,dtype=complex)
        return events


class StreamingFrequencyCorrector:
    def __init__(self,sample_rate,offset_hz=0.0):
        if not np.isfinite(sample_rate) or sample_rate<=0:
            raise ValueError("invalid sample rate")
        self.sample_rate=float(sample_rate)
        self.phase=0.0
        self.set_offset(offset_hz)

    def set_offset(self,offset_hz):
        if not np.isfinite(offset_hz):
            raise ValueError("invalid offset")
        self.offset_hz=float(offset_hz)

    def process(self,iq):
        x=_vector(iq)
        step=2*np.pi*self.offset_hz/self.sample_rate
        y=x*np.exp(-1j*(self.phase+step*np.arange(len(x))))
        self.phase=float((self.phase+step*len(x))%(2*np.pi))
        return y
