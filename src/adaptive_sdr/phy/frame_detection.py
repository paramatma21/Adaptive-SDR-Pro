"""Buffered OFDM preamble detection using normalized matched correlation."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import correlate, find_peaks
from .advanced_ofdm_tx import AdvancedOFDMTransmitter

@dataclass(frozen=True)
class Detection:
    index: int
    score: float

class FrameDetector:
    def __init__(self,fft_size=64,cp_length=16,threshold=0.8):
        if not np.isfinite(threshold) or not 0<threshold<=1:
            raise ValueError("invalid threshold")
        self.reference=AdvancedOFDMTransmitter(fft_size,cp_length).training().ravel()
        self.threshold=threshold

    def scores(self,samples):
        x=np.asarray(samples,dtype=complex)
        if x.ndim!=1 or not np.isfinite(x).all():
            raise ValueError("invalid IQ buffer")
        n=len(self.reference)
        if len(x)<n:
            return np.empty(0)
        corr=correlate(x,self.reference,mode="valid",method="auto")
        power=correlate(abs(x)**2,np.ones(n),mode="valid",method="auto")
        denom=np.sqrt(np.maximum(power,0)*np.vdot(self.reference,self.reference).real)
        score=np.divide(abs(corr),denom,out=np.zeros_like(denom),where=denom>0)
        return np.clip(score,0,1)

    def detect(self,samples):
        s=self.scores(samples)
        if not len(s):
            return []
        peaks,_=find_peaks(np.r_[-1.,s,-1.],height=self.threshold,distance=len(self.reference))
        return [Detection(int(i-1),float(s[i-1])) for i in peaks]
