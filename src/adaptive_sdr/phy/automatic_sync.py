"""Buffered integer-sample timing and CFO search for the reference OFDM PHY."""
from dataclasses import dataclass
import numpy as np
from .frame_detection import FrameDetector
from .ofdm_sync import estimate_cfo, correct_cfo

@dataclass(frozen=True)
class Synchronization:
    index: int
    cfo_hz: float
    score: float

class AutomaticSync:
    def __init__(self,fft_size=64,cp_length=16,sample_rate=4e6,threshold=0.8):
        self.detector=FrameDetector(fft_size,cp_length,threshold)
        if not np.isfinite(sample_rate) or sample_rate<=0:
            raise ValueError("invalid sample rate")
        self.fft_size=fft_size
        self.cp_length=cp_length
        self.sample_rate=sample_rate

    def detect(self,samples):
        x=np.asarray(samples,dtype=complex)
        if x.ndim!=1 or not np.isfinite(x).all():
            raise ValueError("invalid IQ buffer")
        if len(x)<len(self.detector.reference):
            return []
        # Search coarse CFO hypotheses across the repeated-half ambiguity range.
        spacing=self.sample_rate/self.fft_size
        candidates={}
        for coarse in np.linspace(-spacing,spacing,17):
            corrected=correct_cfo(x,float(coarse),self.sample_rate)
            for d in self.detector.detect(corrected):
                start=d.index+self.cp_length
                repeated=x[start:start+self.fft_size]
                fine=estimate_cfo(repeated,self.fft_size//2,self.sample_rate)
                ref=self.detector.reference
                segment=correct_cfo(x[d.index:d.index+len(ref)],fine,self.sample_rate)
                denom=np.linalg.norm(segment)*np.linalg.norm(ref)
                score=float(abs(np.vdot(ref,segment))/denom) if denom else 0.
                if score>=self.detector.threshold:
                    old=candidates.get(d.index)
                    if old is None or score>old.score:
                        candidates[d.index]=Synchronization(d.index,float(fine),min(score,1.))
        selected=[]
        for d in sorted(candidates.values(),key=lambda a:-a.score):
            if all(abs(d.index-a.index)>=len(self.detector.reference) for a in selected):
                selected.append(d)
        return sorted(selected,key=lambda a:a.index)

    def correct(self,samples,detection):
        x=np.asarray(samples,dtype=complex)
        if x.ndim!=1 or not np.isfinite(x).all() or not 0<=detection.index<len(x):
            raise ValueError("invalid samples or detection")
        return correct_cfo(x[detection.index:],detection.cfo_hz,self.sample_rate)
