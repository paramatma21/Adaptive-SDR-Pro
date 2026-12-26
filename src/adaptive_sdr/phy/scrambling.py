"""Configurable additive binary LFSR scrambler."""
import numpy as np

class Scrambler:
    def __init__(self, width=7, taps=(0,3), seed=127):
        if not isinstance(width,int) or not 2<=width<=63:
            raise ValueError("invalid width")
        if not isinstance(seed,int) or not 0<seed<(1<<width):
            raise ValueError("invalid seed")
        taps=tuple(taps)
        if not taps or len(set(taps))!=len(taps) or any(not isinstance(t,int) or not 0<=t<width for t in taps) or 0 not in taps:
            raise ValueError("invalid taps")
        self.width=width
        self.taps=taps
        self.seed=seed
        self.reset()

    def reset(self):
        self.state=self.seed

    def sequence(self,length):
        if not isinstance(length,int) or length<0:
            raise ValueError("invalid length")
        out=np.empty(length,dtype=np.uint8)
        for i in range(length):
            out[i]=self.state&1
            feedback=0
            for t in self.taps:
                feedback^=(self.state>>t)&1
            self.state=(self.state>>1)|(feedback<<(self.width-1))
        return out

    def scramble(self,bits):
        x=np.asarray(bits)
        if x.ndim!=1 or not np.isin(x,[0,1]).all():
            raise ValueError("invalid binary input")
        return x.astype(np.uint8)^self.sequence(len(x))

    descramble=scramble
