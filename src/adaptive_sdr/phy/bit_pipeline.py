"""Reference frame-level scrambling, block FEC and interleaving."""
import numpy as np
from .scrambling import Scrambler
from .interleaving import Interleaver
from .rate_matching import RateMatchedFEC

class BitPipeline:
    def __init__(self,coding,target_rate=None,scrambler_seed=127,interleaver_seed=42):
        self.fec=RateMatchedFEC(coding,target_rate)
        Scrambler(seed=scrambler_seed)
        if type(interleaver_seed) is not int or interleaver_seed<0:
            raise ValueError("invalid interleaver seed")
        self.scrambler_seed=scrambler_seed
        self.interleaver_seed=interleaver_seed

    def encoded_length(self,length):
        if type(length) is not int or length<0:
            raise ValueError("invalid information length")
        return ((length+self.fec.k-1)//self.fec.k)*self.fec.n

    def encode(self,bits):
        x=np.asarray(bits)
        # Direct comparisons are cheaper than np.isin for repeated small blocks.
        if x.ndim!=1 or not ((x==0)|(x==1)).all():
            raise ValueError("invalid bits")
        n=self.encoded_length(len(x))
        if not n:
            return np.empty(0,dtype=np.uint8)
        blocks=n//self.fec.n
        padded=np.pad(x.astype(np.uint8),(0,blocks*self.fec.k-len(x)))
        scrambled=Scrambler(seed=self.scrambler_seed).scramble(padded)
        coded=np.concatenate([self.fec.encode(b) for b in scrambled.reshape(-1,self.fec.k)])
        return Interleaver.random(n,self.interleaver_seed).interleave(coded)

    def decode(self,llr,information_length):
        n=self.encoded_length(information_length)
        x=np.asarray(llr,dtype=float)
        if x.shape!=(n,) or not np.isfinite(x).all():
            raise ValueError("invalid LLR stream")
        if not n:
            return np.empty(0,dtype=np.uint8)
        ordered=Interleaver.random(n,self.interleaver_seed).deinterleave(x)
        decoded=np.concatenate([self.fec.decode(b) for b in ordered.reshape(-1,self.fec.n)])
        return Scrambler(seed=self.scrambler_seed).descramble(decoded)[:information_length]
