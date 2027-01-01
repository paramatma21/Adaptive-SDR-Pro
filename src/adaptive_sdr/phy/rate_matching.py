"""Reference rate matching for fixed-block FEC; positive LLR favors zero."""
import math
import numpy as np
from .common_fec import FEC

class RateMatcher:
    def __init__(self,mother_length,target_length):
        if type(mother_length) is not int or type(target_length) is not int or min(mother_length,target_length)<1:
            raise ValueError("positive integer lengths required")
        self.mother_length=mother_length
        self.target_length=target_length
        # Spread punctures or repeated positions uniformly across the block.
        self.indices=(np.arange(target_length,dtype=np.int64)*mother_length)//target_length
        self.indices.setflags(write=False)

    def match(self,bits):
        x=np.asarray(bits)
        # Direct comparisons avoid np.isin's sorting/setup overhead on tiny FEC blocks.
        if x.shape!=(self.mother_length,) or not ((x==0)|(x==1)).all():
            raise ValueError("invalid mother block")
        return x[self.indices].astype(np.uint8)

    def recover(self,llr):
        x=np.asarray(llr,dtype=float)
        if x.shape!=(self.target_length,) or not np.isfinite(x).all():
            raise ValueError("invalid matched LLR")
        out=np.zeros(self.mother_length)
        np.add.at(out,self.indices,x)
        if not np.isfinite(out).all():
            raise ValueError("LLR accumulation overflow")
        return out

class RateMatchedFEC:
    def __init__(self,name,target_rate=None):
        self.fec=FEC(name)
        self.k=self.fec.k
        if target_rate is None:
            n=self.fec.n
        else:
            if not math.isfinite(target_rate) or not 0<target_rate<=1:
                raise ValueError("invalid target rate")
            n=math.ceil(self.k/target_rate)
        # Hard-decision block decoders do not consume erasure LLRs.
        # Restrict puncturing to soft-input coded families.
        if n<self.fec.n and name not in ("repetition","convolutional","turbo","ldpc","polar"):
            raise ValueError("puncturing unsupported for this decoder")
        self.n=n
        self.matcher=RateMatcher(self.fec.n,n)

    @property
    def rate(self):
        return self.k/self.n

    def encode(self,bits):
        return self.matcher.match(self.fec.encode(bits))

    def decode(self,llr):
        return self.fec.decode(self.matcher.recover(llr))
