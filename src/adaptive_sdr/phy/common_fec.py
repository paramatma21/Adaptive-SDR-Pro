"""Fixed-block reference adapters. Positive LLR favors zero.
Decoder output is not an integrity guarantee; use an outer CRC.
"""
import numpy as np
from . import block_codes, convolutional, viterbi, turbo, ldpc, polar

class FEC:
    def __init__(self,name):
        self.name=name
        sizes={"none":(8,8),"repetition":(8,24),"hamming":(4,7),
               "bch":(7,15),"convolutional":(32,76),"reed_solomon":(128,256),
               "turbo":(32,96),"ldpc":(4,8),"polar":(4,8)}
        if name not in sizes:
            raise ValueError("unknown FEC")
        self.k,self.n=sizes[name]
        if name=="reed_solomon":
            from .reed_solomon import ReedSolomon
            self.code=ReedSolomon(16)
        elif name=="ldpc":
            self.code=ldpc.reference_code()
        elif name=="polar":
            self.code=polar.Polar(8,[3,5,6,7])
        elif name=="turbo":
            self.permutation=np.random.default_rng(42).permutation(self.k)

    @property
    def rate(self):
        return self.k/self.n

    def encode(self,bits):
        x=np.asarray(bits)
        # FEC blocks are small; avoid np.isin's general-purpose setup cost.
        if x.shape!=(self.k,) or not ((x==0)|(x==1)).all():
            raise ValueError("invalid information block")
        x=x.astype(np.uint8)
        name=self.name
        if name=="none": return x
        if name=="repetition": return np.repeat(x,3)
        if name=="hamming": return block_codes.hamming_encode(x)
        if name=="bch": return block_codes.bch_encode(x)
        if name=="convolutional": return convolutional.encode(x)[0]
        if name=="reed_solomon":
            return np.unpackbits(np.frombuffer(self.code.encode(np.packbits(x).tobytes()),dtype=np.uint8))
        if name=="turbo": return turbo.encode(x,self.permutation)
        return self.code.encode(x)

    def decode(self,llr):
        x=np.asarray(llr,dtype=float)
        if x.shape!=(self.n,) or not np.isfinite(x).all():
            raise ValueError("invalid LLR block")
        b=(x<0).astype(np.uint8)
        name=self.name
        if name=="none": return b
        if name=="repetition": return (x.reshape(-1,3).sum(axis=1)<0).astype(np.uint8)
        if name=="hamming": return block_codes.hamming_decode(b)[0]
        if name=="bch": return block_codes.bch_decode(b)[0]
        if name=="convolutional": return viterbi.decode(x,soft=True)
        if name=="reed_solomon":
            return np.unpackbits(np.frombuffer(self.code.decode(np.packbits(b).tobytes())[0],dtype=np.uint8))
        if name=="turbo": return turbo.decode(x,self.permutation)
        if name=="ldpc":
            bits,ok,_=self.code.decode(x)
            if not ok: raise ValueError("LDPC did not converge")
            return bits
        return self.code.decode(x)
