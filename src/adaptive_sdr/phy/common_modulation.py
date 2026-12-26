"""Reference Gray-labelled PSK and rectangular QAM interface."""
import numpy as np
from .transceiver_config import MODULATIONS
from .soft_demod import demap_llr

class Modulation:
    def __init__(self,name):
        if name not in MODULATIONS:
            raise ValueError("unknown modulation")
        self.name=name
        self.bits_per_symbol=k=MODULATIONS[name]
        n=1<<k
        self.labels=((np.arange(n)[:,None]>>np.arange(k-1,-1,-1))&1).astype(np.uint8)
        if name.endswith("PSK"):
            a=np.arange(n)
            points=np.empty(n,complex)
            points[a^(a>>1)]=np.exp(2j*np.pi*a/n)
        else:
            def levels(b):
                a=np.arange(1<<b)
                out=np.empty(len(a))
                out[a^(a>>1)]=2*a-len(a)+1
                return out
            points=(levels((k+1)//2)[:,None]+1j*levels(k//2)[None,:]).ravel()
        self.constellation=points/np.sqrt(np.mean(abs(points)**2))
        self.constellation.setflags(write=False)
        self.labels.setflags(write=False)

    def modulate(self,bits):
        b=np.asarray(bits)
        k=self.bits_per_symbol
        if b.ndim!=1 or b.size%k or not np.isin(b,[0,1]).all():
            raise ValueError("invalid bit stream")
        idx=b.astype(np.int64).reshape(-1,k)@(1<<np.arange(k-1,-1,-1))
        return self.constellation[idx]

    def soft(self,samples,noise_variance,method="maxlog"):
        return demap_llr(samples,self.constellation,self.labels,noise_variance,method)

    def hard(self,samples):
        x=np.asarray(samples,dtype=complex)
        if not np.isfinite(x).all():
            raise ValueError("invalid samples")
        return self.labels[np.argmin(abs(x[...,None]-self.constellation)**2,axis=-1)]
