"""Channel-aware max-log soft demapping in the received signal domain."""
import numpy as np
from .common_modulation import Modulation

def subcarrier_llr(received,channel,noise_variance,modulation,chunk_size=256):
    y,h,v=np.broadcast_arrays(np.asarray(received,complex),np.asarray(channel,complex),np.asarray(noise_variance,float))
    if not np.isfinite(y).all() or not np.isfinite(h).all() or not np.isfinite(v).all() or np.any(v<=0):
        raise ValueError("invalid channel observations")
    if type(chunk_size) is not int or chunk_size<1:
        raise ValueError("invalid chunk size")
    m=Modulation(modulation)
    out=np.empty((y.size,m.bits_per_symbol))
    y,h,v=y.ravel(),h.ravel(),v.ravel()
    for i in range(0,len(y),chunk_size):
        s=slice(i,i+chunk_size)
        metric=abs(y[s,None]-h[s,None]*m.constellation)**2/v[s,None]
        for k in range(m.bits_per_symbol):
            zero=m.labels[:,k]==0
            out[s,k]=metric[:,~zero].min(axis=1)-metric[:,zero].min(axis=1)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite LLR")
    return out.reshape(np.broadcast_shapes(np.shape(received),np.shape(channel),np.shape(noise_variance))+(m.bits_per_symbol,))

class ChannelAwareDemapper:
    """Use the trained channel tracker and its per-symbol pilot gain."""
    def __init__(self,tracker):
        self.tracker=tracker

    def soft(self,blocks,modulation,noise_variance):
        _,gain,_=self.tracker.track(blocks)
        data,_=self.tracker.tx.allocation.extract(self.tracker._fft(blocks))
        h=gain[...,None]*self.tracker.channel[0]
        h=np.where(abs(h)>=self.tracker.min_gain,h,0)
        return subcarrier_llr(data,h,noise_variance,modulation)
