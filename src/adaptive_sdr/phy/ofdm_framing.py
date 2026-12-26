"""OFDM cyclic prefix and explicit signed-bin allocation."""
import numpy as np

def add_cp(samples,length):
    x=np.asarray(samples)
    if x.ndim<1 or not isinstance(length,int) or not 0<=length<=x.shape[-1]:
        raise ValueError("invalid cyclic prefix")
    return np.concatenate((x[...,-length:],x),axis=-1) if length else x.copy()

def remove_cp(samples,length,fft_size):
    x=np.asarray(samples)
    if not isinstance(fft_size,int) or fft_size<1 or not isinstance(length,int) or not 0<=length<=fft_size or x.ndim<1 or x.shape[-1]!=fft_size+length:
        raise ValueError("invalid OFDM block")
    return x[...,length:].copy()

class SubcarrierAllocation:
    def __init__(self,fft_size,data_bins,pilot_bins=()):
        if not isinstance(fft_size,int) or fft_size<2 or fft_size&(fft_size-1):
            raise ValueError("invalid FFT size")
        self.fft_size=fft_size
        def validate(bins):
            p=np.asarray(bins)
            if p.ndim!=1 or (p.size and not np.issubdtype(p.dtype,np.integer)) or np.any(p<-fft_size//2) or np.any(p>=fft_size//2) or np.any(p==0) or len(np.unique(p))!=len(p):
                raise ValueError("invalid signed bins")
            return p.astype(np.intp)
        self.data_bins=validate(data_bins)
        self.pilot_bins=validate(pilot_bins)
        if not len(self.data_bins) or np.intersect1d(self.data_bins,self.pilot_bins).size:
            raise ValueError("empty data or overlapping bins")
        self.data_bins.flags.writeable=False
        self.pilot_bins.flags.writeable=False

    def allocate(self,data,pilots=None):
        d=np.asarray(data,dtype=complex)
        if d.ndim<1 or d.shape[-1]!=len(self.data_bins) or not np.isfinite(d).all():
            raise ValueError("invalid data symbols")
        p=np.asarray([] if pilots is None else pilots,dtype=complex)
        if p.ndim<1 or p.shape[-1]!=len(self.pilot_bins) or not np.isfinite(p).all():
            raise ValueError("invalid pilot symbols")
        out=np.zeros(d.shape[:-1]+(self.fft_size,),dtype=complex)
        out[...,self.data_bins]=d
        out[...,self.pilot_bins]=np.broadcast_to(p,d.shape[:-1]+(len(self.pilot_bins),))
        return out

    def extract(self,symbols):
        x=np.asarray(symbols)
        if x.ndim<1 or x.shape[-1]!=self.fft_size:
            raise ValueError("invalid frequency-domain block")
        return x[...,self.data_bins],x[...,self.pilot_bins]
