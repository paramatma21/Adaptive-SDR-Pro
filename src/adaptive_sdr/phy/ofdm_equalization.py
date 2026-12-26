"""Reference pilot LS estimation and one-tap OFDM equalization."""
import numpy as np

def _finite(x):
    a=np.asarray(x,dtype=complex)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    return a

def estimate_ls(received,known):
    y,p=_finite(received),_finite(known)
    if np.any(abs(p)==0):
        raise ValueError("zero training symbol")
    return y/p

def interpolate_channel(pilot_bins,estimates,target_bins):
    """Linear complex interpolation in signed frequency-bin coordinates.
    Outside the pilot span, hold the nearest pilot estimate.
    """
    p=np.asarray(pilot_bins)
    t=np.asarray(target_bins)
    h=_finite(estimates)
    if p.ndim!=1 or not len(p) or t.ndim!=1 or not np.issubdtype(p.dtype,np.integer) or not np.issubdtype(t.dtype,np.integer) or len(np.unique(p))!=len(p) or h.ndim<1 or h.shape[-1]!=len(p):
        raise ValueError("invalid pilot or target bins")
    order=np.argsort(p)
    flat=h.reshape(-1,len(p))
    out=np.empty((len(flat),len(t)),complex)
    for i,row in enumerate(flat):
        out[i]=np.interp(t,p[order],row[order])
    return out.reshape(h.shape[:-1]+(len(t),))

def equalize_zf(received,channel,min_gain=1e-8):
    y,h=_finite(received),_finite(channel)
    if not np.isfinite(min_gain) or min_gain<=0:
        raise ValueError("invalid gain threshold")
    y,h=np.broadcast_arrays(y,h)
    return np.divide(y,h,out=np.zeros_like(y),where=abs(h)>=min_gain)

def equalize_mmse(received,channel,noise_variance,symbol_power=1.0):
    y,h=_finite(received),_finite(channel)
    if not np.isfinite(noise_variance) or noise_variance<0 or not np.isfinite(symbol_power) or symbol_power<=0:
        raise ValueError("invalid noise or symbol power")
    y,h=np.broadcast_arrays(y,h)
    den=abs(h)**2+noise_variance/symbol_power
    return np.divide(y*h.conj(),den,out=np.zeros_like(y),where=den>0)
