"""Linear scalar and finite-block convolutional equalizers."""
import numpy as np
from .synchronization import _vector
from .channel_estimation import training_matrix


def equalize_flat(iq,channel,noise_variance=0.0,symbol_variance=1.0):
    y=_vector(iq)
    h=np.asarray(channel,dtype=complex)
    if h.ndim>1 or (h.ndim==1 and len(h) not in (1,len(y))) or not np.isfinite(h).all():
        raise ValueError("invalid channel")
    if not np.isfinite([noise_variance,symbol_variance]).all() or noise_variance<0 or symbol_variance<=0:
        raise ValueError("invalid variances")
    d=np.abs(h)**2+noise_variance/symbol_variance
    if np.any(d==0):
        raise ValueError("zero channel gain")
    return y*np.conj(h)/d


def equalize_fir(iq,channel,noise_variance=0.0,symbol_variance=1.0):
    """Full linear convolution observation; dense reference solver."""
    y,h=_vector(iq),_vector(channel)
    n=len(y)-len(h)+1
    if n<1 or not np.isfinite([noise_variance,symbol_variance]).all() or noise_variance<0 or symbol_variance<=0:
        raise ValueError("invalid observation or variances")
    if n>2048:
        raise ValueError("dense reference limited to 2048 symbols")
    a=np.column_stack([np.pad(h,(k,n-1-k)) for k in range(n)])
    if noise_variance==0:
        x,_,rank,_=np.linalg.lstsq(a,y,rcond=None)
        if rank<n:
            raise ValueError("rank deficient channel")
        return x
    return np.linalg.solve(a.conj().T@a+noise_variance/symbol_variance*np.eye(n),a.conj().T@y)
