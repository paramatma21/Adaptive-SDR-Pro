"""Constellation-independent soft demapping for complex AWGN."""
import numpy as np

def demap_llr(samples,constellation,labels,noise_variance,method="maxlog"):
    """Return (..., bits_per_symbol) LLRs; positive favors zero.
    
    noise_variance is E[|complex noise|**2]. Labels must be explicit
    and match the transmitter mapping.
    """
    y=np.asarray(samples,dtype=complex)
    c=np.asarray(constellation,dtype=complex)
    b=np.asarray(labels)
    if c.ndim!=1 or len(c)<2 or len(np.unique(c))!=len(c) or not np.isfinite(c).all():
        raise ValueError("invalid constellation")
    if b.ndim!=2 or b.shape[0]!=len(c) or b.shape[1]<1 or len(c)!=2**b.shape[1] or not np.isin(b,[0,1]).all() or len(np.unique(b,axis=0))!=len(c):
        raise ValueError("invalid labels")
    if not np.isfinite(y).all() or not np.isscalar(noise_variance) or not np.isfinite(noise_variance) or noise_variance<=0:
        raise ValueError("invalid samples or noise variance")
    if method not in ("maxlog","exact"):
        raise ValueError("invalid method")
    metric=-np.abs(y[...,None]-c)**2/noise_variance
    result=[]
    for i in range(b.shape[1]):
        a=metric[...,b[:,i]==0]
        d=metric[...,b[:,i]==1]
        if method=="maxlog":
            result.append(np.max(a,axis=-1)-np.max(d,axis=-1))
        else:
            result.append(np.logaddexp.reduce(a,axis=-1)-np.logaddexp.reduce(d,axis=-1))
    return np.stack(result,axis=-1)
