"""Vectorized CPU and optional CUDA frequency correction."""
import numpy as np
from .synchronization import _vector


def correct_cpu(iq,sample_rate,offset_hz):
    x=_vector(iq)
    if not np.isfinite([sample_rate,offset_hz]).all() or sample_rate<=0:
        raise ValueError("invalid frequency parameters")
    return x*np.exp(-2j*np.pi*offset_hz*np.arange(len(x))/sample_rate)


def correct_cuda(iq,sample_rate,offset_hz):
    x=_vector(iq)
    if not np.isfinite([sample_rate,offset_hz]).all() or sample_rate<=0:
        raise ValueError("invalid frequency parameters")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    t=torch.arange(len(x),device="cuda",dtype=torch.float64)
    y=torch.as_tensor(x,device="cuda")*torch.exp((-2j*np.pi*offset_hz/sample_rate)*t)
    return y.cpu().numpy()


def flat_cpu(iq,channel,noise_variance=0.0):
    from .equalization import equalize_flat
    return equalize_flat(iq,channel,noise_variance)


def flat_cuda(iq,channel,noise_variance=0.0):
    x=_vector(iq)
    h=np.asarray(channel,dtype=complex)
    if h.ndim>1 or (h.ndim==1 and len(h) not in (1,len(x))) or not np.isfinite(h).all() or not np.isfinite(noise_variance) or noise_variance<0 or np.any(abs(h)**2+noise_variance==0):
        raise ValueError("invalid channel or noise variance")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    y=torch.as_tensor(x,device="cuda")
    g=torch.as_tensor(h,device="cuda")
    return (y*g.conj()/(g.abs().square()+noise_variance)).cpu().numpy()
