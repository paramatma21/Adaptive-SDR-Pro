"""Pilot-aided flat and FIR channel estimation."""
import numpy as np
from .synchronization import _vector


def training_matrix(pilot,taps):
    p=_vector(pilot)
    if not isinstance(taps,int) or not 1<=taps<=len(p):
        raise ValueError("invalid tap count")
    return np.column_stack([np.pad(p,(k,taps-1-k)) for k in range(taps)])


def estimate_ls(pilot,received,taps=1):
    a=training_matrix(pilot,taps)
    y=_vector(received)
    if len(y)!=len(a):
        raise ValueError("full training convolution required")
    h,_,rank,_=np.linalg.lstsq(a,y,rcond=None)
    if rank<taps:
        raise ValueError("rank deficient training")
    return h


def estimate_lmmse(pilot,received,taps=1,noise_variance=0.01,channel_variance=1.0):
    a=training_matrix(pilot,taps)
    y=_vector(received)
    if len(y)!=len(a) or not np.isfinite([noise_variance,channel_variance]).all() or noise_variance<=0 or channel_variance<=0:
        raise ValueError("invalid observations or prior")
    return np.linalg.solve(a.conj().T@a+(noise_variance/channel_variance)*np.eye(taps),a.conj().T@y)


def interpolate_pilots(indices,estimates,length):
    i=np.asarray(indices)
    h=_vector(estimates)
    if i.ndim!=1 or i.shape!=h.shape or not np.issubdtype(i.dtype,np.integer) or not isinstance(length,int) or length<1 or i[0]<0 or i[-1]>=length or np.any(np.diff(i)<=0):
        raise ValueError("invalid pilot indices")
    t=np.arange(length)
    return np.interp(t,i,h.real)+1j*np.interp(t,i,h.imag)
