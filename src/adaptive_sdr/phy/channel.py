"""Reproducible complex-baseband channel impairment reference models."""
import numpy as np
from scipy.signal import convolve


def _iq(x):
    a = np.asarray(x,dtype=np.complex128)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("nonempty finite IQ vector required")
    return a


def _rng(rng):
    return np.random.default_rng(rng)


def awgn(iq,snr_db,rng=None):
    x = _iq(iq)
    if not np.isfinite(snr_db):
        raise ValueError("finite SNR required")
    power = np.mean(np.abs(x)**2)
    variance = power*10.0**(-snr_db/10)
    r = _rng(rng)
    return x+np.sqrt(variance/2)*(r.standard_normal(x.shape)+1j*r.standard_normal(x.shape))


def fading(iq,k_db=None,rng=None,block_samples=None):
    """Independent flat fading blocks; None K denotes Rayleigh."""
    x = _iq(iq)
    n = len(x) if block_samples is None else block_samples
    if not isinstance(n,int) or n<1:
        raise ValueError("positive integer block size required")
    r = _rng(rng)
    count = (len(x)+n-1)//n
    h = (r.standard_normal(count)+1j*r.standard_normal(count))/np.sqrt(2)
    if k_db is not None:
        if not np.isfinite(k_db):
            raise ValueError("finite Rician K required")
        k = 10.0**(k_db/10)
        h = np.sqrt(k/(k+1))+h/np.sqrt(k+1)
    h = np.repeat(h,n)[:len(x)]
    return x*h,h


def frequency_offset(iq,sample_rate,offset_hz,phase_rad=0):
    x = _iq(iq)
    if not np.isfinite([sample_rate,offset_hz,phase_rad]).all() or sample_rate<=0:
        raise ValueError("invalid frequency offset parameters")
    return x*np.exp(1j*(phase_rad+2*np.pi*offset_hz*np.arange(len(x))/sample_rate))


def multipath(iq,taps):
    x,h = _iq(iq),_iq(taps)
    return convolve(x,h,mode="full")
