"""Reference continuous-phase binary FSK family, ideal timing and carrier."""
import numpy as np
from scipy.signal import convolve


def _params(sps,h,bt):
    if not isinstance(sps,int) or sps < 2 or not np.isfinite(h) or not 0<h< sps:
        raise ValueError("invalid samples per symbol or modulation index")
    if bt is not None and (not np.isfinite(bt) or bt<=0):
        raise ValueError("BT must be positive")


def _shape(levels,sps,bt):
    x = np.repeat(levels,sps)
    if bt is None:
        return x
    t = np.arange(-3*sps,3*sps+1)/sps
    g = np.exp(-2*(np.pi*bt*t)**2/np.log(2))
    g /= g.sum()
    return convolve(x,g,mode="same")


def modulate(bits,sps=8,h=0.5,bt=None):
    _params(sps,h,bt)
    b = np.asarray(bits)
    if b.ndim!=1 or not np.isin(b,[0,1]).all():
        raise ValueError("binary vector required")
    if not len(b):
        return np.ones(1,dtype=complex)
    increments = np.pi*h/sps*_shape(2*b.astype(float)-1,sps,bt)
    return np.exp(1j*np.r_[0,np.cumsum(increments)])


def demodulate(iq,sps=8,h=0.5,bt=None):
    _params(sps,h,bt)
    x = np.asarray(iq)
    if x.ndim!=1 or not len(x) or (len(x)-1)%sps or not np.isfinite(x).all():
        raise ValueError("invalid aligned IQ vector")
    increments = np.angle(x[1:]*np.conj(x[:-1]))
    return (increments.reshape(-1,sps).sum(axis=1)>0).astype(np.uint8)


def fsk(bits,sps=8,h=1.0):
    return modulate(bits,sps,h)


def gfsk(bits,sps=8,h=1.0,bt=0.5):
    return modulate(bits,sps,h,bt)


def msk(bits,sps=8):
    return modulate(bits,sps,0.5)


def gmsk(bits,sps=8,bt=0.3):
    return modulate(bits,sps,0.5,bt)
