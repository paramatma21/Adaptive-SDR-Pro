"""Differential PSK and rectangular-pulse offset QPSK reference modems."""
import numpy as np
from .constellation import psk


def dpsk_modulate(bits, order=2):
    increments = psk(order).modulate(bits)
    return np.r_[1+0j,np.cumprod(increments)]


def dpsk_demodulate(iq, order=2):
    x = np.asarray(iq,dtype=complex)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("finite IQ vector with reference symbol required")
    return psk(order).demodulate(x[1:]*np.conj(x[:-1]))


def oqpsk_modulate(bits,sps=8):
    b = np.asarray(bits)
    if not isinstance(sps,int) or sps<2 or sps%2 or b.ndim!=1 or len(b)%2 or not np.isin(b,[0,1]).all():
        raise ValueError("even samples per symbol and paired binary bits required")
    half = sps//2
    i = np.repeat(1-2*b[::2].astype(float),sps)
    q = np.repeat(1-2*b[1::2].astype(float),sps)
    return (np.pad(i,(0,half))+1j*np.pad(q,(half,0)))/np.sqrt(2)


def oqpsk_demodulate(iq,sps=8):
    x = np.asarray(iq,dtype=complex)
    if not isinstance(sps,int) or sps<2 or sps%2 or x.ndim!=1 or len(x)<sps//2 or (len(x)-sps//2)%sps or not np.isfinite(x).all():
        raise ValueError("invalid aligned OQPSK waveform")
    half = sps//2
    n = (len(x)-half)//sps
    out = np.empty(2*n,dtype=np.uint8)
    out[::2] = x[:n*sps].real.reshape(n,sps).mean(axis=1)<0
    out[1::2] = x[half:].imag.reshape(n,sps).mean(axis=1)<0
    return out
