"""Coarse repeated-preamble and fine pilot-aided frequency recovery."""
import numpy as np
from .synchronization import estimate_repeated_cfo,_vector


def correct_frequency(iq,sample_rate,offset_hz,start_sample=0):
    x = _vector(iq)
    if not np.isfinite([sample_rate,offset_hz]).all() or sample_rate<=0 or not isinstance(start_sample,int) or start_sample<0:
        raise ValueError("invalid correction parameters")
    return x*np.exp(-2j*np.pi*offset_hz*(start_sample+np.arange(len(x)))/sample_rate)


def estimate_pilot_cfo(received,reference,sample_rate):
    y,p = _vector(received),_vector(reference)
    if y.shape!=p.shape or len(y)<2 or np.any(np.abs(p)==0) or not np.isfinite(sample_rate) or sample_rate<=0:
        raise ValueError("invalid contiguous pilot observations")
    z = y/p
    if np.any(np.abs(z)==0):
        raise ValueError("zero pilot observation")
    phase = np.unwrap(np.angle(z))
    t = np.arange(len(z),dtype=float)
    t -= t.mean()
    return float(np.dot(t,phase)*sample_rate/(2*np.pi*np.dot(t,t)))


def synchronize_frequency(iq,sample_rate,lag,pilot_start,pilot):
    x,p = _vector(iq),_vector(pilot)
    if not isinstance(pilot_start,int) or pilot_start<2*lag or pilot_start+len(p)>len(x):
        raise ValueError("invalid pilot location")
    coarse = estimate_repeated_cfo(x[:2*lag],lag,sample_rate)
    y = correct_frequency(x,sample_rate,coarse)
    fine = estimate_pilot_cfo(y[pilot_start:pilot_start+len(p)],p,sample_rate)
    return correct_frequency(y,sample_rate,fine),coarse,fine
