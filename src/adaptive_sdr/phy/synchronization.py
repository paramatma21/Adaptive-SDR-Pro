"""Reference normalized preamble detection and repeated-block CFO estimation."""
import numpy as np
from scipy.signal import correlate, convolve


def _vector(x):
    a = np.asarray(x,dtype=np.complex128)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("nonempty finite IQ vector required")
    return a


def detect_energy(iq,window,threshold):
    x = _vector(iq)
    if not isinstance(window,int) or not 1<=window<=len(x) or not np.isfinite(threshold) or threshold<0:
        raise ValueError("invalid energy detector parameters")
    power = convolve(np.abs(x)**2,np.ones(window)/window,mode="valid")
    return np.flatnonzero(power>=threshold),power


def preamble_scores(iq,preamble):
    x,p = _vector(iq),_vector(preamble)
    energy = np.vdot(p,p).real
    if len(x)<len(p) or energy<=0:
        raise ValueError("invalid preamble")
    numerator = np.abs(correlate(x,p,mode="valid"))
    local = np.maximum(convolve(np.abs(x)**2,np.ones(len(p)),mode="valid"),0)
    denominator = np.sqrt(local*energy)
    return np.clip(np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>np.finfo(float).tiny),0,1)


def detect_preamble(iq,preamble,threshold=0.8):
    if not np.isfinite(threshold) or not 0<threshold<=1:
        raise ValueError("invalid threshold")
    scores = preamble_scores(iq,preamble)
    index = int(np.argmax(scores))
    return (index if scores[index]>=threshold else None),float(scores[index])


def estimate_repeated_cfo(iq,lag,sample_rate):
    x = _vector(iq)
    if not isinstance(lag,int) or not 1<=lag<len(x) or not np.isfinite(sample_rate) or sample_rate<=0:
        raise ValueError("invalid lag or sample rate")
    z = np.vdot(x[:-lag],x[lag:])
    if abs(z)==0:
        raise ValueError("no usable repeated signal")
    return float(np.angle(z)*sample_rate/(2*np.pi*lag))
