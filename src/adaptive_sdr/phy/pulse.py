"""Unit-energy root raised cosine pulse shaping and matched filtering."""
import numpy as np
from scipy.signal import upfirdn, convolve


def rrc(sps=4, rolloff=0.35, span=12):
    if not isinstance(sps,int) or sps<2 or not isinstance(span,int) or span<2 or span%2 or not np.isfinite(rolloff) or not 0<=rolloff<=1:
        raise ValueError("invalid RRC parameters")
    t = np.arange(-span*sps//2,span*sps//2+1,dtype=float)/sps
    a = rolloff
    if a==0:
        h = np.sinc(t)
    else:
        h = np.empty_like(t)
        zero = np.isclose(t,0,atol=1e-12,rtol=0)
        edge = np.isclose(np.abs(t),1/(4*a),atol=1e-12,rtol=0)
        regular = ~(zero|edge)
        z = t[regular]
        h[regular] = (np.sin(np.pi*z*(1-a))+4*a*z*np.cos(np.pi*z*(1+a)))/(np.pi*z*(1-(4*a*z)**2))
        h[zero] = 1-a+4*a/np.pi
        h[edge] = a/np.sqrt(2)*((1+2/np.pi)*np.sin(np.pi/(4*a))+(1-2/np.pi)*np.cos(np.pi/(4*a)))
    return h/np.linalg.norm(h)


def shape(symbols,sps=4,rolloff=0.35,span=12):
    h = rrc(sps,rolloff,span)
    x = np.asarray(symbols,dtype=complex)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("nonempty finite symbol vector required")
    return upfirdn(h,x,up=sps)


def recover(iq,sps=4,rolloff=0.35,span=12):
    h = rrc(sps,rolloff,span)
    x = np.asarray(iq,dtype=complex)
    if x.ndim!=1 or len(x)<len(h) or (len(x)-len(h))%sps or not np.isfinite(x).all():
        raise ValueError("invalid aligned pulse-shaped waveform")
    n = (len(x)-len(h))//sps+1
    y = convolve(x,h[::-1].conj(),mode="full")
    return y[len(h)-1:len(h)-1+n*sps:sps]
