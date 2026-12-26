"""Reference repeated-preamble synchronization and pilot phase correction."""
import numpy as np

def _vector(x):
    a=np.asarray(x,dtype=complex)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("expected finite nonempty vector")
    return a

def find_preamble(samples,preamble):
    """Normalized matched correlation; return start index and score."""
    x,p=_vector(samples),_vector(preamble)
    if len(x)<len(p) or np.linalg.norm(p)==0:
        raise ValueError("invalid preamble or capture")
    corr=np.correlate(x,p,mode="valid")
    energy=np.convolve(abs(x)**2,np.ones(len(p)),mode="valid")
    denom=np.sqrt(energy)*np.linalg.norm(p)
    scores=np.divide(abs(corr),denom,out=np.zeros_like(denom),where=denom>0)
    i=int(np.argmax(scores))
    return i,float(np.clip(scores[i],0,1))

def estimate_cfo(repeated,half_length,sample_rate):
    """Estimate CFO in Hz from two identical consecutive training blocks."""
    x=_vector(repeated)
    if not isinstance(half_length,int) or half_length<1 or len(x)!=2*half_length or not np.isfinite(sample_rate) or sample_rate<=0:
        raise ValueError("invalid training or sample rate")
    z=np.vdot(x[:half_length],x[half_length:])
    if abs(z)==0:
        raise ValueError("no usable correlation")
    return float(np.angle(z)*sample_rate/(2*np.pi*half_length))

def correct_cfo(samples,cfo_hz,sample_rate,start_index=0):
    x=_vector(samples)
    if not np.isfinite(cfo_hz) or not np.isfinite(sample_rate) or sample_rate<=0 or not isinstance(start_index,int):
        raise ValueError("invalid correction parameters")
    return x*np.exp(-2j*np.pi*cfo_hz*(np.arange(len(x))+start_index)/sample_rate)

def correct_pilot_phase(symbols,pilot_bins,expected):
    """Correct common phase assuming pilot channel response is known/equalized."""
    x=np.asarray(symbols,dtype=complex)
    p=np.asarray(pilot_bins)
    e=_vector(expected)
    if x.ndim<1 or not np.isfinite(x).all() or p.ndim!=1 or not np.issubdtype(p.dtype,np.integer) or len(p)!=len(e) or np.any(p<-x.shape[-1]) or np.any(p>=x.shape[-1]) or len(np.unique(p%x.shape[-1]))!=len(p) or np.any(abs(e)==0):
        raise ValueError("invalid pilots or symbols")
    z=np.sum(x[...,p]*e.conj(),axis=-1)
    if np.any(abs(z)==0):
        raise ValueError("no usable pilot correlation")
    phase=np.angle(z)
    return x*np.exp(-1j*phase[...,None]),phase
