"""Reference modulation metrics and reproducible AWGN experiments."""
import numpy as np
from .channel import awgn


def _pair(reference, received):
    a,b = np.asarray(reference),np.asarray(received)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("equal nonempty finite vectors required")
    return a,b


def ber(reference, received):
    a,b = _pair(reference,received)
    if not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all():
        raise ValueError("binary vectors required")
    return float(np.mean(a!=b))


def ser(reference, received, bits_per_symbol):
    a,b = _pair(reference,received)
    k = bits_per_symbol
    if not isinstance(k,int) or k<1 or len(a)%k:
        raise ValueError("invalid symbol alignment")
    ber(a,b)
    return float(np.mean(np.any(a.reshape(-1,k)!=b.reshape(-1,k),axis=1)))


def evm_rms(reference, received):
    a,b = _pair(reference,received)
    p = np.mean(np.abs(a)**2)
    if p<=0:
        raise ValueError("nonzero reference energy required")
    return float(np.sqrt(np.mean(np.abs(b-a)**2)/p))


def spectral_efficiency(bits_per_symbol, rolloff=0.35, code_rate=1.0):
    if not np.isfinite([bits_per_symbol,rolloff,code_rate]).all() or bits_per_symbol<=0 or not 0<=rolloff<=1 or not 0<code_rate<=1:
        raise ValueError("invalid efficiency parameters")
    return bits_per_symbol*code_rate/(1+rolloff)


def awgn_trial(constellation,snr_db,symbols=10000,seed=42):
    if not isinstance(symbols,int) or symbols<1:
        raise ValueError("positive symbol count required")
    rng = np.random.default_rng(seed)
    k = constellation.bits_per_symbol
    b = rng.integers(0,2,symbols*k,dtype=np.uint8)
    x = constellation.modulate(b)
    y = awgn(x,snr_db,rng)
    recovered = constellation.demodulate(y)
    return {"snr_db":float(snr_db),"symbols":symbols,"bits":len(b),
            "bit_errors":int(np.count_nonzero(b!=recovered)),
            "ber":ber(b,recovered),"ser":ser(b,recovered,k),
            "evm_rms":evm_rms(x,y),"bits_per_symbol":k}
