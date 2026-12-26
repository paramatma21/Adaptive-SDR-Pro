"""Reference OFDM peak-power measurement and reduction."""
import numpy as np

def _signal(samples):
    x=np.asarray(samples,dtype=complex)
    if x.ndim<1 or x.shape[-1]==0 or not np.isfinite(x).all():
        raise ValueError("invalid signal")
    return x

def papr_db(samples):
    x=_signal(samples)
    p=abs(x)**2
    mean=np.mean(p,axis=-1)
    if np.any(mean==0):
        raise ValueError("PAPR undefined for zero signal")
    return 10*np.log10(np.max(p,axis=-1)/mean)

def normalize_power(samples,target_power=1.0):
    x=_signal(samples)
    p=np.mean(abs(x)**2,axis=-1,keepdims=True)
    if not np.isfinite(target_power) or target_power<=0 or np.any(p==0):
        raise ValueError("invalid power")
    return x*np.sqrt(target_power/p)

def clip_amplitude(samples,ratio_db):
    """Clip at RMS input amplitude times 10**(ratio_db/20)."""
    x=_signal(samples)
    if not np.isfinite(ratio_db) or ratio_db<0:
        raise ValueError("invalid clipping ratio")
    limit=np.sqrt(np.mean(abs(x)**2,axis=-1,keepdims=True))*10**(ratio_db/20)
    a=abs(x)
    scale=np.divide(limit,a,out=np.ones_like(a),where=a>0)
    return x*np.minimum(scale,1)

def clip_and_filter(samples,active_mask,ratio_db,iterations=3):
    """Iterative clipping and FFT-bin filtering on aligned OFDM blocks.
    Mask uses natural FFT order. No cyclic prefix is included.
    """
    x=_signal(samples).copy()
    mask=np.asarray(active_mask)
    if mask.dtype!=np.bool_ or mask.shape!=(x.shape[-1],) or not mask.any() or not isinstance(iterations,int) or iterations<1:
        raise ValueError("invalid mask or iterations")
    for _ in range(iterations):
        x=clip_amplitude(x,ratio_db)
        f=np.fft.fft(x,axis=-1,norm="ortho")
        f[...,~mask]=0
        x=np.fft.ifft(f,axis=-1,norm="ortho")
    return x
