"""Reproducible complex baseband channel simulation."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class WirelessChannel:
    sample_rate: float=4e6
    snr_db: float|None=None
    fading: str="none"
    rician_k: float=4.0
    taps: tuple=(1+0j,)
    delays: tuple=(0,)
    cfo_hz: float=0.
    doppler_hz: float=0.
    interference_db: float|None=None
    interference_hz: float=100000.
    seed: int=42

    def __post_init__(self):
        if not np.isfinite(self.sample_rate) or self.sample_rate<=0:
            raise ValueError("invalid sample rate")
        if self.fading not in ("none","rayleigh","rician"):
            raise ValueError("invalid fading")
        if not np.isfinite(self.rician_k) or self.rician_k<0:
            raise ValueError("invalid Rician K")
        if not len(self.taps) or len(self.taps)!=len(self.delays) or not np.isfinite(self.taps).all() or not any(abs(t)>0 for t in self.taps):
            raise ValueError("invalid taps")
        if any(type(d) is not int or d<0 for d in self.delays):
            raise ValueError("invalid delays")
        for v in (self.snr_db,self.interference_db,self.cfo_hz,self.doppler_hz,self.interference_hz):
            if v is not None and not np.isfinite(v):
                raise ValueError("invalid channel parameter")
        if type(self.seed) is not int or self.seed<0:
            raise ValueError("invalid seed")

    def apply(self,samples):
        x=np.asarray(samples,complex)
        if x.ndim!=1 or not np.isfinite(x).all():
            raise ValueError("invalid IQ samples")
        if not len(x):
            return x.copy()
        rng=np.random.default_rng(self.seed)
        y=np.zeros(len(x)+max(self.delays),complex)
        t=np.arange(len(y))/self.sample_rate
        for tap,delay in zip(self.taps,self.delays):
            gain=1.
            if self.fading!="none":
                # Sum of sinusoids approximation to diffuse Doppler fading.
                angles=rng.uniform(0,2*np.pi,32)
                phases=rng.uniform(0,2*np.pi,32)
                diffuse=sum(np.exp(1j*(2*np.pi*self.doppler_hz*np.cos(a)*t+ph)) for a,ph in zip(angles,phases))/np.sqrt(32)
                gain=diffuse if self.fading=="rayleigh" else (np.sqrt(self.rician_k)+diffuse)/np.sqrt(1+self.rician_k)
                gain=gain[delay:delay+len(x)]
            y[delay:delay+len(x)]+=tap*x*gain
        y*=np.exp(2j*np.pi*self.cfo_hz*t)
        power=np.mean(abs(y)**2)
        if self.interference_db is not None:
            y+=np.sqrt(power*10**(self.interference_db/10))*np.exp(2j*np.pi*self.interference_hz*t)
        if self.snr_db is not None:
            sigma=np.sqrt(power*10**(-self.snr_db/10)/2)
            y+=sigma*(rng.normal(size=len(y))+1j*rng.normal(size=len(y)))
        return y
