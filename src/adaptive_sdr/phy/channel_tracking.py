"""Training-based channel estimation with pilot-based common complex gain tracking."""
import numpy as np
from .advanced_ofdm_tx import AdvancedOFDMTransmitter
from .ofdm_framing import remove_cp

class ChannelTracker:
    def __init__(self,fft_size=64,cp_length=16,min_gain=1e-8):
        self.tx=AdvancedOFDMTransmitter(fft_size,cp_length)
        if not np.isfinite(min_gain) or min_gain<=0:
            raise ValueError("invalid minimum gain")
        self.min_gain=min_gain
        self.channel=None

    def _fft(self,blocks):
        x=np.asarray(blocks,dtype=complex)
        if x.ndim<1 or x.shape[-1]!=self.tx.fft_size+self.tx.cp_length or not np.isfinite(x).all():
            raise ValueError("invalid OFDM blocks")
        return self.tx.ofdm.demodulate(remove_cp(x,self.tx.cp_length,self.tx.fft_size))

    def train(self,block):
        f=self._fft(block)
        if f.ndim!=1:
            raise ValueError("one training block required")
        data,pilots=self.tx.allocation.extract(f)
        # All active training subcarriers are known unit symbols.
        self.channel=(data.copy(),pilots.copy())
        return data.copy(),pilots.copy()

    def track(self,blocks):
        if self.channel is None:
            raise ValueError("training required")
        data,pilots=self.tx.allocation.extract(self._fft(blocks))
        hd,hp=self.channel
        power=np.vdot(hp,hp).real
        if power<self.min_gain**2:
            raise ValueError("training pilots too weak")
        gain=np.sum(pilots*np.conj(hp),axis=-1)/power
        h=gain[...,None]*hd
        equalized=np.divide(data,h,out=np.zeros_like(data),where=abs(h)>=self.min_gain)
        residual=pilots-gain[...,None]*hp
        return equalized,gain,np.mean(abs(residual)**2,axis=-1)
