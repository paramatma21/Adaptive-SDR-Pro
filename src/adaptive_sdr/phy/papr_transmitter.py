"""Optional payload-only OFDM peak reduction, preserving acquisition and pilots."""
import numpy as np
from .advanced_ofdm_tx import AdvancedOFDMTransmitter
from .advanced_frame import HEADER_SIZE
from .ofdm_framing import add_cp, remove_cp
from .papr import papr_db

class PAPRTransmitter(AdvancedOFDMTransmitter):
    def __init__(self,fft_size=64,cp_length=16,ratio_db=None,iterations=3):
        super().__init__(fft_size,cp_length)
        if ratio_db is not None and (not np.isfinite(ratio_db) or ratio_db<0):
            raise ValueError("invalid clipping ratio")
        if type(iterations) is not int or iterations<1:
            raise ValueError("invalid iterations")
        self.ratio_db=ratio_db
        self.iterations=iterations

    def encode(self,*args,**kwargs):
        blocks=super().encode(*args,**kwargs)
        if self.ratio_db is None:
            return blocks
        start=2+(HEADER_SIZE*24+len(self.data_bins)-1)//len(self.data_bins)
        x=remove_cp(blocks[start:],self.cp_length,self.fft_size)
        original=self.ofdm.demodulate(x)
        data=np.asarray(self.data_bins)%self.fft_size
        limit=np.sqrt(np.mean(abs(x)**2,axis=-1,keepdims=True))*10**(self.ratio_db/20)
        best=x.copy()
        best_papr=papr_db(x)
        for _ in range(self.iterations):
            clipped=x*np.minimum(1,np.divide(limit,abs(x),out=np.ones_like(abs(x)),where=abs(x)>0))
            f=self.ofdm.demodulate(clipped)
            restored=original.copy()
            restored[...,data]=f[...,data]
            x=self.ofdm.modulate(restored)
            score=papr_db(x)
            improve=score<best_papr
            best=np.where(improve[...,None],x,best)
            best_papr=np.minimum(score,best_papr)
        blocks[start:]=add_cp(best,self.cp_length)
        return blocks
