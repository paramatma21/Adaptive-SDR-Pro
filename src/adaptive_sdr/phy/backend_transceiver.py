"""Optional FFT backend for the advanced OFDM reference transceiver."""
from .fft_backend import transform
from .papr_transmitter import PAPRTransmitter
from .channel_aware_rx import ChannelAwareOFDMReceiver
from .channel_tracking import ChannelTracker
from .advanced_frame import FrameHeader, HEADER_SIZE, decode_frame
from .common_modulation import Modulation
from .bit_pipeline import BitPipeline
from .subcarrier_soft import ChannelAwareDemapper
import numpy as np

class BackendOFDM:
    def __init__(self,fft_size,backend):
        if backend not in ("cpu","cuda"):
            raise ValueError("invalid backend")
        self.fft_size=fft_size
        self.backend=backend

    def _run(self,x,inverse):
        x=np.asarray(x,complex)
        if x.ndim<1 or x.shape[-1]!=self.fft_size or not np.isfinite(x).all():
            raise ValueError("invalid FFT input")
        return transform(x,inverse=inverse,backend=self.backend)

    def modulate(self,x):
        return self._run(x,True)

    def demodulate(self,x):
        return self._run(x,False)

class BackendTransmitter(PAPRTransmitter):
    def __init__(self,fft_size=64,cp_length=16,ratio_db=None,iterations=3,backend="cpu"):
        super().__init__(fft_size,cp_length,ratio_db,iterations)
        self.ofdm=BackendOFDM(fft_size,backend)

class BackendReceiver(ChannelAwareOFDMReceiver):
    def __init__(self,fft_size=64,cp_length=16,sample_rate=4e6,threshold=0.8,backend="cpu"):
        super().__init__(fft_size,cp_length,sample_rate,threshold)
        self.fft=BackendOFDM(fft_size,backend)

    def decode_aligned(self,samples,noise_variance=0.01):
        if not np.isfinite(noise_variance) or noise_variance<=0:
            raise ValueError("invalid noise variance")
        x=np.asarray(samples,complex)
        if x.ndim!=1 or not np.isfinite(x).all():
            raise ValueError("invalid samples")
        tracker=ChannelTracker(self.fft_size,self.cp_length)
        tracker.tx.ofdm=self.fft
        width=self.fft_size+self.cp_length
        nd=len(tracker.tx.data_bins)
        nh=(HEADER_SIZE*24+nd-1)//nd
        start=2+nh
        if len(x)<start*width:
            raise ValueError("incomplete header")
        tracker.train(x[width:2*width])
        demapper=ChannelAwareDemapper(tracker)
        llr=demapper.soft(x[2*width:start*width].reshape(nh,width),"BPSK",noise_variance).ravel()[:HEADER_SIZE*24]
        h=FrameHeader.decode(np.packbits(llr.reshape(-1,3).sum(axis=1)<0).tobytes())
        if h.waveform!="ofdm":
            raise ValueError("invalid waveform")
        p=BitPipeline(h.coding,h.information_bits/(h.coded_bits-0.5) if h.coded_bits>h.information_bits else 1.0)
        if (p.fec.k,p.fec.n)!=(h.information_bits,h.coded_bits):
            raise ValueError("inconsistent FEC profile")
        length=(h.payload_length+4)*8
        count=p.encoded_length(length)
        capacity=nd*Modulation(h.modulation).bits_per_symbol
        nb=(count+capacity-1)//capacity
        end=start+nb
        if len(x)<end*width:
            raise ValueError("incomplete payload")
        llr=demapper.soft(x[start*width:end*width].reshape(nb,width),h.modulation,noise_variance).ravel()[:count]
        return decode_frame(h.encode()+np.packbits(p.decode(llr,length)).tobytes())
