"""Buffered reference OFDM receiver for the advanced transmitter."""
from dataclasses import dataclass
import numpy as np
from .advanced_frame import FrameHeader, HEADER_SIZE, decode_frame
from .automatic_sync import AutomaticSync
from .channel_tracking import ChannelTracker
from .common_modulation import Modulation
from .bit_pipeline import BitPipeline

@dataclass(frozen=True)
class ReceivedFrame:
    header: FrameHeader
    payload: bytes
    index: int
    cfo_hz: float

class AdvancedOFDMReceiver:
    def __init__(self,fft_size=64,cp_length=16,sample_rate=4e6,threshold=0.8):
        self.sync=AutomaticSync(fft_size,cp_length,sample_rate,threshold)
        self.fft_size=fft_size
        self.cp_length=cp_length

    def decode_aligned(self,samples,noise_variance=0.01):
        if not np.isfinite(noise_variance) or noise_variance<=0:
            raise ValueError("invalid noise variance")
        x=np.asarray(samples,dtype=complex)
        if x.ndim!=1 or not np.isfinite(x).all():
            raise ValueError("invalid samples")
        tracker=ChannelTracker(self.fft_size,self.cp_length)
        width=self.fft_size+self.cp_length
        nd=len(tracker.tx.data_bins)
        nh=(HEADER_SIZE*24+nd-1)//nd
        start=2+nh
        if len(x)<start*width:
            raise ValueError("incomplete header")
        tracker.train(x[width:2*width])
        data,_,_=tracker.track(x[2*width:start*width].reshape(nh,width))
        llr=Modulation("BPSK").soft(data,noise_variance).ravel()[:HEADER_SIZE*24]
        h=FrameHeader.decode(np.packbits(llr.reshape(-1,3).sum(axis=1)<0).tobytes())
        if h.waveform!="ofdm":
            raise ValueError("invalid waveform")
        # A midpoint inside the ceil(k/rate) interval reconstructs the exact coded length.
        p=BitPipeline(h.coding,h.information_bits/(h.coded_bits-0.5) if h.coded_bits>h.information_bits else 1.0)
        if (p.fec.k,p.fec.n)!=(h.information_bits,h.coded_bits):
            raise ValueError("inconsistent FEC profile")
        length=(h.payload_length+4)*8
        count=p.encoded_length(length)
        m=Modulation(h.modulation)
        capacity=nd*m.bits_per_symbol
        nb=(count+capacity-1)//capacity
        end=start+nb
        if len(x)<end*width:
            raise ValueError("incomplete payload")
        data,_,_=tracker.track(x[start*width:end*width].reshape(nb,width))
        llr=m.soft(data,noise_variance).ravel()[:count]
        body=np.packbits(p.decode(llr,length)).tobytes()
        return decode_frame(h.encode()+body)

    def receive(self,samples,noise_variance=0.01):
        if not np.isfinite(noise_variance) or noise_variance<=0:
            raise ValueError("invalid noise variance")
        result=[]
        for d in self.sync.detect(samples):
            try:
                h,p=self.decode_aligned(self.sync.correct(samples,d),noise_variance)
            except (ValueError,ArithmeticError):
                continue
            result.append(ReceivedFrame(h,p,d.index,d.cfo_hz))
        return result
