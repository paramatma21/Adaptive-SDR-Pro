"""Channel-aware FEC receiver preserving the scalar equalized baseline."""
import numpy as np
from .advanced_ofdm_rx import AdvancedOFDMReceiver
from .advanced_frame import FrameHeader, HEADER_SIZE, decode_frame
from .channel_tracking import ChannelTracker
from .common_modulation import Modulation
from .bit_pipeline import BitPipeline
from .subcarrier_soft import ChannelAwareDemapper

class ChannelAwareOFDMReceiver(AdvancedOFDMReceiver):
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
        demapper=ChannelAwareDemapper(tracker)
        llr=demapper.soft(x[2*width:start*width].reshape(nh,width),"BPSK",noise_variance).ravel()[:HEADER_SIZE*24]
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
        llr=demapper.soft(x[start*width:end*width].reshape(nb,width),h.modulation,noise_variance).ravel()[:count]
        body=np.packbits(p.decode(llr,length)).tobytes()
        return decode_frame(h.encode()+body)

