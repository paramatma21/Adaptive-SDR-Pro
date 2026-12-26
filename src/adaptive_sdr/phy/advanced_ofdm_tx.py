"""Reference OFDM transmitter with fixed bootstrap header and configurable payload PHY."""
import numpy as np
from .advanced_frame import FrameHeader, encode_frame, HEADER_SIZE
from .bit_pipeline import BitPipeline
from .common_modulation import Modulation
from .ofdm import OFDM
from .ofdm_framing import SubcarrierAllocation, add_cp

class AdvancedOFDMTransmitter:
    def __init__(self,fft_size=64,cp_length=16):
        if type(fft_size) is not int or fft_size<16 or fft_size&(fft_size-1):
            raise ValueError("invalid FFT size")
        if type(cp_length) is not int or not 0<=cp_length<=fft_size:
            raise ValueError("invalid cyclic prefix")
        self.fft_size=fft_size
        self.cp_length=cp_length
        self.ofdm=OFDM(fft_size)
        self.pilot_bins=(-fft_size//4,fft_size//4)
        self.data_bins=tuple(i for i in range(-fft_size//2+1,fft_size//2) if i and i not in self.pilot_bins)
        self.allocation=SubcarrierAllocation(fft_size,self.data_bins,self.pilot_bins)

    def training(self):
        # Even FFT bins create two identical time-domain halves for CFO estimation.
        bins=np.zeros(self.fft_size,complex)
        active=[i for i in self.data_bins+self.pilot_bins if i%2==0]
        bins[np.asarray(active)%self.fft_size]=np.random.default_rng(17).choice([-1,1],len(active))
        sync=self.ofdm.modulate(bins)
        full=self.ofdm.modulate(self.allocation.allocate(np.ones(len(self.data_bins)),np.ones(2)))
        return add_cp(np.stack([sync,full]),self.cp_length)

    def symbols(self,bits,modulation):
        m=Modulation(modulation)
        width=len(self.data_bins)*m.bits_per_symbol
        padded=np.pad(bits,(0,(-len(bits))%width))
        data=m.modulate(padded).reshape(-1,len(self.data_bins))
        return add_cp(self.ofdm.modulate(self.allocation.allocate(data,np.ones(2))),self.cp_length)

    def encode(self,payload,modulation="QPSK",coding="repetition",target_rate=None,sequence=0):
        if not isinstance(payload,bytes):
            raise ValueError("payload must be bytes")
        p=BitPipeline(coding,target_rate)
        h=FrameHeader(modulation,coding,sequence,len(payload),p.fec.k,p.fec.n)
        frame=encode_frame(h,payload)
        header_bits=np.unpackbits(np.frombuffer(frame[:HEADER_SIZE],dtype=np.uint8))
        body_bits=np.unpackbits(np.frombuffer(frame[HEADER_SIZE:],dtype=np.uint8))
        header=self.symbols(np.repeat(header_bits,3),"BPSK")
        body=self.symbols(p.encode(body_bits),modulation)
        return np.concatenate([self.training(),header,body],axis=0)
