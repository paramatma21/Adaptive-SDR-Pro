"""Reference aligned coded OFDM link, using repetition FEC and CRC-32.
Not a streaming or hardware receiver. Frame length is supplied out of band.
"""
import zlib
import numpy as np
from .ofdm import OFDM
from .ofdm_framing import SubcarrierAllocation,add_cp,remove_cp
from .ofdm_equalization import estimate_ls,equalize_zf
from .soft_demod import demap_llr

class CodedOFDM:
    def __init__(self,fft_size=64,cp=16,order=4,repetition=3):
        self.modem=OFDM(fft_size)
        if not isinstance(cp,int) or not 0<=cp<=fft_size or order not in (2,4,16,64,256) or not isinstance(repetition,int) or repetition<1 or repetition%2==0:
            raise ValueError("invalid link configuration")
        self.cp=cp
        self.repetition=repetition
        self.k=int(np.log2(order))
        self.labels=((np.arange(order)[:,None]>>np.arange(self.k-1,-1,-1))&1).astype(np.uint8)
        if order==2:
            self.constellation=np.array([1,-1],complex)
        else:
            side=int(np.sqrt(order))
            a=np.arange(side)
            gray=a^(a>>1)
            levels=np.empty(side)
            levels[gray]=2*a-side+1
            self.constellation=(levels[:,None]+1j*levels[None,:]).ravel()
            self.constellation/=np.sqrt(np.mean(abs(self.constellation)**2))
        bins=[i for i in range(-fft_size//2+1,fft_size//2) if i]
        self.allocation=SubcarrierAllocation(fft_size,bins)
        self.capacity=len(bins)*self.k

    def encode(self,payload):
        payload=bytes(payload)
        frame=payload+zlib.crc32(payload).to_bytes(4,"big")
        bits=np.repeat(np.unpackbits(np.frombuffer(frame,dtype=np.uint8)),self.repetition)
        bits=np.pad(bits,(0,(-len(bits))%self.capacity))
        idx=bits.reshape(-1,self.k)@(1<<np.arange(self.k-1,-1,-1))
        data=self.constellation[idx].reshape(-1,len(self.allocation.data_bins))
        training=np.ones((1,data.shape[-1]),complex)
        return add_cp(self.modem.modulate(self.allocation.allocate(np.concatenate([training,data]))),self.cp)

    def decode(self,samples,payload_length,noise_variance=0.01):
        if not isinstance(payload_length,int) or payload_length<0:
            raise ValueError("invalid payload length")
        n=(payload_length+4)*8*self.repetition
        blocks=(n+self.capacity-1)//self.capacity
        x=np.asarray(samples)
        if x.shape!=(blocks+1,self.modem.fft_size+self.cp):
            raise ValueError("unexpected frame shape")
        f=self.modem.demodulate(remove_cp(x,self.cp,self.modem.fft_size))
        data,_=self.allocation.extract(f)
        h=estimate_ls(data[0],np.ones(data.shape[-1]))
        y=equalize_zf(data[1:],h)
        llr=demap_llr(y,self.constellation,self.labels,noise_variance).reshape(-1)[:n]
        bits=(llr.reshape(-1,self.repetition).sum(axis=1)<0).astype(np.uint8)
        frame=np.packbits(bits).tobytes()
        payload=frame[:-4]
        return payload,zlib.crc32(payload)==int.from_bytes(frame[-4:],"big")
