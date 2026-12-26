"""Reference complex-baseband OFDM transform with unitary scaling."""
import numpy as np

class OFDM:
    def __init__(self,fft_size=64):
        if not isinstance(fft_size,int) or fft_size<2 or fft_size&(fft_size-1):
            raise ValueError("FFT size must be a power of two >= 2")
        self.fft_size=fft_size

    def _validate(self,data):
        x=np.asarray(data,dtype=np.complex128)
        if x.ndim<1 or x.shape[-1]!=self.fft_size or not np.isfinite(x).all():
            raise ValueError("expected finite blocks of FFT size")
        return x

    def modulate(self,symbols):
        """Natural FFT bin order, last axis is one OFDM symbol."""
        return np.fft.ifft(self._validate(symbols),axis=-1,norm="ortho")

    def demodulate(self,samples):
        """Aligned time-domain blocks; no synchronization or equalization."""
        return np.fft.fft(self._validate(samples),axis=-1,norm="ortho")
