"""Validated reference configuration for unified PHY integration."""
from dataclasses import dataclass, asdict
import math

MODULATIONS={"BPSK":1,"QPSK":2,"8PSK":3,"16QAM":4,"32QAM":5,"64QAM":6,"128QAM":7,"256QAM":8,"512QAM":9,"1024QAM":10}
CODINGS={"none","repetition","hamming","bch","convolutional","reed_solomon","turbo","ldpc","polar"}

@dataclass(frozen=True)
class TransceiverConfig:
    waveform: str="ofdm"
    modulation: str="QPSK"
    coding: str="repetition"
    code_rate: float=1/3
    sample_rate: float=4e6
    fft_size: int=64
    cp_length: int=16
    samples_per_symbol: int=4
    backend: str="cpu"

    def __post_init__(self):
        if self.waveform not in ("ofdm","single_carrier"):
            raise ValueError("invalid waveform")
        if self.modulation not in MODULATIONS or self.coding not in CODINGS:
            raise ValueError("unknown modulation or coding")
        if not math.isfinite(self.code_rate) or not 0<self.code_rate<=1:
            raise ValueError("invalid code rate")
        if self.coding=="none" and self.code_rate!=1:
            raise ValueError("uncoded rate must be one")
        if not math.isfinite(self.sample_rate) or self.sample_rate<=0:
            raise ValueError("invalid sample rate")
        if type(self.fft_size) is not int or self.fft_size<4 or self.fft_size&(self.fft_size-1):
            raise ValueError("invalid FFT size")
        if type(self.cp_length) is not int or not 0<=self.cp_length<=self.fft_size:
            raise ValueError("invalid cyclic prefix")
        if type(self.samples_per_symbol) is not int or self.samples_per_symbol<1:
            raise ValueError("invalid samples per symbol")
        if self.backend not in ("cpu","cuda"):
            raise ValueError("invalid backend")

    @property
    def bits_per_symbol(self):
        return MODULATIONS[self.modulation]

    @property
    def nominal_information_bits_per_symbol(self):
        return self.bits_per_symbol*self.code_rate

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls,values):
        return cls(**values)
