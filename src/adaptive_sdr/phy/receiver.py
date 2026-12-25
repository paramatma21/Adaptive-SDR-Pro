"""Known-format symbol-rate reference receiver; no RF side effects."""
import numpy as np
from .synchronization import _vector,detect_preamble
from .carrier import correct_frequency
from .channel_estimation import estimate_ls
from .equalization import equalize_flat
from .quality import pilot_quality


def receive_frame(iq,preamble,pilot,constellation,payload_symbols,sample_rate,offset_hz=0.0,threshold=0.8,noise_variance=0.0):
    x,p,t=_vector(iq),_vector(preamble),_vector(pilot)
    if not isinstance(payload_symbols,int) or payload_symbols<1:
        raise ValueError("invalid payload length")
    y=correct_frequency(x,sample_rate,offset_hz)
    start,score=detect_preamble(y,p,threshold)
    if start is None:
        raise ValueError("preamble not detected")
    a=start+len(p)
    b=a+len(t)
    end=b+payload_symbols
    if end>len(y):
        raise ValueError("incomplete frame")
    h=estimate_ls(t,y[a:b],1)[0]
    training=equalize_flat(y[a:b],h)
    payload=equalize_flat(y[b:end],h,noise_variance)
    return {"bits":constellation.demodulate(payload),"symbols":payload,
            "frame_start":start,"preamble_score":score,"channel":h,
            "quality":pilot_quality(training,t),"corrected_cfo_hz":offset_hz}
