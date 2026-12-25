import numpy as np
import pytest
from adaptive_sdr.phy.receiver import receive_frame
from adaptive_sdr.phy.constellation import psk,qam
from adaptive_sdr.phy.carrier import synchronize_frequency


@pytest.mark.parametrize("c,snr",[(psk(2),18),(psk(4),20),(qam(16),28),(qam(64),34),(qam(256),42),(qam(1024),48),(qam(4096),54)])
@pytest.mark.parametrize("offset",[-23000,18000])
def test_noisy_receiver(c,snr,offset):
    rng=np.random.default_rng(42)
    p=rng.choice([-1,1],128).astype(complex)
    t=rng.choice([-1,1],256).astype(complex)
    bits=rng.integers(0,2,256*c.bits_per_symbol)
    x=np.r_[np.zeros(19),p,t,c.modulate(bits)]
    h=0.65+0.4j
    y=x*h*np.exp(2j*np.pi*offset*np.arange(len(x))/4e6)
    sigma=abs(h)*10**(-snr/20)/np.sqrt(2)
    y+=sigma*(rng.normal(size=len(x))+1j*rng.normal(size=len(x)))
    r=receive_frame(y,p,t,c,256,4e6,offset,0.8)
    assert r["frame_start"]==19
    assert np.mean(r["bits"]!=bits)<0.005
    assert r["quality"]["evm_rms"]<0.2
