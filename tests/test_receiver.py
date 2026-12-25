import numpy as np
import pytest
from adaptive_sdr.phy.receiver import receive_frame
from adaptive_sdr.phy.constellation import psk,qam


@pytest.mark.parametrize("c",[psk(2),psk(4),qam(16),qam(64),qam(256)])
def test_receiver(c):
    rng=np.random.default_rng(42)
    p=rng.choice([-1,1],64)+1j*rng.choice([-1,1],64)
    t=rng.choice([-1,1],64).astype(complex)
    bits=rng.integers(0,2,100*c.bits_per_symbol)
    x=np.r_[np.zeros(23),p,t,c.modulate(bits)]*(0.6+0.4j)
    x*=np.exp(2j*np.pi*1234*np.arange(len(x))/4e6)
    r=receive_frame(x,p,t,c,100,4e6,1234,0.99)
    assert r["frame_start"]==23
    np.testing.assert_array_equal(r["bits"],bits)
    assert r["quality"]["evm_rms"]<1e-10


def test_missing():
    with pytest.raises(ValueError):
        receive_frame(np.zeros(100),[1,-1],[1],psk(2),10,4e6)


def test_truncated():
    with pytest.raises(ValueError):
        receive_frame([1,-1,1],[1,-1],[1],psk(2),10,4e6,threshold=0.99)
