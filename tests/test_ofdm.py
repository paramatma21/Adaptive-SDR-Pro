import numpy as np
import pytest
from adaptive_sdr.phy.ofdm import OFDM

@pytest.mark.parametrize("size",[16,64,128,256,1024])
@pytest.mark.parametrize("batch",[False,True])
def test_roundtrip(size,batch):
    rng=np.random.default_rng(42)
    shape=(3,size) if batch else (size,)
    x=rng.normal(size=shape)+1j*rng.normal(size=shape)
    modem=OFDM(size)
    np.testing.assert_allclose(modem.demodulate(modem.modulate(x)),x,atol=1e-12)

@pytest.mark.parametrize("size",[16,64,256])
def test_energy(size):
    x=np.random.default_rng(2).normal(size=size)+1j
    y=OFDM(size).modulate(x)
    np.testing.assert_allclose(np.sum(abs(x)**2),np.sum(abs(y)**2))

@pytest.mark.parametrize("bin_index",[0,1,7,15])
def test_tone(bin_index):
    x=np.zeros(16,dtype=complex)
    x[bin_index]=1
    y=OFDM(16).modulate(x)
    np.testing.assert_allclose(y,np.exp(2j*np.pi*bin_index*np.arange(16)/16)/4,atol=1e-12)

def test_awgn():
    rng=np.random.default_rng(7)
    x=(2*rng.integers(0,2,(20,64))-1)+1j*(2*rng.integers(0,2,(20,64))-1)
    m=OFDM(64)
    y=m.modulate(x)+0.01*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
    z=m.demodulate(y)
    np.testing.assert_array_equal(z.real>0,x.real>0)
    np.testing.assert_array_equal(z.imag>0,x.imag>0)

@pytest.mark.parametrize("size",[0,1,3,63])
def test_invalid_size(size):
    with pytest.raises(ValueError):
        OFDM(size)

def test_invalid_data():
    m=OFDM(16)
    with pytest.raises(ValueError):
        m.modulate([1,2])
    with pytest.raises(ValueError):
        m.demodulate(np.full(16,np.nan))
