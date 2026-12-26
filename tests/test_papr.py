import numpy as np
import pytest
from adaptive_sdr.phy.papr import papr_db,normalize_power,clip_amplitude,clip_and_filter

@pytest.mark.parametrize("n",[16,64,256])
def test_constant(n):
    assert papr_db(np.exp(2j*np.pi*np.arange(n)/n))==pytest.approx(0,abs=1e-12)

@pytest.mark.parametrize("n",[16,64,256])
def test_peak(n):
    x=np.zeros(n)
    x[0]=1
    assert papr_db(x)==pytest.approx(10*np.log10(n))

@pytest.mark.parametrize("power",[0.1,1,2])
def test_normalization(power):
    x=np.array([[1,2,3],[2,4,6]],complex)
    y=normalize_power(x,power)
    np.testing.assert_allclose(np.mean(abs(y)**2,axis=-1),power)
    np.testing.assert_allclose(papr_db(y),papr_db(x))

@pytest.mark.parametrize("ratio",[0,3,6])
def test_clipping(ratio):
    x=np.ones(64,complex)
    x[0]=20j
    y=clip_amplitude(x,ratio)
    assert np.max(abs(y))<=np.sqrt(np.mean(abs(x)**2))*10**(ratio/20)+1e-12
    assert papr_db(y)<papr_db(x)
    assert y[0].real==0 and y[0].imag>0

@pytest.mark.parametrize("batch",[False,True])
def test_filter(batch):
    mask=np.zeros(64,bool)
    mask[1:25]=True
    mask[-24:]=True
    f=mask.astype(complex)
    if batch:
        f=np.stack([f,2*f])
    x=np.fft.ifft(f,axis=-1,norm="ortho")
    y=clip_and_filter(x,mask,3,5)
    z=np.fft.fft(y,axis=-1,norm="ortho")
    np.testing.assert_allclose(z[...,~mask],0,atol=1e-12)
    assert np.all(papr_db(y)<papr_db(x))

def test_invalid():
    with pytest.raises(ValueError):
        papr_db([0,0])
    with pytest.raises(ValueError):
        normalize_power([1],0)
    with pytest.raises(ValueError):
        clip_amplitude([1],-1)
    with pytest.raises(ValueError):
        clip_and_filter([1,2],[False,False],3)
