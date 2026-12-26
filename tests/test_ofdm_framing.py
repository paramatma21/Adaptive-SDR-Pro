import numpy as np
import pytest
from adaptive_sdr.phy.ofdm import OFDM
from adaptive_sdr.phy.ofdm_framing import add_cp,remove_cp,SubcarrierAllocation

@pytest.mark.parametrize("length",[0,1,4,16])
@pytest.mark.parametrize("batch",[False,True])
def test_cp(length,batch):
    x=np.arange(32).reshape(2,16) if batch else np.arange(16)
    y=add_cp(x,length)
    assert y.shape[-1]==16+length
    if length:
        np.testing.assert_array_equal(y[...,:length],x[...,-length:])
    np.testing.assert_array_equal(remove_cp(y,length,16),x)

@pytest.mark.parametrize("batch",[False,True])
def test_allocation(batch):
    a=SubcarrierAllocation(16,[-3,-2,1,2],[-1,3])
    d=np.arange(8).reshape(2,4) if batch else np.arange(4)
    p=np.array([1,-1])
    x=a.allocate(d,p)
    z,q=a.extract(x)
    np.testing.assert_array_equal(z,d)
    np.testing.assert_array_equal(q,np.broadcast_to(p,d.shape[:-1]+(2,)))
    assert np.all(x[...,0]==0)
    assert np.all(x[...,4:13]==0)

def test_no_pilots():
    a=SubcarrierAllocation(16,[1,-1])
    x=a.allocate([1,2])
    np.testing.assert_array_equal(a.extract(x)[0],[1,2])

def test_multipath():
    m=OFDM(64)
    rng=np.random.default_rng(42)
    x=rng.normal(size=64)+1j*rng.normal(size=64)
    h=np.array([1,0.2j,0.3])
    y=np.convolve(add_cp(m.modulate(x),8),h)[:72]
    z=m.demodulate(remove_cp(y,8,64))
    np.testing.assert_allclose(z,x*np.fft.fft(h,64),atol=1e-12)

@pytest.mark.parametrize("data,pilots",[([0],[]),([8],[]),([-9],[]),([1,1],[]),([1],[1]),([],[]),([1],[0])])
def test_invalid_bins(data,pilots):
    with pytest.raises(ValueError):
        SubcarrierAllocation(16,data,pilots)

def test_invalid_cp():
    with pytest.raises(ValueError):
        add_cp(np.arange(4),5)
    with pytest.raises(ValueError):
        remove_cp(np.arange(4),1,4)

def test_invalid_symbols():
    a=SubcarrierAllocation(16,[1,2],[3])
    with pytest.raises(ValueError):
        a.allocate([1])
    with pytest.raises(ValueError):
        a.allocate([1,2])
    with pytest.raises(ValueError):
        a.extract([1])
