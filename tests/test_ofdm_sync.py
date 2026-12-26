import numpy as np
import pytest
from adaptive_sdr.phy.ofdm_sync import find_preamble,estimate_cfo,correct_cfo,correct_pilot_phase

@pytest.mark.parametrize("offset",[0,17,100])
def test_timing(offset):
    rng=np.random.default_rng(42)
    p=rng.normal(size=64)+1j*rng.normal(size=64)
    x=np.concatenate([np.zeros(offset),p,np.zeros(23)])
    i,s=find_preamble(x,p)
    assert i==offset
    assert s==pytest.approx(1)

@pytest.mark.parametrize("hz",[-10000,-1000,0,1000,10000])
def test_cfo(hz):
    rng=np.random.default_rng(42)
    p=rng.normal(size=64)+1j*rng.normal(size=64)
    x=np.tile(p,2)
    fs=4e6
    y=x*np.exp(2j*np.pi*hz*np.arange(len(x))/fs)
    f=estimate_cfo(y,64,fs)
    assert f==pytest.approx(hz,abs=1e-9)
    np.testing.assert_allclose(correct_cfo(y,f,fs),x,atol=1e-12)

@pytest.mark.parametrize("phase",[-2,-0.3,0,0.8,2.5])
def test_pilot_phase(phase):
    x=np.arange(1,17)+1j
    p=[-3,3]
    y=x*np.exp(1j*phase)
    z,a=correct_pilot_phase(y,p,x[p])
    np.testing.assert_allclose(z,x,atol=1e-12)
    assert a==pytest.approx(phase)

def test_batch_phase():
    x=np.ones((3,16),complex)
    phases=np.array([0.2,-0.5,1.1])
    z,a=correct_pilot_phase(x*np.exp(1j*phases[:,None]),[1,3],[1,1])
    np.testing.assert_allclose(z,x,atol=1e-12)
    np.testing.assert_allclose(a,phases)

def test_chunk_correction():
    x=np.ones(100,complex)
    y=x*np.exp(2j*np.pi*1000*np.arange(100)/4e6)
    np.testing.assert_allclose(correct_cfo(y[37:],1000,4e6,37),x[37:],atol=1e-12)

def test_invalid():
    with pytest.raises(ValueError):
        find_preamble([1],[1,2])
    with pytest.raises(ValueError):
        estimate_cfo([0,0],1,1)
    with pytest.raises(ValueError):
        correct_cfo([1],1,0)
    with pytest.raises(ValueError):
        correct_pilot_phase([1,1],[0,0],[1,1])
