import numpy as np
import pytest
from adaptive_sdr.phy.soft_demod import demap_llr

@pytest.mark.parametrize("method",["exact","maxlog"])
@pytest.mark.parametrize("order",[2,4,8,16,64,256])
def test_constellations(method,order):
    k=int(np.log2(order))
    labels=((np.arange(order)[:,None]>>np.arange(k-1,-1,-1))&1)
    if order in (16,64,256):
        side=int(np.sqrt(order))
        a=2*np.arange(side)-side+1
        c=(a[:,None]+1j*a[None,:]).ravel()
    else:
        c=np.exp(2j*np.pi*np.arange(order)/order)
    llr=demap_llr(c,c,labels,0.001,method)
    np.testing.assert_array_equal(llr<0,labels)

@pytest.mark.parametrize("method",["exact","maxlog"])
def test_bpsk_formula(method):
    y=np.array([-1,-0.2,0,0.2,1])+0.3j
    llr=demap_llr(y,[1,-1],[[0],[1]],0.5,method)
    np.testing.assert_allclose(llr[:,0],8*y.real,atol=1e-12)

def test_batch():
    assert demap_llr(np.ones((2,3)),[1,-1],[[0],[1]],1).shape==(2,3,1)

def test_noise_confidence():
    a=demap_llr([1],[1,-1],[[0],[1]],1)
    b=demap_llr([1],[1,-1],[[0],[1]],2)
    np.testing.assert_allclose(a,2*b)

@pytest.mark.parametrize("variance",[0,-1,np.nan,np.inf])
def test_invalid_variance(variance):
    with pytest.raises(ValueError):
        demap_llr([1],[1,-1],[[0],[1]],variance)

def test_invalid_labels():
    with pytest.raises(ValueError):
        demap_llr([1],[1,-1],[[0],[0]],1)

def test_invalid_method():
    with pytest.raises(ValueError):
        demap_llr([1],[1,-1],[[0],[1]],1,"other")
