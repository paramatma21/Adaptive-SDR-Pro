import numpy as np
import pytest
from adaptive_sdr.phy.convolutional import encode,trellis


def test_known():
    y,s=encode([1,0,1],3,(0o7,0o5))
    np.testing.assert_array_equal(y,[1,1,1,0,0,0,1,0,1,1])
    assert s==0


@pytest.mark.parametrize("k,g",[(3,(7,5)),(7,(0o171,0o133)),(3,(7,5,3))])
def test_length(k,g):
    x=np.random.default_rng(42).integers(0,2,100)
    y,s=encode(x,k,g)
    assert len(y)==(100+k-1)*len(g)
    assert s==0


def test_streaming():
    x=np.random.default_rng(42).integers(0,2,200)
    a,s=encode(x[:77],terminate=False)
    b,t=encode(x[77:],initial_state=s)
    y,u=encode(x)
    np.testing.assert_array_equal(np.r_[a,b],y)
    assert t==u==0


def test_trellis():
    n,o=trellis()
    assert n.shape==(64,2)
    assert o.shape==(64,2,2)
    assert n[0,0]==0


def test_invalid():
    with pytest.raises(ValueError):
        encode([2])
    with pytest.raises(ValueError):
        trellis(1)
    with pytest.raises(ValueError):
        encode([1],initial_state=64)
