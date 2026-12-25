import numpy as np
import pytest
from adaptive_sdr.phy.convolutional import encode
from adaptive_sdr.phy.viterbi import decode

@pytest.mark.parametrize("soft",[False,True])
@pytest.mark.parametrize("k,g",[(3,(7,5)),(7,(0o171,0o133)),(3,(7,5,3))])
def test_roundtrip(soft,k,g):
    x=np.random.default_rng(42).integers(0,2,200)
    y,_=encode(x,k,g)
    obs=10*(1-2*y.astype(float)) if soft else y
    np.testing.assert_array_equal(decode(obs,k,g,soft=soft),x)

def test_errors():
    x=np.random.default_rng(42).integers(0,2,200)
    y,_=encode(x)
    y[[12,70,150,240]]^=1
    np.testing.assert_array_equal(decode(y),x)

def test_soft_noise():
    rng=np.random.default_rng(42)
    x=rng.integers(0,2,1000)
    y,_=encode(x)
    llr=1-2*y.astype(float)+rng.normal(0,0.4,len(y))
    np.testing.assert_array_equal(decode(llr,soft=True),x)

def test_unterminated():
    x=np.random.default_rng(42).integers(0,2,100)
    y,_=encode(x,terminate=False,initial_state=5)
    np.testing.assert_array_equal(decode(y,terminated=False,initial_state=5),x)

def test_invalid():
    with pytest.raises(ValueError):
        decode([1])
    with pytest.raises(ValueError):
        decode([2,2])
