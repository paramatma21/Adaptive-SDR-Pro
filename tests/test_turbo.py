import numpy as np
import pytest
from adaptive_sdr.phy.turbo import encode,decode

@pytest.mark.parametrize("n",[16,64,128])
def test_roundtrip(n):
    rng=np.random.default_rng(42)
    x=rng.integers(0,2,n)
    p=rng.permutation(n)
    y=encode(x,p)
    assert len(y)==3*n
    np.testing.assert_array_equal(decode(8*(1-2*y.astype(float)),p),x)

def test_corruption():
    rng=np.random.default_rng(42)
    x=rng.integers(0,2,128)
    p=rng.permutation(len(x))
    y=encode(x,p)
    llr=8*(1-2*y.astype(float))
    llr[[30,90,150]]*=-0.25
    np.testing.assert_array_equal(decode(llr,p),x)

def test_invalid():
    with pytest.raises(ValueError):
        encode([0,1],[0,0])
    with pytest.raises(ValueError):
        decode([1,2],[0])
