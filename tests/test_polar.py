import numpy as np
import pytest
from adaptive_sdr.phy.polar import Polar

@pytest.mark.parametrize("v",range(16))
def test_roundtrip(v):
    c=Polar(8,[3,5,6,7])
    x=np.array([(v>>i)&1 for i in range(4)])
    y=c.encode(x)
    np.testing.assert_array_equal(c.decode(10*(1-2*y.astype(float))),x)

@pytest.mark.parametrize("position",range(8))
def test_single_error(position):
    c=Polar(8,[3,5,6,7])
    x=np.array([1,0,1,1])
    llr=10*(1-2*c.encode(x).astype(float))
    llr[position]*=-0.1
    np.testing.assert_array_equal(c.decode(llr),x)

def test_known_vector():
    c=Polar(4,[2,3])
    np.testing.assert_array_equal(c.encode([1,0]),[1,0,1,0])

def test_invalid():
    with pytest.raises(ValueError):
        Polar(7,[1])
    with pytest.raises(ValueError):
        Polar(8,[3,3])
    with pytest.raises(ValueError):
        Polar(8,[7]).decode([1])
