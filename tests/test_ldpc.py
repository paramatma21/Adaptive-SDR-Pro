import numpy as np
import pytest
from adaptive_sdr.phy.ldpc import LDPC,reference_code

@pytest.mark.parametrize("v",range(16))
def test_roundtrip(v):
    c=reference_code()
    x=np.array([(v>>i)&1 for i in range(4)])
    y=c.encode(x)
    assert not c.syndrome(y).any()
    out,ok,_=c.decode(8*(1-2*y.astype(float)))
    assert ok
    np.testing.assert_array_equal(out,x)

@pytest.mark.parametrize("position",range(8))
def test_single_error(position):
    c=reference_code()
    x=np.array([1,0,1,1])
    y=c.encode(x)
    llr=8*(1-2*y.astype(float))
    llr[position]*=-0.1
    out,ok,_=c.decode(llr)
    assert ok
    np.testing.assert_array_equal(out,x)

def test_invalid():
    with pytest.raises(ValueError):
        LDPC([[1,0,0]])
    with pytest.raises(ValueError):
        reference_code().decode([1])
