import numpy as np
import pytest
from adaptive_sdr.phy.interleaving import Interleaver

@pytest.mark.parametrize("rows,columns",[(1,1),(2,3),(4,8),(16,16)])
def test_block(rows,columns):
    c=Interleaver.block(rows,columns)
    x=np.arange(rows*columns)
    np.testing.assert_array_equal(c.deinterleave(c.interleave(x)),x)

def test_known_order():
    np.testing.assert_array_equal(Interleaver.block(2,3).interleave(np.arange(6)),[0,3,1,4,2,5])

@pytest.mark.parametrize("dtype",[np.uint8,np.float32,np.complex64])
def test_batch(dtype):
    c=Interleaver.random(32,42)
    x=np.arange(64).reshape(2,32).astype(dtype)
    y=c.deinterleave(c.interleave(x))
    assert y.dtype==x.dtype
    np.testing.assert_array_equal(y,x)

def test_seed():
    np.testing.assert_array_equal(Interleaver.random(128,42).permutation,Interleaver.random(128,42).permutation)

def test_burst_spread():
    c=Interleaver.block(4,8)
    errors=np.zeros(32)
    errors[:4]=1
    np.testing.assert_array_equal(np.flatnonzero(c.deinterleave(errors)),[0,8,16,24])

@pytest.mark.parametrize("p",[[0,0],[1,2],[],[0.0,1.0]])
def test_invalid_permutation(p):
    with pytest.raises(ValueError):
        Interleaver(p)

def test_invalid_size():
    with pytest.raises(ValueError):
        Interleaver.block(0,4)
    with pytest.raises(ValueError):
        Interleaver.random(0,42)
    with pytest.raises(ValueError):
        Interleaver.block(2,3).interleave([1,2])
