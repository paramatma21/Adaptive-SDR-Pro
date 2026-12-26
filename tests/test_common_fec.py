import numpy as np
import pytest
from adaptive_sdr.phy.common_fec import FEC
from adaptive_sdr.phy.transceiver_config import CODINGS

@pytest.mark.parametrize("name",sorted(CODINGS))
@pytest.mark.parametrize("seed",[1,2,3])
def test_roundtrip(name,seed):
    f=FEC(name)
    b=np.random.default_rng(seed).integers(0,2,f.k,dtype=np.uint8)
    c=f.encode(b)
    assert c.shape==(f.n,)
    assert f.rate==f.k/f.n
    np.testing.assert_array_equal(f.decode(20*(1-2*c.astype(float))),b)

@pytest.mark.parametrize("name",["repetition","hamming","bch","reed_solomon"])
def test_single_error(name):
    f=FEC(name)
    b=np.random.default_rng(4).integers(0,2,f.k,dtype=np.uint8)
    c=f.encode(b)
    c[0]^=1
    np.testing.assert_array_equal(f.decode(20*(1-2*c.astype(float))),b)

@pytest.mark.parametrize("name",sorted(CODINGS))
def test_invalid(name):
    f=FEC(name)
    with pytest.raises(ValueError): f.encode(np.zeros(f.k+1))
    with pytest.raises(ValueError): f.encode(np.full(f.k,2))
    with pytest.raises(ValueError): f.decode(np.zeros(f.n+1))
    with pytest.raises(ValueError): f.decode(np.full(f.n,np.nan))

def test_unknown():
    with pytest.raises(ValueError): FEC("unknown")
