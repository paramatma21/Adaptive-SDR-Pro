import numpy as np
import pytest
from adaptive_sdr.phy import frequency as f


@pytest.mark.parametrize("name,h,bt",[("fsk",1,None),("gfsk",1,0.5),("msk",0.5,None),("gmsk",0.5,0.3)])
@pytest.mark.parametrize("sps",[4,8,16])
def test_roundtrip(name,h,bt,sps):
    b = np.random.default_rng(42).integers(0,2,256)
    x = getattr(f,name)(b,sps)
    assert len(x)==len(b)*sps+1
    np.testing.assert_allclose(np.abs(x),1,atol=1e-12)
    np.testing.assert_array_equal(f.demodulate(x,sps,h,bt),b)


def test_invalid():
    with pytest.raises(ValueError):
        f.modulate([2])
    with pytest.raises(ValueError):
        f.modulate([1],sps=1)
    with pytest.raises(ValueError):
        f.demodulate([1,2])
