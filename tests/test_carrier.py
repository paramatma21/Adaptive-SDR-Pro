import numpy as np
import pytest
from adaptive_sdr.phy.carrier import correct_frequency,estimate_pilot_cfo,synchronize_frequency
from adaptive_sdr.phy.channel import frequency_offset,awgn


@pytest.mark.parametrize("offset",[-23000,-1500,0,1500,23000])
def test_two_stage(offset):
    rng = np.random.default_rng(42)
    p = rng.choice([-1,1],64)
    pilot = rng.choice([-1,1],512)
    x = np.r_[p,p,pilot,rng.choice([-1,1],100)]
    y = awgn(frequency_offset(x,4e6,offset,0.7),30,42)
    z,coarse,fine = synchronize_frequency(y,4e6,64,128,pilot)
    assert coarse+fine==pytest.approx(offset,abs=25)
    assert np.sqrt(np.mean(np.abs(z-x*np.exp(0.7j))**2))<0.06


def test_block_continuity():
    x = frequency_offset(np.ones(200),4e6,12000)
    y = np.r_[correct_frequency(x[:73],4e6,12000),correct_frequency(x[73:],4e6,12000,73)]
    np.testing.assert_allclose(y,1,atol=1e-12)


def test_invalid():
    with pytest.raises(ValueError):
        estimate_pilot_cfo([1,1],[1,0],4e6)
    with pytest.raises(ValueError):
        correct_frequency([1],0,1)
