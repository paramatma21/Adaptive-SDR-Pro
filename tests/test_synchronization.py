import numpy as np
import pytest
from adaptive_sdr.phy.synchronization import detect_energy,detect_preamble,estimate_repeated_cfo
from adaptive_sdr.phy.channel import frequency_offset,awgn


def test_energy():
    indices,power = detect_energy(np.r_[np.zeros(20),np.ones(20)],4,0.99)
    assert indices[0]==20
    assert power[-1]==pytest.approx(1)


@pytest.mark.parametrize("offset",[0,17,123])
def test_preamble(offset):
    rng = np.random.default_rng(42)
    p = rng.choice([-1,1],128)+1j*rng.choice([-1,1],128)
    x = np.r_[np.zeros(offset),p*0.3*np.exp(1.2j),np.zeros(50)]
    index,score = detect_preamble(awgn(x,30,42),p)
    assert index==offset and score>0.99


def test_absent():
    assert detect_preamble(np.zeros(128),[1,-1])[0] is None


@pytest.mark.parametrize("offset",[-1500,0,1500])
def test_cfo(offset):
    p = np.random.default_rng(42).choice([-1,1],64)
    x = frequency_offset(np.tile(p,4),4e6,offset)
    assert estimate_repeated_cfo(x,64,4e6)==pytest.approx(offset,abs=1e-8)


def test_invalid():
    with pytest.raises(ValueError):
        detect_preamble([1],[0])
    with pytest.raises(ValueError):
        estimate_repeated_cfo([1,2],2,4e6)
