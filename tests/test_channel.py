import numpy as np
import pytest
from adaptive_sdr.phy.channel import awgn,fading,frequency_offset,multipath


@pytest.mark.parametrize("snr",[0,10,20,30])
def test_awgn(snr):
    x = np.ones(100000,dtype=complex)
    y = awgn(x,snr,42)
    actual = -10*np.log10(np.mean(np.abs(y-x)**2))
    assert actual==pytest.approx(snr,abs=0.1)
    np.testing.assert_array_equal(y,awgn(x,snr,42))


@pytest.mark.parametrize("k",[None,0,10,20])
def test_fading(k):
    x = np.ones(100000)
    y,h = fading(x,k,42,1)
    np.testing.assert_array_equal(y,h)
    assert np.mean(np.abs(h)**2)==pytest.approx(1,abs=0.03)
    if k is not None:
        assert abs(np.mean(h))==pytest.approx(np.sqrt(10**(k/10)/(1+10**(k/10))),abs=0.02)


def test_block_fading():
    _,h = fading(np.ones(10),rng=42,block_samples=4)
    assert h[0]==h[3] and h[4]==h[7] and h[0]!=h[4]


def test_offset():
    x = frequency_offset(np.ones(1000),10000,123,0.4)
    assert np.angle(x[0])==pytest.approx(0.4)
    np.testing.assert_allclose(np.angle(x[1:]*x[:-1].conj()),2*np.pi*123/10000)


def test_multipath():
    np.testing.assert_allclose(multipath([1,0,0],[1,0,0.5j]),[1,0,0.5j,0,0])


def test_invalid():
    with pytest.raises(ValueError):
        awgn([],10)
    with pytest.raises(ValueError):
        fading([1],block_samples=0)
    with pytest.raises(ValueError):
        frequency_offset([1],0,1)
