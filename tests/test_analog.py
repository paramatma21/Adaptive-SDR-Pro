import numpy as np
import pytest
from adaptive_sdr.phy import analog as a


def message():
    return 0.7*np.sin(2*np.pi*10*np.arange(1000)/1000)


def test_am():
    m = message()
    np.testing.assert_allclose(a.am_demodulate(a.am_modulate(m)),m,atol=1e-12)


def test_fm():
    m = message()
    np.testing.assert_allclose(a.fm_demodulate(a.fm_modulate(m,48000,5000),48000,5000),m[1:],atol=1e-12)


def test_pm():
    m = message()
    np.testing.assert_allclose(a.pm_demodulate(a.pm_modulate(m)),m,atol=1e-12)


@pytest.mark.parametrize("sideband",["usb","lsb"])
def test_ssb(sideband):
    m = message()
    x = a.ssb_modulate(m,sideband)
    np.testing.assert_allclose(a.ssb_demodulate(x),m,atol=1e-12)
    spectrum = np.fft.fft(x)
    unwanted = spectrum[501:] if sideband == "usb" else spectrum[1:500]
    assert np.max(np.abs(unwanted)) < 1e-10


def test_invalid():
    with pytest.raises(ValueError):
        a.am_modulate([-2])
    with pytest.raises(ValueError):
        a.fm_modulate([1],100,100)
    with pytest.raises(ValueError):
        a.pm_modulate([4])
    with pytest.raises(ValueError):
        a.ssb_modulate([1],"invalid")
