import numpy as np
import pytest
from adaptive_sdr.phy.quality import pilot_quality,QualityMonitor


def test_known_error():
    q=pilot_quality([1+0.1j,-1+0.1j],[1,-1])
    assert q["evm_rms"]==pytest.approx(0.1)
    assert q["effective_snr_db"]==pytest.approx(20)


def test_perfect():
    assert np.isinf(pilot_quality([1],[1])["effective_snr_db"])


def test_window():
    m=QualityMonitor(2)
    for e in [0.5,0.2,0.1]:
        m.update([1+e],[1],cfo_hz=10,timing_error_samples=e,clock_ppm=20)
    q=m.summary()
    assert q["blocks"]==2
    assert q["evm_rms"]==pytest.approx(np.sqrt(0.025))
    assert q["mean_cfo_hz"]==10
    assert q["mean_clock_ppm"]==20
    assert q["error_power_change"]<0


def test_invalid():
    with pytest.raises(ValueError):
        pilot_quality([1],[0])
    with pytest.raises(ValueError):
        QualityMonitor().summary()
    with pytest.raises(ValueError):
        QualityMonitor().update([1],[1],cfo_hz=float("nan"))
