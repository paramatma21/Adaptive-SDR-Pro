import numpy as np
import pytest

from adaptive_sdr.spectrum.interference import detect_interference


def test_detects_narrowband_tone_above_noise_floor():
    rng = np.random.default_rng(1451)
    count = 4096
    n = np.arange(count)
    noise = 0.05 * (rng.normal(size=count) + 1j * rng.normal(size=count)) / np.sqrt(2)
    tone = np.exp(2j * np.pi * 317 * n / count)
    result = detect_interference(noise + 0.4 * tone, noise_power=0.0025)
    assert result.detected is True
    assert result.interference_type == "narrowband"
    assert result.peak_to_median_db >= 10.0


def test_detects_elevated_broadband_power():
    rng = np.random.default_rng(1452)
    samples = (rng.normal(size=4096) + 1j * rng.normal(size=4096)) * 2.0
    result = detect_interference(samples, noise_power=1.0, broadband_threshold_db=6.0)
    assert result.detected is True
    assert result.interference_type == "broadband"


def test_noise_like_iq_does_not_trigger_interference():
    rng = np.random.default_rng(1453)
    samples = (rng.normal(size=4096) + 1j * rng.normal(size=4096)) / np.sqrt(2)
    result = detect_interference(samples, noise_power=1.0)
    assert result.detected is False
    assert result.interference_type == "none"


@pytest.mark.parametrize("samples,noise", [
    (np.ones(4), 1.0),
    (np.ones(32), 0.0),
    (np.ones(32), np.nan),
])
def test_rejects_invalid_observation_or_noise_reference(samples, noise):
    with pytest.raises(ValueError):
        detect_interference(samples, noise)


def test_rejects_non_finite_threshold():
    with pytest.raises(ValueError, match="thresholds must be finite"):
        detect_interference(np.ones(64), 1.0, narrowband_peak_threshold_db=np.inf)
