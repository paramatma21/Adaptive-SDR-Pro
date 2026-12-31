import numpy as np
import pytest

from adaptive_sdr.spectrum.sensing import (
    EnergyDetectionResult,
    energy_detect,
    spectrum_occupancy,
)


def test_energy_detector_classifies_noise_only_channel_as_idle():
    rng = np.random.default_rng(1401)
    noise = (rng.normal(size=4096) + 1j * rng.normal(size=4096)) / np.sqrt(2)
    result = energy_detect(noise, noise_power=1.0, threshold_db=10.0)
    assert isinstance(result, EnergyDetectionResult)
    assert result.occupied is False
    assert result.measured_power < result.threshold_power


def test_energy_detector_classifies_high_energy_channel_as_occupied():
    samples = np.full(1024, 2 + 0j)
    result = energy_detect(samples, noise_power=1.0, threshold_db=6.0)
    assert result.occupied is True
    assert result.measured_power == pytest.approx(4.0)
    assert result.threshold_power == pytest.approx(10 ** 0.6)


def test_spectrum_occupancy_returns_one_result_per_channel():
    samples = np.stack([np.zeros(128), np.full(128, 2 + 0j)])
    results = spectrum_occupancy(samples, noise_power=[1.0, 1.0], threshold_db=6.0)
    assert [item.occupied for item in results] == [False, True]


@pytest.mark.parametrize("samples,noise", [
    ([], 1.0),
    ([1, np.nan], 1.0),
    ([1, 2], 0.0),
    ([1, 2], np.inf),
])
def test_energy_detector_rejects_invalid_inputs(samples, noise):
    with pytest.raises(ValueError):
        energy_detect(samples, noise)


def test_spectrum_occupancy_rejects_noise_reference_shape_mismatch():
    with pytest.raises(ValueError, match="one value per channel"):
        spectrum_occupancy(np.ones((2, 64)), [1.0, 1.0, 1.0])
