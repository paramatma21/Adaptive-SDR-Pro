import pytest

from adaptive_sdr.spectrum.available import identify_available_channels
from adaptive_sdr.spectrum.interference import InterferenceDetectionResult
from adaptive_sdr.spectrum.sensing import EnergyDetectionResult


def energy(power, occupied, snr):
    return EnergyDetectionResult(power, 2.0, occupied, snr)


def interference(detected, kind="none"):
    return InterferenceDetectionResult(detected, kind, 1.0, 2.0, 0, 0.0, 1.0)


def test_available_channel_identification_excludes_occupied_and_interfered():
    frequencies = [915e6, 920e6, 925e6, 930e6]
    occupancy = [energy(0.8, False, -1.0), energy(3.0, True, 4.0),
                 energy(0.5, False, -3.0), energy(0.7, False, -2.0)]
    interference_results = [interference(False), interference(False),
                            interference(True, "narrowband"), interference(False)]
    result = identify_available_channels(frequencies, occupancy, interference_results)
    assert [item.frequency_hz for item in result] == [930e6, 915e6]
    assert [item.measured_power for item in result] == [0.7, 0.8]


def test_available_channels_empty_when_every_candidate_is_blocked():
    result = identify_available_channels(
        [2.4e9, 2.41e9],
        [energy(3.0, True, 4.0), energy(0.8, False, -1.0)],
        [interference(False), interference(True, "broadband")],
    )
    assert result == ()


def test_available_channel_ranking_is_deterministic_for_ties():
    result = identify_available_channels(
        [2.42e9, 2.41e9],
        [energy(0.5, False, -3.0), energy(0.5, False, -3.0)],
        [interference(False), interference(False)],
    )
    assert [item.frequency_hz for item in result] == [2.41e9, 2.42e9]


@pytest.mark.parametrize("frequencies,occupancy,interference_results", [
    ([], [], []),
    ([1.0, 2.0], [energy(0.5, False, -3.0)], [interference(False)]),
    ([1.0, 1.0], [energy(0.5, False, -3.0)] * 2, [interference(False)] * 2),
    ([0.0], [energy(0.5, False, -3.0)], [interference(False)]),
])
def test_rejects_invalid_candidate_inputs(frequencies, occupancy, interference_results):
    with pytest.raises(ValueError):
        identify_available_channels(frequencies, occupancy, interference_results)


def test_rejects_untyped_observation_results():
    with pytest.raises(ValueError, match="EnergyDetectionResult"):
        identify_available_channels([915e6], [object()], [interference(False)])
