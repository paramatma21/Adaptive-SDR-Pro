import pytest

from adaptive_sdr.spectrum.available import AvailableChannel
from adaptive_sdr.spectrum.policy import (
    AllocationRequest,
    PrimaryUserObservation,
    PrimaryUserProtectionPolicy,
    TransmissionFeedback,
    TransmissionLimits,
    adapt_transmission_parameters,
    allocate_spectrum,
    make_cognitive_decision,
    primary_user_blocked,
    select_channel,
)


def channels():
    return (
        AvailableChannel(915e6, 0.4, 18.0, "none"),
        AvailableChannel(920e6, 0.2, 22.0, "none"),
        AvailableChannel(925e6, 0.3, 15.0, "none"),
    )


def test_dynamic_selection_uses_lowest_power_candidate_and_filters():
    assert select_channel(channels()).frequency_hz == 920e6
    assert select_channel(channels(), excluded_frequencies_hz=[920e6]).frequency_hz == 925e6
    assert select_channel(channels(), minimum_snr_db=23.0) is None


def test_spectrum_allocation_assigns_distinct_channels_by_priority():
    result = allocate_spectrum(
        channels(),
        [AllocationRequest("low", priority=1), AllocationRequest("urgent", priority=9)],
    )
    assert result[0].request_id == "urgent"
    assert len({item.frequency_hz for item in result}) == 2


def test_primary_user_protection_fails_closed_for_missing_or_stale_observation():
    policy = PrimaryUserProtectionPolicy(((900e6, 910e6),), 1.0, 0.9)
    assert primary_user_blocked(905e6, [], policy)
    assert primary_user_blocked(915e6, [PrimaryUserObservation(915e6, False, 0.99, 2.0)], policy)
    assert primary_user_blocked(915e6, [PrimaryUserObservation(915e6, True, 0.99)], policy)
    assert not primary_user_blocked(915e6, [PrimaryUserObservation(915e6, False, 0.99)], policy)


def test_adaptation_stays_within_power_and_rate_limits():
    limits = TransmissionLimits(0.0, 10.0, 1000, 10000)
    result = adapt_transmission_parameters(TransmissionFeedback(22.0, 0.2), 9.5, limits)
    assert result.power_dbm == 10.0
    assert result.modulation == "16QAM"
    assert 1000 <= result.data_rate_bps <= 10000
    assert result.advisory_only


def test_decision_engine_blocks_unknown_primary_user_state():
    policy = PrimaryUserProtectionPolicy()
    result = make_cognitive_decision(
        channels(), [], policy, [AllocationRequest("stream")],
        TransmissionFeedback(15.0, 0.02), 4.0,
        TransmissionLimits(0.0, 10.0, 1000, 10000),
    )
    assert result.selected_frequency_hz is None
    assert result.allocations == ()
    assert len(result.blocked_frequencies_hz) == 3
    assert "fresh" in result.reason


def test_decision_engine_selects_only_protected_clear_candidates():
    observations = [
        PrimaryUserObservation(915e6, False, 0.99),
        PrimaryUserObservation(920e6, False, 0.99),
        PrimaryUserObservation(925e6, True, 0.99),
    ]
    result = make_cognitive_decision(
        channels(), observations, PrimaryUserProtectionPolicy(),
        [AllocationRequest("stream")], TransmissionFeedback(22.0, 0.005),
        5.0, TransmissionLimits(0.0, 10.0, 1000, 10000),
    )
    assert result.selected_frequency_hz == 920e6
    assert result.blocked_frequencies_hz == (925e6,)
    assert result.allocations[0].frequency_hz == 920e6


def test_duplicate_allocation_request_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        allocate_spectrum(channels(), [AllocationRequest("x"), AllocationRequest("x")])
