import numpy as np
import pytest

from adaptive_sdr.phy.mimo import (
    align_channels, alamouti_decode, alamouti_encode, bit_error_rate,
    calibrate_channels, equalize_mmse, equalize_zf, estimate_channel_ls,
    packet_error_rate, spatial_multiplex, throughput_bps,
)


def channel():
    return np.array([[1 + 0.2j, 0.25 - 0.1j],
                     [-0.15 + 0.05j, 0.9 - 0.3j]])


def test_ls_channel_estimation_and_spatial_stream_recovery():
    rng = np.random.default_rng(1301)
    pilots = rng.choice([-1, 1], (2, 64)) + 0j
    h = channel()
    received = h @ pilots
    np.testing.assert_allclose(estimate_channel_ls(pilots, received), h, atol=1e-12)
    data = rng.choice([-1, 1], (2, 100)) + 0j
    np.testing.assert_allclose(equalize_zf(spatial_multiplex(data, h), h), data, atol=1e-12)


def test_mmse_detector_matches_clean_zf_solution():
    data = np.array([[1, -1, 1j], [-1j, 1, -1]], dtype=complex)
    h = channel()
    y = spatial_multiplex(data, h)
    np.testing.assert_allclose(equalize_mmse(y, h, 1e-12), data, atol=1e-10)


def test_alamouti_diversity_round_trip():
    symbols = np.array([1+1j, -1+1j, -1-1j, 1-1j])
    h = channel()
    encoded = alamouti_encode(symbols)
    received = h @ encoded
    np.testing.assert_allclose(alamouti_decode(received, h), symbols, atol=1e-12)


def test_channel_alignment_uses_common_sample_interval():
    x = np.array([[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]], dtype=complex)
    aligned = align_channels(x, [0, 2])
    np.testing.assert_array_equal(aligned, [[2, 3, 4], [10, 11, 12]])


def test_per_channel_complex_calibration():
    reference = np.array([1+0j, 1+0j])
    samples = np.array([[2j]*4, [2+0j]*4])
    np.testing.assert_allclose(calibrate_channels(samples, reference), np.ones((2, 4)))


def test_link_metrics():
    assert throughput_bps(1200, 2) == 600
    assert bit_error_rate([0, 1, 1, 0], [0, 0, 1, 1]) == 0.5
    assert packet_error_rate(100, 3) == 0.03


@pytest.mark.parametrize("fn,args", [
    (estimate_channel_ls, (np.ones((2, 8)), np.ones((2, 8)))),
    (equalize_zf, (np.ones((2, 8)), np.ones((2, 2)))),
    (alamouti_encode, ([1, 2, 3],)),
    (alamouti_decode, (np.ones((2, 3)), np.eye(2))),
    (align_channels, (np.ones((2, 4)), [0, 10])),
    (calibrate_channels, (np.zeros((2, 4)), [1, 1])),
    (bit_error_rate, ([0, 1], [0])),
    (packet_error_rate, (10, 11)),
])
def test_invalid_inputs_rejected(fn, args):
    with pytest.raises(ValueError):
        fn(*args)
