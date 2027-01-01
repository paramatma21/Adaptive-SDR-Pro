import numpy as np
import pytest

from adaptive_sdr.gui.spectrum_monitor import analyze_iq_window, parse_scan_frequencies


def test_analyze_iq_window_publishes_real_iq_metrics_and_spectrum():
    rng = np.random.default_rng(42)
    samples = (rng.normal(size=1024) + 1j * rng.normal(size=1024)) * 0.01
    result = analyze_iq_window(
        samples,
        center_frequency_hz=915e6,
        sample_rate=1e6,
        noise_power=1e-4,
        timestamp_s=10.0,
    )
    assert result["frequencies_hz"].shape == samples.shape
    assert result["power_db"].shape == samples.shape
    assert result["snapshot"].channels[0].frequency_hz == 915e6
    assert result["snapshot"].updated_at_s == 10.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"center_frequency_hz": 0, "sample_rate": 1e6, "noise_power": 1e-4},
        {"center_frequency_hz": 915e6, "sample_rate": 0, "noise_power": 1e-4},
        {"center_frequency_hz": 915e6, "sample_rate": 1e6, "noise_power": 0},
    ],
)
def test_analyze_iq_window_rejects_invalid_radio_measurement_settings(kwargs):
    with pytest.raises(ValueError):
        analyze_iq_window(np.ones(32, dtype=np.complex64), **kwargs)


def test_analyze_iq_window_rejects_invalid_iq():
    with pytest.raises(ValueError, match="samples"):
        analyze_iq_window(
            np.array([1 + 1j, np.nan + 0j]),
            center_frequency_hz=915e6,
            sample_rate=1e6,
            noise_power=1e-4,
        )


def test_parse_scan_frequencies_supports_single_and_multi_frequency_plans():
    assert parse_scan_frequencies("", 915) == (915e6,)
    assert parse_scan_frequencies("915, 920,925.5", 2450) == (915e6, 920e6, 925.5e6)


@pytest.mark.parametrize("text", ["0", "-915", "915,915", "915,not-a-number", "nan", "inf"])
def test_parse_scan_frequencies_rejects_invalid_allow_lists(text):
    with pytest.raises(ValueError):
        parse_scan_frequencies(text, 2450)
