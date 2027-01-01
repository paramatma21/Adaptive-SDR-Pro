import numpy as np
import pytest

from adaptive_sdr.spectrum import SpectrumScanService


def test_multi_frequency_scan_publishes_dashboard_and_waterfall():
    calls = []
    rng = np.random.default_rng(7)

    def capture(frequency):
        calls.append(frequency)
        return (rng.normal(size=64) + 1j * rng.normal(size=64)) / np.sqrt(2)

    service = SpectrumScanService(
        (915e6, 920e6, 925e6), sample_rate_hz=1e6,
        noise_power=1.0, capture=capture, waterfall_depth=2, fft_size=32,
    )
    snapshot = service.scan_once()

    assert calls == [915e6, 920e6, 925e6]
    assert snapshot.waterfall_frequencies_hz == (915e6, 920e6, 925e6)
    assert len(snapshot.rows) == 3
    assert all(len(row.power_db) == 32 for row in snapshot.rows)
    assert len(service.monitor.snapshot().channels) == 3


def test_waterfall_history_is_bounded_and_channel_selection_is_advisory():
    rng = np.random.default_rng(8)
    service = SpectrumScanService(
        (915e6, 920e6), sample_rate_hz=1e6, noise_power=1.0,
        capture=lambda _: (rng.normal(size=64) + 1j * rng.normal(size=64)) / np.sqrt(2),
        waterfall_depth=3, fft_size=32,
    )
    service.scan_once()
    service.scan_once()
    snapshot = service.snapshot()

    assert len(snapshot.rows) == 4
    selected = service.select_channel()
    assert selected in (None, 915e6, 920e6)
    assert service.snapshot().selected_frequency_hz == selected


@pytest.mark.parametrize("frequencies", [(), (0,), (-1,), (915e6, 915e6)])
def test_invalid_frequency_plan_is_rejected(frequencies):
    with pytest.raises(ValueError):
        SpectrumScanService(
            frequencies, sample_rate_hz=1e6, noise_power=1.0,
            capture=lambda _: np.ones(64, dtype=np.complex64), fft_size=32,
        )


def test_invalid_capture_window_is_rejected():
    service = SpectrumScanService(
        (915e6,), sample_rate_hz=1e6, noise_power=1.0,
        capture=lambda _: np.ones(4, dtype=np.complex64), fft_size=32,
    )
    with pytest.raises(ValueError, match="capture"):
        service.scan_once()


def test_failed_partial_sweep_does_not_replace_latest_complete_decision_data():
    rng = np.random.default_rng(21)
    state = {"fail": False, "calls": 0}

    def capture(frequency):
        state["calls"] += 1
        if state["fail"] and frequency == 920e6:
            raise RuntimeError("simulated tune failure")
        return (rng.normal(size=128) + 1j * rng.normal(size=128)) / np.sqrt(2)

    service = SpectrumScanService(
        (915e6, 920e6), sample_rate_hz=1e6, noise_power=1.0,
        capture=capture, fft_size=32,
    )
    service.scan_once()
    before = service.available_channels()
    state["fail"] = True

    with pytest.raises(RuntimeError, match="simulated tune failure"):
        service.scan_once()

    assert service.available_channels() == before
