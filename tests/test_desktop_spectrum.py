import pytest

from adaptive_sdr.desktop.services.spectrum import SpectrumDashboardService
from adaptive_sdr.spectrum import SpectrumMonitor


def test_service_publishes_channel_observations_and_dashboard_counts():
    service = SpectrumDashboardService()
    first = service.update_channel(
        2.45e9, occupied=True, interference_type="narrowband",
        snr_db=18.5, timestamp_s=1.0,
    )
    latest = service.update_channel(
        2.46e9, occupied=False, interference_type="none",
        snr_db=4.0, timestamp_s=2.0,
    )
    assert len(first.channels) == 1
    assert [item.frequency_hz for item in latest.channels] == [2.45e9, 2.46e9]
    assert latest.occupied_count == 1
    assert latest.available_count == 1
    assert latest.interference_count == 1
    assert latest.updated_at_s == 2.0


def test_service_reuses_existing_spectrum_monitor():
    monitor = SpectrumMonitor()
    service = SpectrumDashboardService(monitor)
    service.update_channel(
        915e6, occupied=False, interference_type="none",
        snr_db=2.0, timestamp_s=5.0,
    )
    assert monitor.snapshot() == service.snapshot()


def test_snapshot_is_available_before_any_observations():
    assert SpectrumDashboardService().snapshot().channels == ()


def test_invalid_channel_observation_is_rejected_by_existing_monitor():
    service = SpectrumDashboardService()
    with pytest.raises(ValueError, match="interference_type"):
        service.update_channel(
            915e6, occupied=False, interference_type="unknown",
            snr_db=0.0, timestamp_s=1.0,
        )


def test_stale_observation_is_rejected():
    service = SpectrumDashboardService()
    service.update_channel(
        915e6, occupied=False, interference_type="none",
        snr_db=0.0, timestamp_s=2.0,
    )
    with pytest.raises(ValueError, match="stale"):
        service.update_channel(
            915e6, occupied=True, interference_type="none",
            snr_db=1.0, timestamp_s=1.0,
        )


def test_close_stops_updates_but_preserves_last_snapshot():
    service = SpectrumDashboardService()
    service.update_channel(
        915e6, occupied=True, interference_type="broadband",
        snr_db=9.0, timestamp_s=1.0,
    )
    service.close()
    assert service.closed
    assert len(service.snapshot().channels) == 1
    with pytest.raises(RuntimeError, match="closed"):
        service.update_channel(
            920e6, occupied=False, interference_type="none",
            snr_db=0.0, timestamp_s=2.0,
        )


def test_constructor_rejects_wrong_monitor_type():
    with pytest.raises(ValueError, match="SpectrumMonitor"):
        SpectrumDashboardService(object())
