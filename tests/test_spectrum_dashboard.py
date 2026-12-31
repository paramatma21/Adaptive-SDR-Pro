import pytest

from adaptive_sdr.spectrum.dashboard import SpectrumMonitor


def test_monitor_publishes_sorted_live_snapshot_and_counts():
    monitor = SpectrumMonitor()
    monitor.update(920e6, occupied=True, interference_type="broadband",
                   snr_db=12.0, timestamp_s=2.0)
    snapshot = monitor.update(915e6, occupied=False, interference_type="none",
                              snr_db=-2.0, timestamp_s=3.0)
    assert [item.frequency_hz for item in snapshot.channels] == [915e6, 920e6]
    assert snapshot.occupied_count == 1
    assert snapshot.available_count == 1
    assert snapshot.interference_count == 1
    assert snapshot.updated_at_s == 3.0


def test_monitor_rejects_stale_updates_and_invalid_interference_type():
    monitor = SpectrumMonitor()
    monitor.update(915e6, occupied=False, interference_type="none",
                   snr_db=0.0, timestamp_s=3.0)
    with pytest.raises(ValueError, match="stale"):
        monitor.update(915e6, occupied=True, interference_type="none",
                       snr_db=1.0, timestamp_s=2.0)
    with pytest.raises(ValueError, match="interference_type"):
        monitor.update(920e6, occupied=False, interference_type="unknown",
                       snr_db=0.0, timestamp_s=4.0)


def test_empty_monitor_has_empty_snapshot():
    snapshot = SpectrumMonitor().snapshot()
    assert snapshot.channels == ()
    assert snapshot.updated_at_s is None
