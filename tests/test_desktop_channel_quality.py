from dataclasses import replace

import pytest

from adaptive_sdr.desktop.services.channel_quality import ChannelQualityDashboardService
from adaptive_sdr.mac.channel_feedback import (
    ChannelFeedbackSnapshot, ChannelQualityReport, QualityMeasurement, ReceivedQuality,
)


def feedback(sequence=1, measured_ns=1_000_000_000, *, snr_cdb=1800, sinr_cdb=1500,
             evm_cdb=-2000, cfo_hz=125):
    report = ChannelQualityReport(
        b"0123456789abcdef", sequence, measured_ns, 77, sequence,
        QualityMeasurement(sinr_cdb, evm_cdb, cfo_hz, snr_cdb),
    )
    received = ReceivedQuality(report, measured_ns + 100_000)
    return ChannelFeedbackSnapshot(
        True, False, received, 1, 0, 1, 1, 0, 0, 0, 0, 0
    )


def test_accepts_fresh_feedback_and_exposes_measured_metrics():
    service = ChannelQualityDashboardService()
    assert service.update(feedback(), 1_010_000_000)
    snapshot = service.snapshot(1_010_000_000)
    assert snapshot.connected_feedback and snapshot.fresh
    assert snapshot.latest.sinr_db == 15.0
    assert snapshot.latest.snr_db == 18.0
    assert snapshot.latest.training_evm_db == -20.0
    assert snapshot.latest.training_evm_rms == pytest.approx(0.1)
    assert snapshot.latest.cfo_hz == 125
    assert snapshot.accepted_reports == 1


def test_ignores_duplicate_feedback_snapshot():
    service = ChannelQualityDashboardService()
    item = feedback()
    assert service.update(item, 1_010_000_000)
    assert not service.update(item, 1_010_000_000)
    assert service.snapshot(1_010_000_000).sample_count == 1


def test_rejects_stale_feedback_and_counts_it():
    service = ChannelQualityDashboardService(max_age_ns=10)
    assert not service.update(feedback(), 1_000_000_011)
    assert service.snapshot(1_000_000_011).rejected_stale == 1


def test_snapshot_marks_existing_data_stale():
    service = ChannelQualityDashboardService(max_age_ns=10)
    assert service.update(feedback(), 1_000_000_005)
    snapshot = service.snapshot(1_000_000_011)
    assert snapshot.connected_feedback and not snapshot.fresh
    assert snapshot.latest is None


def test_aggregates_bounded_recent_window():
    service = ChannelQualityDashboardService(window_size=2)
    assert service.update(feedback(1, 1_000_000_000), 1_010_000_000)
    assert service.update(feedback(2, 1_020_000_000, sinr_cdb=1000, snr_cdb=1200,
                                   evm_cdb=-1000, cfo_hz=225), 1_030_000_000)
    assert service.update(feedback(3, 1_040_000_000, sinr_cdb=2000, snr_cdb=2200,
                                   evm_cdb=-3000, cfo_hz=325), 1_050_000_000)
    snapshot = service.snapshot(1_050_000_000)
    assert snapshot.sample_count == 2
    assert snapshot.mean_sinr_db == pytest.approx(15.0)
    assert snapshot.minimum_sinr_db == 10.0
    assert snapshot.mean_snr_db == pytest.approx(17.0)
    assert snapshot.mean_cfo_hz == pytest.approx(275.0)


def test_missing_feedback_is_not_reported_as_connected():
    service = ChannelQualityDashboardService()
    empty = ChannelFeedbackSnapshot(True, False, None, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    assert not service.update(empty, 1)
    assert not service.snapshot(1).connected_feedback


def test_rejects_future_measurement_and_invalid_inputs():
    service = ChannelQualityDashboardService()
    with pytest.raises(ValueError, match="future"):
        service.update(feedback(measured_ns=2_000_000_000), 1_000_000_000)
    with pytest.raises(ValueError):
        service.snapshot(-1)
    with pytest.raises(ValueError):
        ChannelQualityDashboardService(window_size=0)


def test_close_is_idempotent_and_blocks_updates():
    service = ChannelQualityDashboardService()
    service.close()
    service.close()
    assert service.closed
    with pytest.raises(RuntimeError, match="closed"):
        service.update(feedback(), 1_010_000_000)
