"""Phase 17.9 regression tests for objective multimedia quality metrics."""

import math

import pytest

from adaptive_sdr.multimedia.opus_codec import _signal_quality_metrics


def test_audio_quality_metrics_report_perfect_reconstruction():
    samples = (0, 1000, -1000, 500, -500)
    result = _signal_quality_metrics(samples, samples)
    assert result["aligned_signal_correlation"] == pytest.approx(1.0)
    assert result["signal_to_noise_ratio_db"] == float("inf")
    assert result["mean_squared_error"] == 0.0
    assert result["peak_absolute_error"] == 0


def test_audio_quality_metrics_measure_distortion_and_peak_error():
    reference = (1000, -1000, 500, -500)
    decoded = (900, -900, 450, -450)
    result = _signal_quality_metrics(reference, decoded)
    assert result["aligned_signal_correlation"] == pytest.approx(1.0)
    assert result["signal_to_noise_ratio_db"] == pytest.approx(20.0 * math.log10(10.0))
    assert result["mean_squared_error"] == pytest.approx(6250.0)
    assert result["peak_absolute_error"] == 100


@pytest.mark.parametrize(
    "reference,decoded",
    [
        ((), ()),
        ((1, 2), (1,)),
    ],
)
def test_audio_quality_metrics_reject_empty_or_misaligned_signals(reference, decoded):
    with pytest.raises(ValueError):
        _signal_quality_metrics(reference, decoded)
