import pytest

from adaptive_sdr.research.benchmark import BenchmarkDataset, compare_benchmark_datasets


def _dataset(system, url, *, throughput=10.0, latency=5.0, units=None):
    return BenchmarkDataset(
        system=system,
        source_url=url,
        scenario="OFDM point-to-point 1 MHz channel",
        hardware="same-class SDR hardware",
        software_version="1.0",
        measured_utc="2027-01-01T12:00:00Z",
        metrics={"throughput": throughput, "latency": latency},
        units=units or {"throughput": "Mbit/s", "latency": "ms"},
        directions={"throughput": "higher", "latency": "lower"},
    )


def test_benchmark_comparison_preserves_sources_units_and_directions():
    baseline = _dataset("Reference SDR", "https://example.org/reference", throughput=8, latency=7)
    candidate = _dataset("Adaptive SDR", "https://example.org/candidate", throughput=10, latency=5)

    report = compare_benchmark_datasets(candidate, baseline)

    assert report["status"] == "COMPARISON_READY"
    assert report["candidate"]["source_url"] == "https://example.org/candidate"
    assert {row["metric"]: row["improvement_percent"] for row in report["metrics"]} == {
        "latency": pytest.approx(28.5714285714),
        "throughput": pytest.approx(25.0),
    }


def test_benchmark_comparison_rejects_scenario_and_unit_mismatches():
    baseline = _dataset("Reference SDR", "https://example.org/reference")
    candidate = _dataset("Adaptive SDR", "https://example.org/candidate", units={
        "throughput": "Mbit/s", "latency": "seconds"
    })
    with pytest.raises(ValueError, match="unit mismatch"):
        compare_benchmark_datasets(candidate, baseline)

    different = BenchmarkDataset(
        system="Adaptive SDR", source_url="https://example.org/candidate",
        scenario="different channel", hardware="same-class SDR hardware",
        software_version="1.0", measured_utc="2027-01-01T12:00:00Z",
        metrics={"throughput": 10.0, "latency": 5.0},
        units={"throughput": "Mbit/s", "latency": "ms"},
        directions={"throughput": "higher", "latency": "lower"},
    )
    with pytest.raises(ValueError, match="scenarios differ"):
        compare_benchmark_datasets(different, baseline)


def test_benchmark_dataset_requires_traceable_source_and_metric_metadata():
    with pytest.raises(ValueError, match="source_url"):
        _dataset("Reference SDR", "not-a-url")
