"""Phase 17 research validation harness tests; all scenarios are software-only."""
import json

import pytest

from adaptive_sdr.research.validation import (
    ExperimentRecord,
    InMemoryDuplexLink,
    analyze_samples,
    compare_metrics,
    run_mimo_software_check,
    run_adaptive_baseline_comparison,
    run_stress_test,
    validate_bidirectional_payloads,
    validate_media_roundtrip,
    write_experiment_record,
)


def test_duplex_validation_verifies_both_directions_and_payload_hashes():
    result = validate_bidirectional_payloads([b"control", b"audio-frame", b"video-frame"])
    assert result["status"] == "PASS"
    assert result["scope"] == "software_simulation"
    assert result["verified"] == {"A_to_B": 3, "B_to_A": 3}
    assert result["total_verified"] == 6
    assert result["sha256_verified"] is True
    assert result["pending_packets"] == 0
    assert result["dropped_packets"] == 0


def test_duplex_link_applies_bounded_backpressure():
    link = InMemoryDuplexLink(capacity=1)
    assert link.send("A", 0, b"first")
    assert not link.send("A", 1, b"second")
    assert link.dropped["A"] == 1
    assert link.receive("B") == ("A", 0, b"first")


@pytest.mark.parametrize("endpoint", ["C", "", None])
def test_duplex_link_rejects_unknown_endpoint(endpoint):
    link = InMemoryDuplexLink()
    with pytest.raises(ValueError, match="endpoint"):
        link.send(endpoint, 0, b"payload")


def test_duplex_validation_rejects_empty_or_invalid_payload_collection():
    with pytest.raises(ValueError, match="non-empty"):
        validate_bidirectional_payloads([])
    with pytest.raises(ValueError, match="non-empty"):
        validate_bidirectional_payloads([b"ok", b""])


def test_media_roundtrip_reports_exact_codec_reconstruction():
    result = validate_media_roundtrip(
        [b"pcm-a", b"pcm-b"],
        encode=lambda value: b"encoded:" + value,
        decode=lambda value: value.removeprefix(b"encoded:"),
    )
    assert result["status"] == "PASS"
    assert result["scope"] == "software_codec"
    assert result["exact_units"] == 2
    assert result["exact_delivery_ratio"] == 1.0


def test_media_roundtrip_exposes_lossy_or_incomplete_reconstruction():
    result = validate_media_roundtrip(
        [b"frame-a", b"frame-b"],
        encode=lambda value: value,
        decode=lambda value: value[:-1],
    )
    assert result["status"] == "FAIL"
    assert result["exact_units"] == 0


def test_mimo_software_check_estimates_channel_and_recovers_both_streams():
    result = run_mimo_software_check(seed=42, symbols=512)
    assert result["status"] == "PASS"
    assert result["scope"] == "software_simulation"
    assert result["channel_estimation_max_abs_error"] < 1e-12
    assert result["equalization_nmse"] < 1e-20
    assert result["rf_used"] is False
    assert result["calibration_performed"] is False


@pytest.mark.parametrize("symbols", [0, 1, -1])
def test_mimo_software_check_rejects_invalid_symbol_count(symbols):
    with pytest.raises(ValueError):
        run_mimo_software_check(symbols=symbols)


def test_stress_runner_reports_latency_cpu_memory_and_success():
    count = {"value": 0}

    def operation():
        count["value"] += 1

    report = run_stress_test(operation, iterations=25, warmup=3)
    assert report.iterations == 25
    assert report.successful_iterations == 25
    assert report.failed_iterations == 0
    assert report.wall_time_seconds > 0
    assert report.process_cpu_seconds >= 0
    assert report.p95_latency_ms >= report.p50_latency_ms
    assert report.throughput_per_second > 0
    assert report.tracemalloc_peak_bytes > 0
    assert count["value"] == 28


def test_stress_runner_counts_operation_failures_without_aborting():
    count = {"value": 0}

    def operation():
        count["value"] += 1
        if count["value"] % 2 == 0:
            raise RuntimeError("injected stress failure")

    report = run_stress_test(operation, iterations=6, warmup=1)
    assert report.iterations == 6
    assert report.failed_iterations == 3
    assert report.successful_iterations == 3


def test_sample_analysis_reports_distribution_and_percentiles():
    result = analyze_samples([1, 2, 3, 4, 100])
    assert result["count"] == 5
    assert result["median"] == 3
    assert result["p95"] == 100
    assert result["minimum"] == 1
    assert result["maximum"] == 100


@pytest.mark.parametrize("values", [[], [1, float("nan")], [float("inf")]])
def test_sample_analysis_rejects_empty_or_nonfinite_samples(values):
    with pytest.raises((ValueError, TypeError)):
        analyze_samples(values)


def test_metric_comparison_uses_explicit_direction_and_positive_improvement():
    result = compare_metrics(
        {"latency_ms": 10.0, "throughput": 100.0},
        {"latency_ms": 8.0, "throughput": 125.0},
        {"latency_ms": "lower", "throughput": "higher"},
    )
    by_name = {item.metric: item for item in result}
    assert by_name["latency_ms"].improvement_percent == pytest.approx(20.0)
    assert by_name["throughput"].improvement_percent == pytest.approx(25.0)


def test_metric_comparison_does_not_invent_percent_change_from_zero_baseline():
    result = compare_metrics({"errors": 0}, {"errors": 1}, {"errors": "lower"})
    assert result[0].delta_percent is None
    assert result[0].improvement_percent is None


def test_metric_comparison_rejects_unsupported_direction_and_unpaired_data():
    with pytest.raises(ValueError, match="direction"):
        compare_metrics({"x": 1}, {"x": 2}, {"x": "neutral"})
    with pytest.raises(ValueError, match="share"):
        compare_metrics({"x": 1}, {"y": 2}, {})


def test_experiment_record_is_jsonl_and_keeps_scope_explicit(tmp_path):
    record = ExperimentRecord.now(
        milestone="17.18",
        scenario="deterministic software loopback",
        scope="software_simulation",
        status="pass",
        metrics={"delivered": 10, "rf_used": False},
        notes="No hardware opened.",
    )
    target = write_experiment_record(tmp_path / "results" / "phase17.jsonl", record)
    parsed = json.loads(target.read_text(encoding="utf-8").strip())
    assert parsed["milestone"] == "17.18"
    assert parsed["scope"] == "software_simulation"
    assert parsed["metrics"]["rf_used"] is False


def test_experiment_record_rejects_hardware_result_with_nonfinite_metrics():
    with pytest.raises(ValueError, match="NaN or infinity"):
        ExperimentRecord(
            milestone="17.18", scenario="bad", scope="hardware_measurement",
            status="pass", metrics={"snr_db": float("nan")},
        )


def test_cognitive_software_check_covers_sensing_interference_and_fail_closed_policy():
    from adaptive_sdr.research.validation import run_cognitive_software_check

    result = run_cognitive_software_check(seed=7, samples=2048)
    assert result["status"] == "PASS"
    assert result["scope"] == "software_simulation"
    assert result["idle_channel_detected_occupied"] is False
    assert result["signal_channel_detected_occupied"] is True
    assert result["idle_interference_detected"] is False
    assert result["signal_interference_type"] == "narrowband"
    assert result["selected_available_frequency_hz"] == 915e6
    assert result["valid_primary_user_observation_allowed"] is True
    assert result["missing_primary_user_observation_blocked"] is True
    assert result["protected_band_blocked"] is True
    assert result["rf_used"] is False
    assert result["regulatory_clearance_established"] is False


def test_phase17_runner_reports_software_pass_and_hardware_pending():
    from scripts.phase17_research_validation import run_phase17_software_checks

    report = run_phase17_software_checks(iterations=5)
    assert report["overall_software_status"] == "PASS"
    assert report["hardware_used"] is False
    assert report["hardware_validation"] == "PENDING"
    assert report["checks"]["17.11"]["status"] == "PASS"
    assert report["checks"]["17.15"]["status"] == "PASS"
    assert report["checks"]["17.16"]["status"] == "PASS"
    assert report["checks"]["17.17"]["status"] == "PASS"
    assert report["checks"]["17.19"]["status"] == "PASS"
    assert report["checks"]["17.19"]["comparison_status"] == "matched_internal_software_comparison_complete"
    assert report["checks"]["17.19"]["evidence"]["same_workload_and_channel"] is True
    assert report["checks"]["17.19"]["external_sdr_comparison_status"].startswith("pending")
    assert report["checks"]["17.21"]["status"] == "PASS"



def test_matched_fixed_robust_and_adaptive_acm_comparison_uses_same_software_workload():
    from adaptive_sdr.mac.architecture import DeliveryPolicy
    from adaptive_sdr.mac.integrated_simulation import (
        SimulationConfig, SimulationMessage,
    )

    messages = (
        SimulationMessage(11, 1, 4, b"baseline-a-to-b", DeliveryPolicy.RELIABLE),
        SimulationMessage(22, 1, 4, b"baseline-b-to-a", DeliveryPolicy.RELIABLE),
    )
    report = run_adaptive_baseline_comparison(
        config=SimulationConfig(
            erase_first_reliable=(), erase_first_bitmap=(),
        ),
        messages=messages,
    )

    assert report["status"] == "PASS"
    assert report["scope"] == "software_simulation"
    assert report["same_workload_and_channel"] is True
    assert report["baseline"]["messages_exact"] == 2
    assert report["candidate_metrics"]["messages_exact"] == 2
    assert report["baseline"]["rf_used"] is False
    assert report["candidate_metrics"]["rf_used"] is False
    assert report["external_sdr_comparison_performed"] is False
    assert len(report["comparison"]) == 3
