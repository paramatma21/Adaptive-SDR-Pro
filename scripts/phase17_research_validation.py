"""Run the Phase 17 software-only research validation scenarios.

From the repository root:
    python scripts/phase17_research_validation.py
    python scripts/phase17_research_validation.py --iterations 500 --output reports/phase17.json --records reports/experiments.jsonl

No UHD devices, RF streams, cameras, microphones or speakers are opened.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

from adaptive_sdr.research.validation import (
    ExperimentRecord,
    analyze_samples,
    run_cognitive_software_check,
    run_mimo_software_check,
    run_stress_test,
    run_adaptive_baseline_comparison,
    validate_bidirectional_payloads,
    write_experiment_record,
)


def run_phase17_software_checks(*, iterations=100):
    payloads = (
        b"phase17-control-test",
        b"synthetic-opus-pcm-frame",
        b"synthetic-h264-access-unit",
        bytes(range(256)),
    )
    duplex = validate_bidirectional_payloads(payloads)
    mimo = run_mimo_software_check()
    cognitive = run_cognitive_software_check()
    adaptive_comparison = run_adaptive_baseline_comparison()

    stress = run_stress_test(
        lambda: validate_bidirectional_payloads(payloads),
        iterations=iterations,
        warmup=min(5, iterations),
    )
    latency_summary = analyze_samples([
        stress.mean_latency_ms,
        stress.p50_latency_ms,
        stress.p95_latency_ms,
        stress.max_latency_ms,
    ])

    checks = {
        "17.11": {
            "implementation": "software_duplex_loopback_and_sha256_integrity",
            "status": duplex["status"],
            "evidence": duplex,
            "hardware_status": "pending_no_usrp",
        },
        "17.12": {
            "implementation": "existing_audio_service_and_codec_adapters",
            "status": "implemented",
            "test_command": "python -m pytest -q tests/test_desktop_audio.py tests/test_phase17_multimedia_quality.py",
            "hardware_status": "pending_no_audio_hardware_and_no_usrp",
        },
        "17.13": {
            "implementation": "existing_video_service_h264_and_playout_adapters",
            "status": "implemented",
            "test_command": "python -m pytest -q tests/test_desktop_video.py tests/test_video_playout.py tests/test_phase17_multimedia_quality.py",
            "hardware_status": "pending_no_camera_display_or_usrp_validation",
        },
        "17.14": {
            "implementation": "existing_receiver_feedback_gated_ai_modulation_runtime",
            "status": "implemented",
            "test_command": "python -m pytest -q tests/test_advanced_controller.py tests/test_controller_runtime.py tests/test_phase17_ai_inference.py",
            "hardware_status": "pending_no_rf_feedback",
        },
        "17.15": {
            "implementation": "2x2_mimo_channel_estimation_and_equalization",
            "status": mimo["status"],
            "evidence": mimo,
            "hardware_status": "pending_no_rf_sync_or_calibration",
        },
        "17.16": {
            "implementation": "cognitive_sensing_channel_selection_and_primary_user_policy",
            "status": cognitive["status"],
            "evidence": cognitive,
            "hardware_status": "pending_no_rf_spectrum_measurements",
        },
        "17.17": {
            "implementation": "bounded_stress_runner_with_latency_cpu_memory_and_failure_metrics",
            "status": "PASS" if stress.failed_iterations == 0 else "FAIL",
            "evidence": asdict(stress),
            "hardware_status": "pending_no_rf_stress",
        },
        "17.18": {
            "implementation": "timestamped_jsonl_experiment_recording",
            "status": "implemented",
            "scope": "software_simulation_or_software_codec_or_explicit_hardware_measurement",
        },
        "17.19": {
            "implementation": "matched_fixed_robust_vs_adaptive_acm_mac_phy_software_benchmark",
            "status": adaptive_comparison["status"],
            "comparison_status": "matched_internal_software_comparison_complete",
            "evidence": adaptive_comparison,
            "external_sdr_comparison_status": "pending_comparable_published_or_hardware_measurements",
        },
        "17.20": {
            "implementation": "distribution_statistics_and_percentile_analysis",
            "status": "PASS",
            "evidence": latency_summary,
        },
        "17.21": {
            "implementation": "final_phase17_software_audit_and_hardware_boundary",
            "status": "PASS" if all(
                item.get("status") in ("PASS", "implemented")
                for item in ({"status": duplex["status"]}, {"status": mimo["status"]},
                             {"status": cognitive["status"]},
                             {"status": "PASS" if stress.failed_iterations == 0 else "FAIL"})
            ) else "FAIL",
            "hardware_status": "pending_physical_usrp_validation",
        },
    }
    return {
        "report": "Phase 17 software-side validation",
        "scope": "software-only; no RF or physical media hardware",
        "hardware_used": False,
        "media_capture_devices_opened": False,
        "checks": checks,
        "overall_software_status": "PASS" if all(
            item.get("status") in ("PASS", "implemented") for item in checks.values()
        ) else "FAIL",
        "hardware_validation": "PENDING",
        "limitations": [
            "Bidirectional exchange uses an in-memory software link, not two radios.",
            "Audio and video entries refer to existing software services/codecs; hardware I/O is not tested here.",
            "AI modulation remains gated by actual receiver feedback; this runner does not synthesize or authorize RF feedback.",
            "MIMO validation is deterministic baseband simulation without clock synchronization or RF calibration.",
            "Cognitive-radio validation uses synthetic IQ and does not establish regulatory clearance or live spectrum occupancy.",
            "The matched in-repository robust-vs-adaptive ACM comparison is software simulation; comparisons with external SDR platforms still require genuinely comparable sourced measurements.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--records", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.iterations <= 100_000:
        parser.error("--iterations must be in [1, 100000]")

    report = run_phase17_software_checks(iterations=args.iterations)
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.records:
        for milestone, result in report["checks"].items():
            status = result.get("status", "pending")
            record = ExperimentRecord.now(
                milestone=milestone,
                scenario=result["implementation"],
                scope="software_simulation",
                status="pass" if status in ("PASS", "implemented") else "pending",
                metrics={
                    "implementation_status": status,
                    "hardware_status": result.get("hardware_status", "not_applicable"),
                },
                notes="Generated by phase17_research_validation.py; not RF evidence.",
            )
            write_experiment_record(args.records, record)
    print(rendered)
    return 0 if report["overall_software_status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
