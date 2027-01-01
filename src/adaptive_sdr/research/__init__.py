"""Research validation and experiment-evidence utilities."""

from .benchmark import BenchmarkDataset, compare_benchmark_datasets

from .validation import (
    ExperimentRecord,
    InMemoryDuplexLink,
    MetricComparison,
    StressReport,
    analyze_samples,
    compare_metrics,
    run_cognitive_software_check,
    run_mimo_software_check,
    run_stress_test,
    validate_bidirectional_payloads,
    validate_media_roundtrip,
    write_experiment_record,
)

__all__ = [
    "BenchmarkDataset",
    "compare_benchmark_datasets",
    "ExperimentRecord",
    "InMemoryDuplexLink",
    "MetricComparison",
    "StressReport",
    "analyze_samples",
    "compare_metrics",
    "run_cognitive_software_check",
    "run_mimo_software_check",
    "run_stress_test",
    "validate_bidirectional_payloads",
    "validate_media_roundtrip",
    "write_experiment_record",
]
