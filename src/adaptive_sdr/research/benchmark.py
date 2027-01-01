"""Provenance-preserving comparison of externally measured SDR benchmarks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Mapping
from urllib.parse import urlparse

from .validation import compare_metrics


@dataclass(frozen=True, slots=True)
class BenchmarkDataset:
    system: str
    source_url: str
    scenario: str
    hardware: str
    software_version: str
    measured_utc: str
    metrics: Mapping[str, float]
    units: Mapping[str, str]
    directions: Mapping[str, str]
    scope: str = "hardware_measurement"

    def __post_init__(self):
        for field in ("system", "source_url", "scenario", "hardware", "software_version", "measured_utc"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        parsed = urlparse(self.source_url)
        if parsed.scheme not in ("https", "http") or not parsed.netloc:
            raise ValueError("source_url must be an absolute HTTP(S) URL")
        try:
            datetime.fromisoformat(self.measured_utc.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("measured_utc must be an ISO-8601 timestamp") from exc
        if self.scope not in ("hardware_measurement", "software_benchmark", "published_measurement"):
            raise ValueError("unsupported benchmark scope")
        if not isinstance(self.metrics, Mapping) or not self.metrics:
            raise ValueError("metrics must be a non-empty mapping")
        if set(self.metrics) != set(self.units) or set(self.metrics) != set(self.directions):
            raise ValueError("each metric requires exactly one unit and direction")
        for name, value in self.metrics.items():
            if not isinstance(name, str) or not name:
                raise ValueError("metric names must be non-empty")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"metric {name} must be finite numeric data")
            if not isinstance(self.units[name], str) or not self.units[name]:
                raise ValueError(f"metric {name} requires a unit")
            if self.directions[name] not in ("higher", "lower"):
                raise ValueError(f"metric {name} direction must be higher or lower")


def compare_benchmark_datasets(candidate: BenchmarkDataset, baseline: BenchmarkDataset) -> dict:
    """Compare only matched scenarios and same-unit metrics, preserving provenance."""
    if not isinstance(candidate, BenchmarkDataset) or not isinstance(baseline, BenchmarkDataset):
        raise TypeError("candidate and baseline must be BenchmarkDataset instances")
    if candidate.scenario != baseline.scenario:
        raise ValueError("benchmark scenarios differ; comparison would not be like-for-like")
    common = set(candidate.metrics) & set(baseline.metrics)
    if not common:
        raise ValueError("benchmark datasets share no metrics")
    for metric in common:
        if candidate.units[metric] != baseline.units[metric]:
            raise ValueError(f"unit mismatch for {metric}: {baseline.units[metric]} vs {candidate.units[metric]}")
        if candidate.directions[metric] != baseline.directions[metric]:
            raise ValueError(f"direction mismatch for {metric}")
    comparisons = compare_metrics(
        {key: baseline.metrics[key] for key in common},
        {key: candidate.metrics[key] for key in common},
        {key: candidate.directions[key] for key in common},
    )
    return {
        "status": "COMPARISON_READY",
        "scenario": candidate.scenario,
        "candidate": {
            "system": candidate.system, "source_url": candidate.source_url,
            "hardware": candidate.hardware, "software_version": candidate.software_version,
            "measured_utc": candidate.measured_utc, "scope": candidate.scope,
        },
        "baseline": {
            "system": baseline.system, "source_url": baseline.source_url,
            "hardware": baseline.hardware, "software_version": baseline.software_version,
            "measured_utc": baseline.measured_utc, "scope": baseline.scope,
        },
        "metrics": [
            {
                "metric": item.metric, "unit": candidate.units[item.metric],
                "baseline": item.baseline, "candidate": item.candidate,
                "delta_percent": item.delta_percent,
                "improvement_percent": item.improvement_percent,
                "direction": item.direction,
            }
            for item in comparisons
        ],
        "limitations": [
            "A matching scenario label does not prove identical experimental conditions.",
            "Hardware, antenna, bandwidth, sample rate, distance, channel and measurement method must be reviewed before publication.",
            "The source URLs are provenance metadata and do not independently validate the reported values.",
        ],
    }
