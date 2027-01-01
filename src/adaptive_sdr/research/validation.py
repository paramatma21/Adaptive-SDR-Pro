"""Software-side research validation, stress testing and experiment evidence.

All built-in link checks are deterministic software loopback tests. They do
not open UHD devices, media capture devices, or claim RF performance.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
from threading import Lock
import time
import tracemalloc
from typing import Callable, Mapping, Sequence


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive_int(value, name: str, maximum: int = 10_000_000) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    return value


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """One explicit experiment result with its validation scope attached."""

    milestone: str
    scenario: str
    scope: str
    status: str
    metrics: Mapping[str, int | float | str | bool | None]
    notes: str = ""
    created_utc: str = ""

    def __post_init__(self) -> None:
        for name in ("milestone", "scenario", "scope", "status"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.scope not in ("software_simulation", "software_codec", "hardware_measurement"):
            raise ValueError("unsupported experiment scope")
        if self.status not in ("pass", "fail", "pending"):
            raise ValueError("status must be pass, fail, or pending")
        if not isinstance(self.metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        for key, value in self.metrics.items():
            if not isinstance(key, str) or not key:
                raise ValueError("metric names must be non-empty strings")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("experiment metrics must not contain NaN or infinity")
            if value is not None and not isinstance(value, (int, float, str, bool)):
                raise TypeError("metric values must be JSON scalar values")
        if not isinstance(self.notes, str):
            raise TypeError("notes must be a string")
        if self.created_utc:
            if not isinstance(self.created_utc, str):
                raise TypeError("created_utc must be a string")
            datetime.fromisoformat(self.created_utc.replace("Z", "+00:00"))

    @classmethod
    def now(cls, *, milestone: str, scenario: str, scope: str, status: str,
            metrics: Mapping[str, int | float | str | bool | None],
            notes: str = "") -> "ExperimentRecord":
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        return cls(milestone, scenario, scope, status, dict(metrics), notes, timestamp)


_RECORD_LOCK = Lock()


def write_experiment_record(path: str | Path, record: ExperimentRecord) -> Path:
    """Append one validated JSONL record; creates the parent directory."""
    if not isinstance(record, ExperimentRecord):
        raise TypeError("record must be an ExperimentRecord")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(record), sort_keys=True, separators=(",", ":"), allow_nan=False)
    with _RECORD_LOCK:
        with destination.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(payload + "\n")
            stream.flush()
    return destination


class InMemoryDuplexLink:
    """Bounded two-way payload exchange for software-only integration tests."""

    def __init__(self, capacity: int = 256) -> None:
        self.capacity = _positive_int(capacity, "capacity")
        self._queues = {"A": deque(), "B": deque()}
        self._lock = Lock()
        self.sent = {"A": 0, "B": 0}
        self.received = {"A": 0, "B": 0}
        self.dropped = {"A": 0, "B": 0}

    @staticmethod
    def _endpoint(endpoint: str) -> str:
        if endpoint not in ("A", "B"):
            raise ValueError("endpoint must be A or B")
        return endpoint

    def send(self, source: str, sequence: int, payload: bytes) -> bool:
        source = self._endpoint(source)
        if type(sequence) is not int or sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("payload must be non-empty bytes")
        destination = "B" if source == "A" else "A"
        with self._lock:
            queue = self._queues[destination]
            if len(queue) >= self.capacity:
                self.dropped[source] += 1
                return False
            queue.append((source, sequence, payload))
            self.sent[source] += 1
            return True

    def receive(self, destination: str):
        destination = self._endpoint(destination)
        with self._lock:
            queue = self._queues[destination]
            if not queue:
                return None
            self.received["B" if destination == "A" else "A"] += 1
            return queue.popleft()

    def pending(self) -> int:
        with self._lock:
            return len(self._queues["A"]) + len(self._queues["B"])


def validate_bidirectional_payloads(payloads: Sequence[bytes]) -> dict:
    """Exchange identical test payloads A→B and B→A and verify SHA-256."""
    if isinstance(payloads, (bytes, bytearray, str)) or not isinstance(payloads, Sequence):
        raise TypeError("payloads must be a sequence of byte payloads")
    if not payloads or any(not isinstance(item, bytes) or not item for item in payloads):
        raise ValueError("payloads must contain non-empty byte strings")
    link = InMemoryDuplexLink(capacity=len(payloads))
    sent_digests = {}
    for source in ("A", "B"):
        for sequence, payload in enumerate(payloads):
            if not link.send(source, sequence, payload):
                raise RuntimeError("software loopback queue unexpectedly overflowed")
            sent_digests[(source, sequence)] = hashlib.sha256(payload).hexdigest()

    verified = {"A_to_B": 0, "B_to_A": 0}
    for destination in ("B", "A"):
        source = "A" if destination == "B" else "B"
        for sequence, expected in enumerate(payloads):
            item = link.receive(destination)
            if item is None:
                raise RuntimeError("software loopback payload missing")
            actual_source, actual_sequence, received = item
            if actual_source != source or actual_sequence != sequence:
                raise RuntimeError("software loopback ordering or endpoint mismatch")
            digest = hashlib.sha256(received).hexdigest()
            if digest != sent_digests[(source, sequence)]:
                raise RuntimeError("software loopback SHA-256 mismatch")
            verified[source + "_to_" + destination] += 1
    return {
        "status": "PASS",
        "scope": "software_simulation",
        "payloads_per_direction": len(payloads),
        "verified": verified,
        "total_verified": sum(verified.values()),
        "pending_packets": link.pending(),
        "dropped_packets": sum(link.dropped.values()),
        "sha256_verified": True,
    }


def validate_media_roundtrip(payloads: Sequence[bytes], encode: Callable,
                             decode: Callable) -> dict:
    """Exercise supplied codec adapters and report exact payload reconstruction."""
    if not callable(encode) or not callable(decode):
        raise TypeError("encode and decode must be callable")
    if isinstance(payloads, (bytes, bytearray, str)) or not isinstance(payloads, Sequence):
        raise TypeError("payloads must be a sequence of byte payloads")
    if not payloads or any(not isinstance(item, bytes) or not item for item in payloads):
        raise ValueError("payloads must contain non-empty byte strings")
    encoded_bytes = decoded_bytes = 0
    exact = 0
    for payload in payloads:
        encoded = encode(payload)
        if not isinstance(encoded, bytes) or not encoded:
            raise RuntimeError("encoder must return non-empty bytes")
        decoded = decode(encoded)
        if not isinstance(decoded, bytes):
            raise RuntimeError("decoder must return bytes")
        encoded_bytes += len(encoded)
        decoded_bytes += len(decoded)
        exact += int(decoded == payload)
    return {
        "status": "PASS" if exact == len(payloads) else "FAIL",
        "scope": "software_codec",
        "units": len(payloads),
        "exact_units": exact,
        "exact_delivery_ratio": exact / len(payloads),
        "encoded_bytes": encoded_bytes,
        "decoded_bytes": decoded_bytes,
    }


def run_mimo_software_check(*, seed: int = 17015, symbols: int = 2048) -> dict:
    """Estimate/equalize a deterministic 2x2 baseband channel; no RF is used."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    symbols = _positive_int(symbols, "symbols")
    if symbols < 4:
        raise ValueError("at least four symbols are required")
    import numpy as np
    from adaptive_sdr.phy.mimo import estimate_channel_ls, spatial_multiplex, equalize_zf

    rng = np.random.default_rng(seed)
    pilots = (rng.standard_normal((2, symbols)) +
              1j * rng.standard_normal((2, symbols))) / math.sqrt(2.0)
    channel = np.array([[0.9 + 0.1j, 0.2 - 0.15j],
                        [-0.1 + 0.25j, 0.8 - 0.2j]], dtype=np.complex128)
    received = spatial_multiplex(pilots, channel)
    estimated = estimate_channel_ls(pilots, received)
    recovered = equalize_zf(received, estimated)
    error = recovered - pilots
    nmse = float(np.sum(np.abs(error) ** 2) /
                 max(float(np.sum(np.abs(pilots) ** 2)), np.finfo(float).tiny))
    return {
        "status": "PASS" if nmse < 1e-20 else "FAIL",
        "scope": "software_simulation",
        "symbols_per_stream": symbols,
        "channel_estimation_max_abs_error": float(np.max(np.abs(estimated - channel))),
        "equalization_nmse": nmse,
        "rf_used": False,
        "calibration_performed": False,
    }


@dataclass(frozen=True, slots=True)
class StressReport:
    iterations: int
    successful_iterations: int
    failed_iterations: int
    wall_time_seconds: float
    process_cpu_seconds: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    throughput_per_second: float
    tracemalloc_peak_bytes: int


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return float(ordered[index])


def run_stress_test(operation: Callable[[], object], *, iterations: int = 1000,
                    warmup: int = 10) -> StressReport:
    """Run a bounded software stress workload and capture latency/CPU/memory."""
    if not callable(operation):
        raise TypeError("operation must be callable")
    iterations = _positive_int(iterations, "iterations")
    if type(warmup) is not int or not 0 <= warmup <= 100_000:
        raise ValueError("warmup must be an integer in [0, 100000]")
    for _ in range(warmup):
        operation()
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc is already active")
    latencies = []
    failures = 0
    tracemalloc.start()
    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    try:
        for _ in range(iterations):
            started = time.perf_counter_ns()
            try:
                operation()
            except Exception:
                failures += 1
            latencies.append((time.perf_counter_ns() - started) / 1_000_000)
        wall_ns = time.perf_counter_ns() - wall_start
        cpu_ns = time.process_time_ns() - cpu_start
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    wall_seconds = wall_ns / 1e9
    successful = iterations - failures
    return StressReport(
        iterations=iterations,
        successful_iterations=successful,
        failed_iterations=failures,
        wall_time_seconds=wall_seconds,
        process_cpu_seconds=cpu_ns / 1e9,
        mean_latency_ms=statistics.fmean(latencies) if latencies else 0.0,
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        max_latency_ms=max(latencies, default=0.0),
        throughput_per_second=successful / wall_seconds if wall_seconds > 0 else 0.0,
        tracemalloc_peak_bytes=peak,
    )


def analyze_samples(samples: Sequence[float]) -> dict:
    """Summarize measured numeric samples using nearest-rank p50/p95."""
    if isinstance(samples, (str, bytes, bytearray)) or not isinstance(samples, Sequence):
        raise TypeError("samples must be a numeric sequence")
    values = [_finite_number(value, "sample") for value in samples]
    if not values:
        raise ValueError("at least one sample is required")
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "minimum": min(values),
        "maximum": max(values),
        "population_stddev": statistics.pstdev(values),
    }


@dataclass(frozen=True, slots=True)
class MetricComparison:
    metric: str
    baseline: float
    candidate: float
    delta_percent: float | None
    improvement_percent: float | None
    direction: str


def compare_metrics(baseline: Mapping[str, float], candidate: Mapping[str, float],
                    directions: Mapping[str, str]) -> tuple[MetricComparison, ...]:
    """Compare only explicitly paired metrics; positive improvement is better."""
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("baseline and candidate must be mappings")
    if not isinstance(directions, Mapping):
        raise TypeError("directions must be a mapping")
    rows = []
    for metric in sorted(set(baseline) & set(candidate)):
        direction = directions.get(metric)
        if direction not in ("higher", "lower"):
            raise ValueError(f"direction for {metric} must be higher or lower")
        before = _finite_number(baseline[metric], f"baseline {metric}")
        after = _finite_number(candidate[metric], f"candidate {metric}")
        delta = None if before == 0 else (after - before) / abs(before) * 100.0
        improvement = None if delta is None else (delta if direction == "higher" else -delta)
        rows.append(MetricComparison(metric, before, after, delta, improvement, direction))
    if not rows:
        raise ValueError("baseline and candidate must share at least one metric")
    return tuple(rows)


def run_cognitive_software_check(*, seed: int = 17016, samples: int = 4096) -> dict:
    """Exercise energy sensing, interference filtering and primary-user policy."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    samples = _positive_int(samples, "samples")
    if samples < 64:
        raise ValueError("at least 64 samples are required")
    import numpy as np
    from adaptive_sdr.spectrum.available import identify_available_channels
    from adaptive_sdr.spectrum.interference import detect_interference
    from adaptive_sdr.spectrum.policy import (
        PrimaryUserObservation, PrimaryUserProtectionPolicy, primary_user_blocked,
        select_channel,
    )
    from adaptive_sdr.spectrum.sensing import energy_detect

    rng = np.random.default_rng(seed)
    noise_scale = 0.1
    noise = (rng.standard_normal(samples) + 1j * rng.standard_normal(samples)) * (
        noise_scale / math.sqrt(2.0)
    )
    noise_power = noise_scale ** 2
    tone = 0.8 * np.exp(2j * np.pi * 0.125 * np.arange(samples))
    occupied = noise + tone
    idle_result = energy_detect(noise, noise_power, threshold_db=6.0)
    occupied_result = energy_detect(occupied, noise_power, threshold_db=6.0)
    idle_interference = detect_interference(noise, noise_power)
    occupied_interference = detect_interference(occupied, noise_power)
    candidates = identify_available_channels(
        (915e6, 920e6),
        (idle_result, occupied_result),
        (idle_interference, occupied_interference),
    )
    selected = select_channel(candidates)
    policy = PrimaryUserProtectionPolicy(
        protected_ranges_hz=((930e6, 940e6),),
        max_observation_age_s=1.0,
        minimum_confidence=0.9,
    )
    observation = PrimaryUserObservation(915e6, False, 0.99, 0.1)
    allowed = not primary_user_blocked(915e6, (observation,), policy)
    blocked_missing = primary_user_blocked(915e6, (), policy)
    blocked_protected = primary_user_blocked(935e6, (), policy)
    passed = (
        not idle_result.occupied
        and occupied_result.occupied
        and not idle_interference.detected
        and occupied_interference.detected
        and occupied_interference.interference_type == "narrowband"
        and selected is not None
        and selected.frequency_hz == 915e6
        and allowed and blocked_missing and blocked_protected
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "scope": "software_simulation",
        "idle_channel_detected_occupied": idle_result.occupied,
        "signal_channel_detected_occupied": occupied_result.occupied,
        "idle_interference_detected": idle_interference.detected,
        "signal_interference_type": occupied_interference.interference_type,
        "selected_available_frequency_hz": (
            None if selected is None else selected.frequency_hz
        ),
        "valid_primary_user_observation_allowed": allowed,
        "missing_primary_user_observation_blocked": blocked_missing,
        "protected_band_blocked": blocked_protected,
        "rf_used": False,
        "regulatory_clearance_established": False,
    }


def run_adaptive_baseline_comparison(*, model_path: str | Path | None = None,
                                     config=None, messages=None) -> dict:
    """Run a matched fixed-robust vs adaptive-ACM MAC/OFDM software comparison.

    Both cases use the same MAC, ARQ, TDD schedule, message set, channel seed,
    SNR, CFO and erasure pattern. The baseline model contains only the robust
    BPSK/repetition profile; the candidate uses the full trained compact ACM
    model. This is an in-repository algorithm comparison, not a claim against
    unrelated commercial SDR systems or a physical RF benchmark.
    """
    from adaptive_sdr.intelligence.compact_acm import CompactModel, ROBUST
    from adaptive_sdr.mac.integrated_simulation import (
        SimulationConfig, default_messages, run_simulation,
    )

    if model_path is None:
        model_path = Path(__file__).resolve().parents[3] / "configs" / "phase9_compact_acm_model.json"
    model = CompactModel.load(model_path)
    robust_index = model.profiles.index(ROBUST)
    robust_model = CompactModel(
        model.sample_rate_hz,
        model.buckets,
        (ROBUST,),
        tuple(
            model.trees[bucket_index * len(model.profiles) + robust_index]
            for bucket_index in range(len(model.buckets))
        ),
    )
    selected_config = config if config is not None else SimulationConfig()
    workload = tuple(messages) if messages is not None else default_messages()

    baseline = run_simulation(robust_model, workload, selected_config)
    candidate = run_simulation(model, workload, selected_config)

    def summarize(report):
        elapsed_s = report["elapsed_ns"] / 1_000_000_000
        payload_bits = sum(len(item.payload) * 8 for item in workload)
        latencies_ms = [
            row["latency_ns"] / 1_000_000
            for row in report["deliveries"]
            if row.get("latency_ns") is not None
        ]
        latency = analyze_samples(latencies_ms) if latencies_ms else {
            "count": 0, "p95": 0.0, "mean": 0.0,
        }
        data_frames = [row for row in report["trace"] if row["kind"] == "data"]
        modulation_counts = {}
        for row in data_frames:
            profile = f'{row["modulation"]}/{row["coding"]}'
            modulation_counts[profile] = modulation_counts.get(profile, 0) + 1
        retransmissions = sum(
            node["retransmissions"] for node in report["nodes"].values()
        )
        return {
            "passed": report["passed"],
            "messages_exact": report["messages_exact"],
            "messages_requested": report["messages_requested"],
            "goodput_bps": payload_bits / elapsed_s if elapsed_s > 0 else 0.0,
            "elapsed_seconds": elapsed_s,
            "latency_mean_ms": latency["mean"],
            "latency_p95_ms": latency["p95"],
            "data_frames": len(data_frames),
            "retransmissions": retransmissions,
            "modulation_counts": modulation_counts,
            "rf_used": False,
        }

    baseline_metrics = summarize(baseline)
    candidate_metrics = summarize(candidate)
    comparison = compare_metrics(
        {
            key: baseline_metrics[key]
            for key in ("goodput_bps", "latency_p95_ms", "retransmissions")
        },
        {
            key: candidate_metrics[key]
            for key in ("goodput_bps", "latency_p95_ms", "retransmissions")
        },
        {
            "goodput_bps": "higher",
            "latency_p95_ms": "lower",
            "retransmissions": "lower",
        },
    )
    passed = baseline_metrics["passed"] and candidate_metrics["passed"]
    return {
        "status": "PASS" if passed else "FAIL",
        "scope": "software_simulation",
        "comparison_type": "matched in-repository fixed-robust baseline vs adaptive ACM",
        "baseline_profile": "BPSK/repetition",
        "candidate": "trained compact ACM",
        "same_workload_and_channel": True,
        "baseline": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "comparison": [asdict(row) for row in comparison],
        "external_sdr_comparison_performed": False,
        "physical_rf_validation_performed": False,
    }
