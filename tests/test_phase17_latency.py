"""Phase 17.4: TDD guard-latency optimization regression tests."""
from pathlib import Path

import pytest

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.integrated_simulation import SimulationConfig, run_simulation


MODEL = CompactModel.load(
    Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
)


def _p95(rows):
    values = sorted(row["latency_ns"] for row in rows if row["exact"])
    return values[min(len(values) - 1, int(0.95 * len(values)))]


def test_shorter_tdd_guards_preserve_exact_delivery_and_reduce_or_hold_p95_latency():
    optimized = run_simulation(MODEL, config=SimulationConfig(tdd_guard_ns=500_000))
    baseline = run_simulation(MODEL, config=SimulationConfig(tdd_guard_ns=1_000_000))
    assert optimized["passed"] and baseline["passed"]
    assert optimized["messages_exact"] == baseline["messages_exact"] == 14
    assert optimized["tdd_slot_ns"] == baseline["tdd_slot_ns"] == 10_000_000
    assert optimized["tdd_guard_ns"] == 500_000
    assert _p95(optimized["deliveries"]) <= _p95(baseline["deliveries"])


@pytest.mark.parametrize("duration", [0, 99_999, 1_000_001, True, 5.0])
def test_tdd_guard_duration_is_validated(duration):
    with pytest.raises(ValueError):
        SimulationConfig(tdd_guard_ns=duration)
