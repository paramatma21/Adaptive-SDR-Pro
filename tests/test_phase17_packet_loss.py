"""Phase 17.3: packet-loss recovery stress tests using the integrated OFDM/TDD simulation."""
from pathlib import Path

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.integrated_simulation import SimulationConfig, run_simulation


MODEL = CompactModel.load(
    Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
)


def test_reliable_data_recovers_after_three_consecutive_attempt_erasures():
    config = SimulationConfig(
        erase_first_reliable=(11,),
        erase_first_bitmap=(),
        erase_first_reliable_attempts=3,
    )
    report = run_simulation(MODEL, config=config)
    assert report["passed"]
    assert report["messages_exact"] == 14
    assert report["reliable_erasure_attempts"] == 3
    erased = [
        row for row in report["trace"]
        if row["source"] == 11 and row["kind"] == "data" and row["status"] == "erased"
    ]
    assert len(erased) == 3
    assert len({row["packet_id"] for row in erased}) == 1
    packet_id = erased[0]["packet_id"]
    recovered = [
        row for row in report["trace"]
        if row["source"] == 11 and row["packet_id"] == packet_id and row["status"] == "decoded"
    ]
    assert recovered
    assert all(row["reason"] == "retry_robust" for row in recovered)
    assert report["reliable_acknowledgement"]
    assert all(
        node["pending_packets"] == 0 and node["failed_messages"] == 0
        for node in report["nodes"].values()
    )


def test_reliable_erasure_attempt_limit_is_bounded():
    for value in (0, 5, -1, True, 1.5):
        try:
            SimulationConfig(erase_first_reliable_attempts=value)
        except ValueError:
            continue
        raise AssertionError(f"invalid erasure attempt count accepted: {value!r}")
