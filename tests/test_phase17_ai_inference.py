"""Phase 17.8 regression tests for optimized AI inference calculations."""

from adaptive_sdr.intelligence.advanced_controller import (
    AdvancedAIController,
    ChannelState,
)


def _state(sequence, measured_at_s, snr_db, packet_loss):
    return ChannelState(
        sequence, measured_at_s, snr_db, 0.001, packet_loss,
        rtt_ms=10.0, jitter_ms=1.0, queue_depth=2,
        throughput_bps=1_000_000.0,
    )


def test_optimized_snr_prediction_matches_previous_bounded_window_formula():
    controller = AdvancedAIController()
    samples = (
        _state(1, 1.0, 10.0, 0.01),
        _state(2, 1.1, 12.0, 0.02),
        _state(3, 1.2, 13.0, 0.03),
        _state(4, 1.3, 15.0, 0.04),
        _state(5, 1.4, 16.0, 0.05),
    )
    for sample in samples:
        controller.update_feedback(sample)

    history = controller._history
    recent = history[-min(4, len(history)):]
    dt = recent[-1].measured_at_s - recent[0].measured_at_s
    slope = (recent[-1].snr_db - recent[0].snr_db) / dt if dt > 0 else 0.0
    expected = max(-20.0, min(60.0, recent[-1].snr_db + slope * min(dt, 0.5)))
    assert controller._predict_snr() == expected


def test_optimized_loss_prediction_matches_previous_weighted_formula():
    controller = AdvancedAIController()
    losses = (0.01, 0.03, 0.02, 0.08, 0.04, 0.06, 0.05)
    for sequence, loss in enumerate(losses, 1):
        controller.update_feedback(
            _state(sequence, float(sequence), 20.0, loss)
        )

    recent = [sample.packet_loss for sample in controller._history[-5:]]
    weights = list(range(1, len(recent) + 1))
    expected = sum(value * weight for value, weight in zip(recent, weights)) / sum(weights)
    assert controller._predict_loss() == expected


def test_optimized_decision_preserves_high_quality_modulation_and_budget():
    controller = AdvancedAIController()
    for sequence, snr in enumerate((24, 25, 26, 25, 27), 1):
        controller.update_feedback(
            ChannelState(sequence, float(sequence), float(snr), 0.0001, 0.001)
        )

    decision = controller.decide(5.1)
    assert decision.feedback_sequence == 5
    assert decision.modulation in ("QPSK", "16QAM")
    assert decision.reliable
    assert decision.confidence >= controller.min_confidence
    assert all(value >= 0 for value in decision.multimedia_bps.values())


def test_optimized_decision_preserves_robust_fallbacks():
    controller = AdvancedAIController()
    controller.update_feedback(_state(1, 1.0, 3.0, 0.3))
    poor = controller.decide(1.1)
    assert poor.modulation == "BPSK"
    assert poor.coding == "repetition"

    stale = AdvancedAIController().decide(10.0)
    assert stale.modulation == "BPSK"
    assert stale.coding == "repetition"
    assert not stale.reliable


def test_inference_benchmark_uses_fresh_receiver_feedback():
    controller = AdvancedAIController()
    states = tuple(
        ChannelState(index, float(index), 18.0 + index % 5, 0.001, 0.01)
        for index in range(1, 5)
    )
    report = controller.benchmark(states, repetitions=5)
    assert report["samples"] == 20
    assert report["fresh_feedback_decisions"] == 20
    assert report["median_ms"] >= 0
    assert report["p95_ms"] >= report["median_ms"]
    assert report["decisions_per_second"] > 0
