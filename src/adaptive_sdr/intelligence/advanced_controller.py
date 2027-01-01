"""Phase 11: receiver-feedback-driven adaptive AI link controller.

This controller consumes receiver measurements and delivery outcomes. It never
fabricates RF feedback, transmits samples, or changes radio gain itself. Power
values are recommendations for a separately authorized hardware layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log10
from statistics import median
from time import perf_counter
from typing import Iterable


MODULATIONS = ("BPSK", "QPSK", "16QAM")
CODING_RATES = (("repetition", 1 / 3), ("half", 1 / 2), ("none", 1.0))
RATE_FACTORS = (0.25, 0.5, 0.75, 1.0)
CHANNEL_CLASSES = ("outage", "poor", "moderate", "good", "excellent")


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _clamp(value, low, high):
    return max(low, min(high, value))


@dataclass(frozen=True, slots=True)
class ChannelState:
    sequence: int
    measured_at_s: float
    snr_db: float
    ber: float
    packet_loss: float
    rtt_ms: float = 0.0
    jitter_ms: float = 0.0
    queue_depth: int = 0
    throughput_bps: float = 0.0
    receiver_valid: bool = True

    def __post_init__(self):
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        for key in ("measured_at_s", "snr_db", "ber", "packet_loss",
                    "rtt_ms", "jitter_ms", "throughput_bps"):
            _finite(getattr(self, key), key)
        if self.measured_at_s < 0 or not 0 <= self.ber <= 1 or not 0 <= self.packet_loss <= 1:
            raise ValueError("invalid channel measurement range")
        if self.rtt_ms < 0 or self.jitter_ms < 0 or self.throughput_bps < 0:
            raise ValueError("latency and throughput cannot be negative")
        if type(self.queue_depth) is not int or self.queue_depth < 0:
            raise ValueError("queue_depth must be a non-negative integer")
        if type(self.receiver_valid) is not bool:
            raise ValueError("receiver_valid must be boolean")


@dataclass(frozen=True, slots=True)
class AIDecision:
    channel_class: str
    predicted_snr_db: float
    predicted_ber: float
    predicted_packet_loss: float
    modulation: str
    coding: str
    transmission_rate_factor: float
    recommended_tx_power_db: float
    multimedia_bps: dict
    confidence: float
    reliable: bool
    reason: str
    feedback_sequence: int | None
    decision_at_s: float | None = None


class AdvancedAIController:
    """Single decision point for link, retransmission and media adaptation.

    The initial predictor is deliberately interpretable and conservative.
    Online statistics are updated only from monotonically sequenced receiver
    reports. It is an adaptive controller, not a claim of a pretrained neural
    model or a calibrated probability estimator.
    """

    def __init__(self, *, target_snr_db=18.0, min_confidence=0.55,
                 min_tx_power_db=0.0, max_tx_power_db=20.0,
                 max_feedback_age_s=2.0, history_size=8):
        self.target_snr_db = _finite(target_snr_db, "target_snr_db")
        self.min_confidence = _finite(min_confidence, "min_confidence")
        self.min_tx_power_db = _finite(min_tx_power_db, "min_tx_power_db")
        self.max_tx_power_db = _finite(max_tx_power_db, "max_tx_power_db")
        self.max_feedback_age_s = _finite(max_feedback_age_s, "max_feedback_age_s")
        if not 0 < self.min_confidence <= 1 or self.min_tx_power_db > self.max_tx_power_db:
            raise ValueError("invalid controller confidence or power bounds")
        if self.max_feedback_age_s <= 0 or type(history_size) is not int or history_size < 2:
            raise ValueError("invalid feedback age or history size")
        self.history_size = history_size
        self._history = []
        self._last_sequence = -1
        self._ber_by_modulation = {m: [] for m in MODULATIONS}
        self._outcomes = 0
        self._successes = 0
        self._decisions = 0
        self._fallbacks = 0
        self._last_decision = None

    def update_feedback(self, state: ChannelState):
        if not isinstance(state, ChannelState):
            raise ValueError("expected a receiver ChannelState")
        if state.sequence <= self._last_sequence:
            raise ValueError("out-of-order receiver feedback")
        if self._history and state.measured_at_s <= self._history[-1].measured_at_s:
            raise ValueError("receiver measurement time must increase")
        self._last_sequence = state.sequence
        if state.receiver_valid:
            self._history.append(state)
            self._history = self._history[-self.history_size:]
        return self.snapshot()

    def update_mac_quality_report(self, report, *, ber, packet_loss,
                                  rtt_ms=0.0, jitter_ms=0.0,
                                  queue_depth=0, throughput_bps=0.0):
        """Adapt directly from a validated Phase 9 ChannelQualityReport.

        BER and packet-loss values must come from receiver/MAC counters; the
        compact quality report itself carries SINR/EVM/CFO, not those counters.
        """
        quality = getattr(report, "quality", None)
        sequence = getattr(report, "sequence", None)
        measured_ns = getattr(report, "measured_ns", None)
        sinr_db = getattr(quality, "sinr_db", None)
        reported_snr_db = getattr(quality, "snr_db", None)
        if (type(sequence) is not int or type(measured_ns) is not int
                or sinr_db is None):
            raise ValueError("expected a validated MAC channel quality report")
        # Prefer calibrated SNR when the wire report carries it. Otherwise
        # use measured effective SINR as the conservative link-quality input.
        link_snr_db = sinr_db if reported_snr_db is None else reported_snr_db
        state = ChannelState(
            sequence=sequence, measured_at_s=measured_ns / 1_000_000_000,
            snr_db=_finite(link_snr_db, "report SNR/SINR"),
            ber=_finite(ber, "receiver BER"),
            packet_loss=_finite(packet_loss, "receiver packet loss"),
            rtt_ms=rtt_ms, jitter_ms=jitter_ms, queue_depth=queue_depth,
            throughput_bps=throughput_bps, receiver_valid=True,
        )
        return self.update_feedback(state)

    def record_delivery(self, *, modulation, delivered, bit_errors=None, bits=None):
        """Update outcome statistics from an actual receiver delivery report."""
        if modulation not in MODULATIONS or type(delivered) is not bool:
            raise ValueError("invalid delivery outcome")
        if (bit_errors is None) != (bits is None):
            raise ValueError("bit_errors and bits must be supplied together")
        if bits is not None and (type(bit_errors) is not int or type(bits) is not int
                                 or bits <= 0 or not 0 <= bit_errors <= bits):
            raise ValueError("invalid BER outcome counts")
        self._outcomes += 1
        self._successes += int(delivered)
        if bits is not None:
            self._ber_by_modulation[modulation].append(bit_errors / bits)
            self._ber_by_modulation[modulation] = self._ber_by_modulation[modulation][-64:]

    def _fresh(self, now_s):
        if not self._history:
            return None
        age = _finite(now_s, "now_s") - self._history[-1].measured_at_s
        if age < 0 or age > self.max_feedback_age_s:
            return None
        return self._history[-1]

    def _predict_snr(self):
        # Index the bounded history directly: avoid allocating a slice for
        # every inference call.
        count = len(self._history)
        latest = self._history[-1]
        if count < 2:
            return latest.snr_db
        first = self._history[max(0, count - 4)]
        dt = latest.measured_at_s - first.measured_at_s
        slope = (latest.snr_db - first.snr_db) / dt if dt > 0 else 0.0
        return _clamp(latest.snr_db + slope * min(dt, 0.5), -20.0, 60.0)

    def _predict_loss(self):
        # Weighted mean, newest sample gets the largest weight. Iterate the
        # bounded history in place rather than allocating values/weights lists.
        count = min(5, len(self._history))
        if count == 0:
            return 1.0
        total = 0.0
        denominator = count * (count + 1) / 2
        start = len(self._history) - count
        for index in range(count):
            total += self._history[start + index].packet_loss * (index + 1)
        return total / denominator

    @staticmethod
    def _classify(snr, loss):
        if snr < 0 or loss >= 0.5:
            return "outage"
        if snr < 8 or loss >= 0.2:
            return "poor"
        if snr < 16 or loss >= 0.08:
            return "moderate"
        if snr < 25 or loss >= 0.02:
            return "good"
        return "excellent"

    @staticmethod
    def _ber_prediction(snr, modulation):
        # Transparent AWGN-inspired baseline; empirical receiver BER updates
        # correct the estimate when enough real observations are available.
        penalty = {"BPSK": 0.0, "QPSK": 2.0, "16QAM": 7.0}[modulation]
        effective = snr - penalty
        return _clamp(0.5 * 10 ** (-effective / 10), 1e-7, 0.5)

    def decide(self, now_s, *, application_bps=2_000_000):
        if type(application_bps) is not int or application_bps <= 0:
            raise ValueError("application_bps must be a positive integer")
        state = self._fresh(now_s)
        self._decisions += 1
        if state is None:
            self._fallbacks += 1
            decision = AIDecision("outage", -20.0, 0.5, 1.0, "BPSK",
                "repetition", 0.25, self.min_tx_power_db,
                {"voice": 0, "video": 0, "data": 0}, 0.0, False,
                "missing_or_stale_receiver_feedback", None, _finite(now_s, "now_s"))
            self._last_decision = decision
            return decision

        snr = self._predict_snr()
        loss = self._predict_loss()
        channel_class = self._classify(snr, loss)
        history_count = len(self._history)
        confidence = min(1.0, history_count / 5.0)
        if history_count >= 2:
            # One pass computes the SNR range without generator objects.
            low_snr = high_snr = self._history[0].snr_db
            for index in range(1, history_count):
                sample_snr = self._history[index].snr_db
                if sample_snr < low_snr:
                    low_snr = sample_snr
                elif sample_snr > high_snr:
                    high_snr = sample_snr
            confidence *= 1.0 / (1.0 + (high_snr - low_snr) / 20.0)
        if self._outcomes >= 10:
            confidence = min(1.0, confidence + 0.1)
        confidence = _clamp(confidence, 0.0, 1.0)

        # Iterate in modulation order and retain only the strongest eligible
        # candidate; avoid constructing a temporary candidates list/tuples.
        modulation = "BPSK"
        predicted_ber = self._ber_prediction(snr, modulation)
        if loss < 0.15:
            for candidate in ("QPSK", "16QAM"):
                candidate_ber = self._ber_prediction(snr, candidate)
                empirical = self._ber_by_modulation[candidate]
                if len(empirical) >= 5:
                    candidate_ber = 0.5 * candidate_ber + 0.5 * median(empirical[-16:])
                if candidate_ber <= 0.02:
                    modulation, predicted_ber = candidate, candidate_ber
        if confidence < self.min_confidence or channel_class in ("outage", "poor"):
            modulation = "BPSK"
            predicted_ber = self._ber_prediction(snr, modulation)

        if loss >= 0.20 or predicted_ber > 0.02:
            coding, coding_rate = "repetition", 1/3
        elif loss >= 0.05 or predicted_ber > 0.005:
            coding, coding_rate = "half", 1/2
        else:
            coding, coding_rate = "none", 1.0

        rate_factor = RATE_FACTORS[0]
        for factor in RATE_FACTORS:
            if snr >= self.target_snr_db + 8 * (factor - 0.25) and loss < 0.15:
                rate_factor = factor
        recommended_power = _clamp(
            self.target_snr_db - state.snr_db + state.rtt_ms * 0.0,
            self.min_tx_power_db, self.max_tx_power_db)
        # Receiver-side capacity and priority: voice first, then video, then data.
        available = max(0, int(application_bps * rate_factor * coding_rate * (1-loss)))
        voice = min(available, min(64_000, application_bps))
        remaining = available - voice
        video = min(remaining, int(application_bps * 0.65))
        data = max(0, remaining - video)
        reliable = confidence >= self.min_confidence and state.receiver_valid
        reason = "receiver_feedback_adaptation" if reliable else "low_confidence_robust_fallback"
        if not reliable:
            self._fallbacks += 1
        decision = AIDecision(channel_class, snr, predicted_ber, loss,
            modulation, coding, rate_factor, recommended_power,
            {"voice": voice, "video": video, "data": data},
            confidence, reliable, reason, state.sequence, _finite(now_s, "now_s"))
        self._last_decision = decision
        return decision

    def snapshot(self):
        return {"feedback_samples": len(self._history),
                "last_sequence": self._last_sequence,
                "delivery_outcomes": self._outcomes,
                "delivery_success_rate": (self._successes / self._outcomes) if self._outcomes else None,
                "decisions": self._decisions, "fallbacks": self._fallbacks,
                "reliability": (self._successes / self._outcomes) if self._outcomes else None}

    def benchmark(self, states: Iterable[ChannelState], *, repetitions=1000):
        """Measure decision latency with fresh, monotonically sequenced inputs.

        Each repetition replays the same measurement values with new sequence
        numbers and increasing timestamps, so benchmark iterations exercise
        the live-feedback path rather than stale-feedback fallback.
        """
        states = tuple(states)
        if not states or type(repetitions) is not int or repetitions < 1:
            raise ValueError("benchmark needs states and positive repetitions")
        durations = []
        fresh_feedback_decisions = 0
        sequence = self._last_sequence + 1
        base_time = (
            self._history[-1].measured_at_s + 1.0
            if self._history else states[0].measured_at_s
        )
        span = max(1.0, states[-1].measured_at_s - states[0].measured_at_s + 1.0)
        for repetition in range(repetitions):
            offset = base_time - states[0].measured_at_s + repetition * span
            for original in states:
                sample = ChannelState(
                    sequence=sequence,
                    measured_at_s=original.measured_at_s + offset,
                    snr_db=original.snr_db,
                    ber=original.ber,
                    packet_loss=original.packet_loss,
                    rtt_ms=original.rtt_ms,
                    jitter_ms=original.jitter_ms,
                    queue_depth=original.queue_depth,
                    throughput_bps=original.throughput_bps,
                    receiver_valid=original.receiver_valid,
                )
                sequence += 1
                self.update_feedback(sample)
                fresh_feedback_decisions += int(self._fresh(sample.measured_at_s) is not None)
                start = perf_counter()
                self.decide(sample.measured_at_s)
                durations.append((perf_counter() - start) * 1000)
        ordered = sorted(durations)
        return {"samples": len(durations), "fresh_feedback_decisions": fresh_feedback_decisions,
                "median_ms": median(ordered),
                "p95_ms": ordered[min(len(ordered)-1, int(0.95*len(ordered)))],
                "decisions_per_second": len(durations) / (sum(durations) / 1000 or 1e-12)}

    def validate(self):
        """Deterministic software self-check; no radio or synthetic RF claim."""
        low = AdvancedAIController()
        low.update_feedback(ChannelState(1, 1.0, 3.0, 0.08, 0.30))
        low_decision = low.decide(1.1)
        high = AdvancedAIController()
        for i, snr in enumerate((24.0, 25.0, 26.0, 25.0, 27.0), 1):
            high.update_feedback(ChannelState(i, float(i), snr, 0.0001, 0.001))
        high_decision = high.decide(5.1)
        checks = {
            "low_quality_uses_robust_modulation": low_decision.modulation == "BPSK",
            "high_quality_allows_higher_modulation": high_decision.modulation in ("QPSK", "16QAM"),
            "feedback_sequence_is_preserved": high_decision.feedback_sequence == 5,
            "multimedia_budget_is_nonnegative": all(v >= 0 for v in high_decision.multimedia_bps.values()),
            "confidence_is_bounded": 0 <= high_decision.confidence <= 1,
            "stale_feedback_falls_back": AdvancedAIController().decide(10).reliable is False,
        }
        return {"passed": all(checks.values()), "checks": checks,
                "scope": "software-only; no RF or USRP hardware exercised"}
