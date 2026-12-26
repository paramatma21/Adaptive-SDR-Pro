"""Phase 8.18: fresh sounding -> frozen ACM -> verified native PHY waveform.

Simulation only. No UHD access, online training or RF feedback transport.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from adaptive_sdr.intelligence.channel_classifier import (
    CLASSIFIER_FEATURES, observation_features, observation_vector)
from adaptive_sdr.intelligence.channel_features import _sha256, simulate_probe
from adaptive_sdr.intelligence.inference_engine import ACMInference
from adaptive_sdr.intelligence.link_dataset import group_from_row
from adaptive_sdr.intelligence.threshold_acm import (
    ACMProfile, DETECTED, SINR, ThresholdRule, read_trials, validate_trials)
from adaptive_sdr.phy.backend_transceiver import BackendReceiver, BackendTransmitter
from adaptive_sdr.phy.bit_pipeline import BitPipeline
from adaptive_sdr.phy.transceiver_config import MODULATIONS

NOISE = CLASSIFIER_FEATURES.index("noise_power_estimate")
IMPAIRMENT = CLASSIFIER_FEATURES.index("impairment_power_estimate")


@dataclass(frozen=True)
class ChannelFeedback:
    sequence: int
    captured_at: float
    sample_rate: float
    features: tuple

    def __post_init__(self):
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("invalid feedback sequence")
        if not math.isfinite(self.captured_at) or self.captured_at < 0:
            raise ValueError("invalid capture time")
        if not math.isfinite(self.sample_rate) or self.sample_rate <= 0:
            raise ValueError("invalid sample rate")
        x = np.asarray(self.features, dtype=float)
        if x.shape != (len(CLASSIFIER_FEATURES),) or not np.isfinite(x).all():
            raise ValueError("invalid feedback features")
        if x[DETECTED] not in (0., 1.) or x[NOISE] < 0 or x[IMPAIRMENT] < 0:
            raise ValueError("invalid feedback quality")
        object.__setattr__(self, "features", tuple(float(v) for v in x))

    @classmethod
    def from_iq(cls, samples, sequence, captured_at, sample_rate=4e6):
        vector = observation_vector(observation_features(samples, sample_rate))
        return cls(sequence, captured_at, sample_rate, tuple(vector))

    @property
    def decoder_variance(self):
        # Probe residual includes noise and residual interference/distortion.
        # Both OFDM transforms use unitary FFT, preserving white-noise variance.
        # This scalar is an approximation, not per-subcarrier CSI.
        return max(1e-12, self.features[NOISE], self.features[IMPAIRMENT])


@dataclass(frozen=True)
class TransmissionPlan:
    reason: str
    model: str | None
    payload_bytes: int
    sample_rate: float
    feedback_sequence: int | None = None
    feedback_age_s: float | None = None
    sinr_db: float | None = None
    profile: ACMProfile | None = None
    probability: float | None = None
    support_groups: int | None = None

    @property
    def offered_bps(self):
        return self.profile.offered_bps if self.profile else 0.

    @property
    def expected_goodput_bps(self):
        return self.offered_bps * self.probability if self.profile else 0.

    @property
    def airtime_s(self):
        return self.profile.tx_samples / self.sample_rate if self.profile else 0.


class IntelligentRateController:
    """Resident selector/encoder. Single-owner state; timestamps share a clock."""

    def __init__(self, bundle, max_feedback_age=.5, device="auto", phy_backend="cpu"):
        if (bundle.get("schema_version") != 1
                or bundle.get("model_type") != "acm_comparison_bundle"):
            raise ValueError("ACM bundle schema mismatch")
        if not math.isfinite(max_feedback_age) or max_feedback_age <= 0:
            raise ValueError("invalid feedback freshness window")
        if device not in ("auto", "cpu", "cuda") or phy_backend not in ("cpu", "cuda"):
            raise ValueError("invalid processing backend")
        selection = bundle["selection"]
        self.model = selection["selected"]
        if selection.get("selection_split") != "validation":
            raise ValueError("ACM selection must be validation-only")
        if self.model is not None and self.model not in selection["eligible"]:
            raise ValueError("selected ACM is not validation-eligible")
        self.max_feedback_age = max_feedback_age
        self.device = "cpu"
        if device == "cuda" and not (self.model or "").startswith("ann:"):
            raise ValueError("CUDA ACM requires a selected ANN model")
        if (self.model or "").startswith("ann:") and device != "cpu":
            try:
                import torch
                available = torch.cuda.is_available()
            except ImportError:
                available = False
            if available:
                self.device = "cuda"
            elif device == "cuda":
                raise RuntimeError("CUDA ACM unavailable")
        self.engine = ACMInference(bundle, device=self.device) if self.model else None
        self.transmitter = BackendTransmitter(backend=phy_backend)
        self.feedback = None
        # All comparison models were fitted on a common profile set.
        self.contexts = {ACMProfile(**p).context
                         for item in bundle["models"].values()
                         for p in item["model"]["profiles"]}
        if self.engine and self.engine.threshold:
            self.contexts.update(r.profile.context for r in self.engine.controller.rules)

    def update_feedback(self, feedback):
        if not isinstance(feedback, ChannelFeedback):
            raise ValueError("expected ChannelFeedback")
        old = self.feedback
        if old and (feedback.sequence <= old.sequence or feedback.captured_at < old.captured_at):
            raise ValueError("duplicate or out-of-order feedback")
        self.feedback = feedback

    def select(self, payload_bytes, sample_rate, now):
        if type(payload_bytes) is not int or not 1 <= payload_bytes <= 1048576:
            raise ValueError("invalid payload size")
        if not math.isfinite(sample_rate) or sample_rate <= 0 or not math.isfinite(now) or now < 0:
            raise ValueError("invalid transmission context or time")
        feedback = self.feedback
        fields = dict(model=self.model, payload_bytes=payload_bytes, sample_rate=sample_rate)
        if feedback is None:
            return TransmissionPlan("missing_feedback", **fields)
        age = now-feedback.captured_at
        fields.update(feedback_sequence=feedback.sequence, feedback_age_s=age,
                      sinr_db=feedback.features[SINR] if feedback.features[DETECTED] else None)
        if age < 0:
            return TransmissionPlan("future_feedback", **fields)
        if age > self.max_feedback_age and not math.isclose(age, self.max_feedback_age, abs_tol=1e-12, rel_tol=0.):
            return TransmissionPlan("stale_feedback", **fields)
        if sample_rate != feedback.sample_rate:
            return TransmissionPlan("sample_rate_mismatch", **fields)
        if not feedback.features[DETECTED]:
            return TransmissionPlan("probe_unavailable", **fields)
        if self.engine is None:
            return TransmissionPlan("no_validation_eligible_model", **fields)
        if (payload_bytes, sample_rate) not in self.contexts:
            return TransmissionPlan("unsupported_context", **fields)
        decision = self.engine.select(feedback.features, payload_bytes, sample_rate)
        if decision is None:
            return TransmissionPlan("no_feasible_profile", **fields)
        return TransmissionPlan("selected", profile=decision.profile,
                                probability=decision.probability,
                                support_groups=(decision.samples if isinstance(decision, ThresholdRule)
                                                else decision.support_groups), **fields)

    def _encode_plan(self, payload, plan, sequence=0):
        if not isinstance(payload, bytes) or len(payload) != plan.payload_bytes:
            raise ValueError("payload does not match plan")
        if type(sequence) is not int or not 0 <= sequence < 2**32:
            raise ValueError("invalid frame sequence")
        if plan.profile is None:
            return None
        p = plan.profile
        if p.context != (len(payload), plan.sample_rate):
            raise ValueError("profile context mismatch")
        fec = BitPipeline(p.coding).fec
        if (fec.k, fec.n) != (p.information_bits, p.coded_bits):
            raise ValueError("non-native calibrated coding rate")
        wave = self.transmitter.encode(payload, p.modulation, p.coding, sequence=sequence)
        if wave.size != p.tx_samples:
            raise ValueError("calibration waveform length mismatch")
        return wave

    def encode(self, payload, sample_rate, now, sequence=0):
        if not isinstance(payload, bytes):
            raise ValueError("payload must be bytes")
        plan = self.select(len(payload), sample_rate, now)
        return plan, self._encode_plan(payload, plan, sequence)


def _decode(rx, y, variance, payload, profile):
    try:
        frames = rx.receive(y, variance)
    except Exception as exc:
        if profile.coding != "reed_solomon":
            raise
        from adaptive_sdr.phy.reed_solomon import ReedSolomonError
        if not isinstance(exc, ReedSolomonError):
            raise
        frames = ()
    return int(any(f.header.sequence == 0 and f.header.modulation == profile.modulation
                   and f.header.coding == profile.coding and f.payload == payload
                   for f in frames))


def _latencies(values):
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(max(values))) if values else None


def replay_trials(input_csv, bundle, trials, max_feedback_age=.5, device="auto", phy_backend="cpu"):
    """Independent held-out groups; one measured sounding and at most one packet each."""
    if max_feedback_age < .005:
        raise ValueError("replay freshness window must admit the simulated 5 ms feedback delay")
    test = {gid: rows for gid, rows in validate_trials(trials).items() if rows[0].split == "test"}
    controller = IntelligentRateController(bundle, max_feedback_age, device, phy_backend)
    groups = {}
    with Path(input_csv).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gid = row["group_id"]
            if gid in test and gid not in groups:
                groups[gid] = group_from_row(row)
    if set(groups) != set(test):
        raise ValueError("missing held-out channel group")
    rxs, records = {}, []
    for i, (gid, rows) in enumerate(test.items()):
        g = groups[gid]
        rate = g.channel.sample_rate
        probe = simulate_probe(g)
        # Logical feedback clock keeps replay independent of host timing.
        # Host processing latency is measured separately below.
        stamp = float(i)
        start = perf_counter()
        feedback = ChannelFeedback.from_iq(probe, i, stamp, rate)
        feature_ms = (perf_counter()-start)*1000
        if not np.allclose(feedback.features, rows[0].features, rtol=1e-9, atol=1e-9):
            raise ValueError("sounding observation differs from calibrated dataset")
        controller.update_feedback(feedback)
        payload = np.random.default_rng(g.payload_seed).integers(
            0, 256, g.payload_bytes, dtype=np.uint8).tobytes()
        start = perf_counter()
        plan = controller.select(len(payload), rate, stamp+.005)
        selection_ms = (perf_counter()-start)*1000
        p = plan.profile
        if controller.engine:
            # Per-request parity with the original controller, outside timing.
            ref = controller.engine._reference(np.asarray(feedback.features), len(payload), rate)
            if (ref.profile if ref else None) != p:
                raise ValueError("resident selection differs from original controller")
        record = dict(group_id=gid, scenario=g.scenario, measured_sinr_db=plan.sinr_db,
                      model=plan.model, reason=plan.reason, feedback_sequence=i,
                      feedback_age_s=plan.feedback_age_s, payload_bytes=len(payload),
                      sample_rate=rate, modulation=p.modulation if p else None,
                      coding=p.coding if p else None,
                      code_rate=p.code_rate if p else None,
                      bits_per_symbol=MODULATIONS[p.modulation] if p else None,
                      confidence=plan.probability, support_groups=plan.support_groups,
                      tx_samples=p.tx_samples if p else 0, tx_airtime_s=plan.airtime_s,
                      probe_capture_s=probe.size/rate, offered_bps=plan.offered_bps,
                      expected_goodput_bps=plan.expected_goodput_bps,
                      decoder_variance=feedback.decoder_variance if p else None,
                      delivered=0, recorded_success=0,
                      feature_ms=feature_ms, selection_ms=selection_ms, encode_decode_ms=None)
        if p:
            outcome = next((r for r in rows if r.profile == p), None)
            if outcome is None:
                raise ValueError("selected profile missing from held-out reference")
            if rate not in rxs:
                rxs[rate] = BackendReceiver(sample_rate=rate, backend=phy_backend)
            start = perf_counter()
            # Sequence 0 matches the independent trial generator.
            wave = controller._encode_plan(payload, plan, sequence=0).ravel()
            y = g.channel.apply(wave)
            record["delivered"] = _decode(rxs[rate], y, feedback.decoder_variance, payload, p)
            record["recorded_success"] = outcome.success
            record["encode_decode_ms"] = (perf_counter()-start)*1000
        records.append(record)
    attempted = [r for r in records if r["modulation"] is not None]
    n, a = len(records), len(attempted)
    if not n:
        raise ValueError("no held-out groups")
    delivered = sum(r["delivered"] for r in attempted)
    recorded = sum(r["recorded_success"] for r in attempted)
    bits = sum(r["payload_bytes"]*8*r["delivered"] for r in attempted)
    tx = sum(r["tx_airtime_s"] for r in attempted)
    probe = sum(r["probe_capture_s"] for r in records)
    profile_names = [r["modulation"]+":"+r["coding"] for r in attempted]
    metrics = dict(groups=n, attempted=a, delivered=delivered, outages=n-a,
                   delivery_rate=delivered/n, attempted_success_rate=delivered/a if a else None,
                   attempted_per=1-delivered/a if a else None,
                   mean_group_goodput_bps=sum(r["delivered"]*r["offered_bps"] for r in records)/n,
                   reference_recorded_delivered=recorded,
                   reference_mean_group_goodput_bps=sum(r["recorded_success"]*r["offered_bps"] for r in records)/n,
                   decoder_outcome_differences=sum(r["delivered"] != r["recorded_success"] for r in attempted),
                   delivered_payload_bits=bits, data_airtime_s=tx, probe_capture_airtime_s=probe,
                   data_airtime_goodput_bps=bits/tx if tx else 0.,
                   probe_inclusive_goodput_bps=bits/(tx+probe),
                   profile_counts=dict(Counter(profile_names)),
                   replay_profile_changes=sum(x != y for x,y in zip(profile_names,profile_names[1:])),
                   decision_reasons=dict(Counter(r["reason"] for r in records)),
                   feature_latency_ms=_latencies([r["feature_ms"] for r in records]),
                   selection_latency_ms=_latencies([r["selection_ms"] for r in records]),
                   packet_processing_ms=_latencies([r["encode_decode_ms"] for r in attempted]))
    return records, metrics, controller.device


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_experiment(input_csv, comparison_dir, inference_dir, output_dir, source_commit,
                   max_feedback_age=.5, device="auto", phy_backend="cpu"):
    comparison, inference, dest = map(Path, (comparison_dir, inference_dir, output_dir))
    if dest.exists():
        raise FileExistsError("adaptive rate output already exists")
    prior, benchmark = _json(comparison/"report.json"), _json(inference/"report.json")
    digest = _sha256(input_csv)
    bundle_digest = _sha256(comparison/"acm_bundle.json")
    comparison_digest = _sha256(comparison/"report.json")
    if (prior["model_type"] != "ai_model_comparison" or prior["input_sha256"] != digest
            or prior["acm_bundle_sha256"] != bundle_digest
            or benchmark["model_type"] != "ai_inference_benchmark"
            or benchmark["input_sha256"] != digest
            or benchmark["comparison_report_sha256"] != comparison_digest
            or benchmark["acm_bundle_sha256"] != bundle_digest
            or benchmark["benchmarks_sha256"] != _sha256(inference/"inference_benchmarks.csv")):
        raise ValueError("comparison/inference artifact provenance mismatch")
    bundle = _json(comparison/"acm_bundle.json")
    selection = bundle["selection"]
    if (selection != prior["acm"]["selection"] or selection["selected"] != benchmark["selected_acm"]):
        raise ValueError("frozen ACM selection mismatch")
    selected = selection["selected"]
    if selected is not None and not any(c["task"] == "acm" and c["model"] == selected
                                        and c["device"] == "cpu" and c["parity"] == "pass"
                                        for c in benchmark["cases"]):
        raise ValueError("selected ACM lacks inference parity evidence")
    # Auto CUDA only when the preceding benchmark also verified the selected ANN.
    cuda_verified = selected is not None and any(
        c["task"] == "acm" and c["model"] == selected and c["device"] == "cuda"
        and c["parity"] == "pass" for c in benchmark["cases"])
    if device == "cuda" and not cuda_verified:
        raise ValueError("selected ACM lacks CUDA parity evidence")
    effective = "cpu" if device == "auto" and not cuda_verified else device
    records, metrics, actual_device = replay_trials(
        input_csv, bundle, read_trials(input_csv), max_feedback_age, effective, phy_backend)
    if selected is not None:
        expected = prior["acm"]["test"][selected]
        for k in ("groups", "attempted", "profile_counts"):
            if metrics[k] != expected[k]:
                raise ValueError("replay selection differs from frozen comparison: "+k)
        if (metrics["reference_recorded_delivered"] != expected["delivered"]
                or not math.isclose(metrics["reference_mean_group_goodput_bps"],
                                    expected["mean_group_goodput_bps"], rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("replay reference outcomes differ from frozen comparison")
    report = dict(model_type="intelligent_adaptive_rate", source="simulation", source_commit=source_commit,
                  input_sha256=digest, comparison_report_sha256=comparison_digest,
                  inference_report_sha256=_sha256(inference/"report.json"), acm_bundle_sha256=bundle_digest,
                  selected_acm=selected, source_split="test", requested_device=device,
                  inference_device=actual_device, phy_backend=phy_backend,
                  max_feedback_age_s=max_feedback_age, simulated_feedback_delay_s=.005,
                  decoder_variance_method="receiver_probe_max_noise_or_residual_unitary_fft",
                  metrics=metrics)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        with (stage/"decisions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=tuple(records[0]))
            writer.writeheader()
            writer.writerows(records)
        report["decisions_sha256"] = _sha256(stage/"decisions.csv")
        (stage/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        if dest.exists():
            raise FileExistsError("adaptive rate output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--inference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--phy-backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-feedback-age", type=float, default=.5)
    parser.add_argument("--source-commit")
    args = parser.parse_args(argv)
    commit = args.source_commit or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    report = run_experiment(args.input, args.comparison, args.inference, args.output, commit,
                            args.max_feedback_age, args.device, args.phy_backend)
    print(json.dumps(report, indent=2))
    print("PHASE 8 INTELLIGENT MODULATION FEC AND RATE SELECTION: PASS")


if __name__ == "__main__":
    main()
