from dataclasses import replace
import json

import numpy as np
from pathlib import Path
import tempfile
import unittest

from adaptive_sdr.intelligence.adaptive_rate import (
    ChannelFeedback, IntelligentRateController, replay_trials, run_experiment)
from adaptive_sdr.intelligence.channel_classifier import CLASSIFIER_FEATURES
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.inference_engine import ACMInference
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, write_dataset
from adaptive_sdr.intelligence.link_quality import probe_waveform
from adaptive_sdr.intelligence.threshold_acm import (
    ACMProfile, ThresholdController, ThresholdRule, calibrate_thresholds,
    evaluate_controller, read_trials)
from adaptive_sdr.phy.backend_transceiver import BackendReceiver, BackendTransmitter
from adaptive_sdr.phy.bit_pipeline import BitPipeline


def profile(mod, coding, size=8):
    fec = BitPipeline(coding).fec
    wave = BackendTransmitter().encode(bytes(size), mod, coding)
    return ACMProfile(mod, coding, fec.k, fec.n, size, 4e6, wave.size)


def bundle_for(threshold, selected="threshold"):
    return dict(schema_version=1, model_type="acm_comparison_bundle",
                threshold=threshold.to_dict(), models={},
                selection=dict(selected=selected, eligible=[selected] if selected else [],
                               selection_split="validation", target_success=.9))


def make_bundle():
    p1, p2 = profile("BPSK", "repetition"), profile("QPSK", "none")
    return bundle_for(ThresholdController((
        ThresholdRule(p1, 0., 30., 10, 10),
        ThresholdRule(p2, 15., 30., 10, 10))))


def feedback(snr=20., seq=1, stamp=1., rate=4e6, detected=1.):
    f = dict.fromkeys(CLASSIFIER_FEATURES, 0.)
    f.update(quality_detected=detected, sinr_estimate_db=snr,
             noise_power_estimate=.001, impairment_power_estimate=.002)
    return ChannelFeedback(seq, stamp, rate, tuple(f[k] for k in CLASSIFIER_FEATURES))


class TestAdaptiveRate(unittest.TestCase):
    def test_resident_selection_and_actual_waveform(self):
        bundle = make_bundle()
        c = IntelligentRateController(bundle)
        c.update_feedback(feedback(5.))
        low, x = c.encode(bytes(8), 4e6, 1.1, sequence=123)
        assert low.profile.modulation == "BPSK"
        assert low.profile.coding == "repetition"
        assert low.profile.code_rate == (1/3)
        assert low.profile.tx_samples == x.size
        c.update_feedback(feedback(seq=2, stamp=2.))
        high, y = c.encode(bytes(8), 4e6, 2.1, sequence=124)
        assert high.profile.modulation == "QPSK"
        assert high.profile.coding == "none"
        assert high.offered_bps > low.offered_bps
        assert high.expected_goodput_bps == high.offered_bps
        assert np.isclose(high.offered_bps, 64/high.airtime_s)
        frames = BackendReceiver(sample_rate=4e6).receive(y.ravel(), .002)
        assert any(f.header.sequence == 124 and f.payload == bytes(8) for f in frames)


    def test_feedback_guards(self):
        bundle = make_bundle()
        c = IntelligentRateController(bundle, max_feedback_age=.5)
        assert c.select(8, 4e6, 1.).reason == "missing_feedback"
        c.update_feedback(feedback())
        assert c.select(8, 4e6, .9).reason == "future_feedback"
        assert c.select(8, 4e6, 1.51).reason == "stale_feedback"
        assert c.encode(bytes(8), 4e6, 1.51)[1] is None
        assert c.select(8, 2e6, 1.1).reason == "sample_rate_mismatch"
        assert c.select(9, 4e6, 1.1).reason == "unsupported_context"
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            c.update_feedback(feedback(seq=1, stamp=2.))
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            c.update_feedback(feedback(seq=2, stamp=.9))
        c.update_feedback(feedback(seq=2, stamp=2., detected=0.))
        assert c.select(8, 4e6, 2.1).reason == "probe_unavailable"
        c.update_feedback(feedback(50., seq=3, stamp=3.))
        assert c.select(8, 4e6, 3.1).reason == "no_feasible_profile"
        with self.assertRaises(ValueError):
            c.encode(b"", 4e6, 3.1)
        with self.assertRaises(ValueError):
            c.encode(bytes(8), 4e6, 3.1, sequence=-1)


    def test_feedback_from_iq_and_validation(self):
        bundle = make_bundle()
        rng = np.random.default_rng(3)
        iq = np.pad(probe_waveform(), (0, 16))
        iq = iq + .01*(rng.normal(size=iq.size)+1j*rng.normal(size=iq.size))
        f = ChannelFeedback.from_iq(iq, 8, 0., 4e6)
        assert f.features[CLASSIFIER_FEATURES.index("quality_detected")] == 1.
        assert f.decoder_variance > 0
        with self.assertRaises(ValueError):
            replace(f, captured_at=float("nan"))
        with self.assertRaises(ValueError):
            replace(f, features=(0.,))
        with self.assertRaises(ValueError):
            IntelligentRateController(bundle, max_feedback_age=0)
        with self.assertRaises(ValueError):
            IntelligentRateController(bundle, device="cuda")


    def test_no_selected_model_and_bad_calibrated_lengths(self):
        bundle = make_bundle()
        c = IntelligentRateController(dict(bundle, selection=dict(
            selected=None, eligible=[], selection_split="validation")))
        c.update_feedback(feedback())
        assert c.encode(bytes(8), 4e6, 1.1)[0].reason == "no_validation_eligible_model"
        rule = ThresholdController.from_dict(bundle["threshold"]).rules[-1]
        bad = replace(rule, profile=replace(rule.profile, tx_samples=rule.profile.tx_samples+1))
        c = IntelligentRateController(bundle_for(ThresholdController((bad,))))
        c.update_feedback(feedback())
        with self.assertRaisesRegex(ValueError, "waveform length mismatch"):
            c.encode(bytes(8), 4e6, 1.1)


    def test_learned_path_matches_frozen_inference(self):
        # Reuse the existing portable comparison fixtures (no torch dependency).
        from test_model_comparison import trials, acm_artifacts, vector
        from adaptive_sdr.intelligence.model_comparison import compare_acm
        rows = trials()
        _, frozen = compare_acm(rows, acm_artifacts(rows))
        for model in ("decision_tree:raw", "random_forest:calibrated", "ann:raw", "rl:raw"):
            b = dict(frozen, selection=dict(frozen["selection"], selected=model, eligible=[model]))
            c = IntelligentRateController(b, device="cpu")
            f = ChannelFeedback(0, 1., 4e6, vector(20))
            c.update_feedback(f)
            expected = ACMInference(b).select(f.features, 32, 4e6)
            actual = c.select(32, 4e6, 1.1)
            assert actual.profile == (expected.profile if expected else None)
            assert actual.probability == (expected.probability if expected else None)


    def test_held_out_replay_and_provenance(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tmp_path = Path(temp.name)
        path = tmp_path/"data.csv"
        config = DatasetConfig(snr_values=(15, 25, 35), scenarios=("awgn",),
                               modulations=("BPSK", "QPSK"), codings=("none",),
                               payload_sizes=(8,), repeats=12)
        write_dataset(path, config, "test-fixture")
        trials = read_trials(path)
        threshold = calibrate_thresholds(trials, min_samples=1)
        bundle = bundle_for(threshold)
        records, metrics, device = replay_trials(path, bundle, trials)
        expected = evaluate_controller(threshold, trials, "test")
        expected.pop("decisions")
        assert device == "cpu"
        assert metrics["attempted"] > 0
        assert metrics["delivered"] > 0
        assert metrics["reference_recorded_delivered"] == expected["delivered"]
        assert metrics["profile_counts"] == expected["profile_counts"]
        assert metrics["probe_inclusive_goodput_bps"] < metrics["data_airtime_goodput_bps"]
        assert all(np.isclose(r["feedback_age_s"], .005) for r in records)
        # Minimal provenance fixture; not a real benchmark of all neural models.
        comp, inf = tmp_path/"comparison", tmp_path/"inference"
        comp.mkdir()
        inf.mkdir()
        def save(path, data):
            path.write_text(json.dumps(data), encoding="utf-8")
        save(comp/"acm_bundle.json", bundle)
        save(comp/"report.json", dict(model_type="ai_model_comparison", input_sha256=_sha256(path),
            acm_bundle_sha256=_sha256(comp/"acm_bundle.json"),
            acm=dict(selection=bundle["selection"], test={"threshold": expected})))
        (inf/"inference_benchmarks.csv").write_text("fixture", encoding="utf-8")
        prior = dict(model_type="ai_inference_benchmark", input_sha256=_sha256(path),
                     comparison_report_sha256=_sha256(comp/"report.json"),
                     acm_bundle_sha256=_sha256(comp/"acm_bundle.json"), selected_acm="threshold",
                     benchmarks_sha256=_sha256(inf/"inference_benchmarks.csv"),
                     cases=[dict(task="acm", model="threshold", device="cpu", parity="pass")])
        save(inf/"report.json", prior)
        output = tmp_path/"result"
        report = run_experiment(path, comp, inf, output, "test-fixture")
        assert report["metrics"]["delivered"] == metrics["delivered"]
        assert report["decisions_sha256"] == _sha256(output/"decisions.csv")
        with self.assertRaises(FileExistsError):
            run_experiment(path, comp, inf, output, "test-fixture")
        prior["comparison_report_sha256"] = "invalid"
        save(inf/"report.json", prior)
        with self.assertRaisesRegex(ValueError, "provenance"):
            run_experiment(path, comp, inf, tmp_path/"bad", "test-fixture")
