from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
import wave

from adaptive_sdr.intelligence.adaptive_multimedia import (
    MANIFEST, MediaAssembler, ReplaySchedule, choose_context, held_out_groups,
    load_verified, packetize, run_experiment, sample_media, transfer)
from adaptive_sdr.intelligence.adaptive_rate import IntelligentRateController
from adaptive_sdr.intelligence.channel_features import _sha256
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, groups, write_dataset
from adaptive_sdr.intelligence.threshold_acm import ThresholdController, ThresholdRule
from test_adaptive_rate import bundle_for, profile


def make_bundle(size=8):
    low, high = profile("BPSK", "repetition", size), profile("QPSK", "none", size)
    return bundle_for(ThresholdController((ThresholdRule(low, 0., 55., 10, 10),
                                          ThresholdRule(high, 15., 55., 10, 10))))


def make_groups(size=8):
    config = DatasetConfig(snr_values=(10, 25, 35), scenarios=("awgn",),
                           modulations=("BPSK",), codings=("repetition",),
                           payload_sizes=(size,), repeats=1)
    return tuple(replace(g, split="test") for g in groups(config))


class TestAdaptiveMultimedia(unittest.TestCase):
    def test_in_band_manifest_and_exact_calibrated_lengths(self):
        for size in (1, 8, 32, 128):
            payload = bytes(range(79))
            chunks = packetize("video", payload, size)
            self.assertTrue(all(len(c) == size for c in chunks))
            self.assertEqual(len(chunks), (MANIFEST.size+len(payload)+size-1)//size)
            receiver = MediaAssembler(size)
            self.assertFalse(receiver.accept(1, chunks[0]))
            for i, c in enumerate(chunks):
                self.assertTrue(receiver.accept(i, c))
                self.assertTrue(receiver.accept(i, c))  # duplicate ACK
            self.assertEqual(receiver.recover(), ("video", payload))
            self.assertFalse(receiver.accept(len(chunks), bytes(size)))

    def test_partial_corrupted_manifest_digest_and_padding(self):
        chunks = packetize("image", b"hello", 8)
        receiver = MediaAssembler(8)
        for i, c in enumerate(chunks[:-1]):
            self.assertTrue(receiver.accept(i, c))
        self.assertIsNone(receiver.recover())
        corrupted = bytearray(chunks[-1])
        corrupted[0] ^= 1
        self.assertTrue(receiver.accept(len(chunks)-1, bytes(corrupted)))
        self.assertIsNone(receiver.recover())
        self.assertFalse(receiver.accept(len(chunks)-1, chunks[-1]))
        receiver = MediaAssembler(8)
        for i, c in enumerate(chunks):
            if i == len(chunks)-1:
                self.assertTrue(receiver.accept(i, c[:-1]+b"\x01"))
            else:
                self.assertTrue(receiver.accept(i, c))
        self.assertIsNone(receiver.recover())
        receiver = MediaAssembler(128)
        self.assertFalse(receiver.accept(0, bytes(128)))

    def test_valid_media_formats(self):
        assets = sample_media()
        self.assertEqual(assets["image"][1][:8], b"\x89PNG\r\n\x1a\n")
        with wave.open(io.BytesIO(assets["audio"][1]), "rb") as w:
            self.assertEqual(w.getframerate(), 8000)
            self.assertEqual(w.getnframes(), 400)
            self.assertEqual(len(w.readframes(400)), 400)
        video = assets["video"][1]
        self.assertTrue(video.startswith(b"YUV4MPEG2"))
        self.assertEqual(video.count(b"FRAME\n"), 4)

    def test_context_selection_and_fresh_replay(self):
        gs = make_groups()
        self.assertEqual(choose_context(gs, {(8, 4e6)}), (8, 4e6))
        with self.assertRaisesRegex(ValueError, "calibrated"):
            choose_context(gs, {(32, 4e6)})
        a, b = ReplaySchedule(gs, 5), ReplaySchedule(gs, 5)
        seen = set()
        for _ in range(2*len(gs)):
            i, base, trial = a.next()
            self.assertEqual((i, base, trial), b.next())
            self.assertNotIn(trial.group_id, seen)
            seen.add(trial.group_id)
            self.assertEqual(trial.channel.snr_db, base.channel.snr_db)

    def test_outage_no_fabricated_packets(self):
        gs = tuple(replace(g, channel=replace(g.channel, snr_db=-50)) for g in make_groups())
        ctrl = IntelligentRateController(make_bundle())
        recovered, stats, records = transfer("image", b"abc", ctrl, ReplaySchedule(gs), 8, 4e6, 3)
        self.assertIsNone(recovered)
        self.assertEqual(stats["received_packets"], 0)
        self.assertEqual(stats["tx_attempts"], 0)
        self.assertEqual(stats["no_tx_opportunities"], 3)
        self.assertEqual(len(records), 3)
        self.assertEqual(stats["application_data_goodput_bps"], 0.)

    def test_actual_all_media_transfers_and_retries(self):
        gs = make_groups()
        bad = replace(gs[0], channel=replace(gs[0].channel, snr_db=-50))
        schedule = ReplaySchedule((bad,)+gs)
        ctrl = IntelligentRateController(make_bundle())
        for kind, (_, data) in sample_media().items():
            received, stats, records = transfer(kind, data, ctrl, schedule, 8, 4e6, 8)
            self.assertEqual(received, data)
            self.assertTrue(stats["exact_recovery"])
            self.assertEqual(stats["acked_packets"], stats["expected_packets"])
            self.assertGreater(stats["no_tx_opportunities"], 0)
            self.assertGreater(stats["tx_samples"], 0)
            self.assertLess(stats["probe_inclusive_goodput_bps"], stats["application_data_goodput_bps"])
            self.assertEqual(stats["tx_attempts"]+stats["no_tx_opportunities"], len(records))

    def test_actual_learned_controller_transfer(self):
        from adaptive_sdr.intelligence.decision_tree_acm import train_tree, controller_to_dict
        from adaptive_sdr.intelligence.threshold_acm import read_trials
        from adaptive_sdr.intelligence.acm_learning import evaluate_learned
        from adaptive_sdr.intelligence.model_comparison import choose_acm
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"learned.csv"
            config = DatasetConfig(snr_values=(15, 25, 35), scenarios=("awgn",),
                                   modulations=("BPSK", "QPSK"), codings=("repetition", "none"),
                                   payload_sizes=(32,), repeats=12)
            write_dataset(path, config, "fixture")
            trials = read_trials(path)
            model = train_tree(trials, min_samples_leaf=1)
            selection = choose_acm({"decision_tree:raw":evaluate_learned(model, trials, "validation")}, .9, 3)
            self.assertEqual(selection["selected"], "decision_tree:raw")
            bundle = dict(schema_version=1, model_type="acm_comparison_bundle", selection=selection,
                          models={"decision_tree":{"model":controller_to_dict(model)}})
            c = IntelligentRateController(bundle)
            data = sample_media()["image"][1]
            recovered, stats, _ = transfer("image", data, c, ReplaySchedule(held_out_groups(path)), 32, 4e6)
            self.assertEqual(recovered, data)
            self.assertTrue(stats["exact_recovery"])

    def test_run_provenance_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            datafile = root/"data.csv"
            config = DatasetConfig(snr_values=(15, 25, 35), scenarios=("awgn",),
                                   modulations=("BPSK",), codings=("repetition",),
                                   payload_sizes=(32,), repeats=12)
            write_dataset(datafile, config, "fixture")
            gs = held_out_groups(datafile)
            self.assertTrue(all(g.split == "test" for g in gs))
            comp, inf, rate = (root/d for d in ("comparison", "inference", "adaptive_rate"))
            for d in (comp, inf, rate):
                d.mkdir()
            bundle = make_bundle(32)
            def save(path, data):
                path.write_text(json.dumps(data), encoding="utf-8")
            save(comp/"acm_bundle.json", bundle)
            shared = dict(input_sha256=_sha256(datafile), acm_bundle_sha256=_sha256(comp/"acm_bundle.json"))
            save(comp/"report.json", dict(model_type="ai_model_comparison", **shared,
                                          acm=dict(selection=bundle["selection"])))
            more = dict(comparison_report_sha256=_sha256(comp/"report.json"), selected_acm="threshold")
            (inf/"inference_benchmarks.csv").write_text("fixture", encoding="utf-8")
            save(inf/"report.json", dict(model_type="ai_inference_benchmark", **shared, **more,
                benchmarks_sha256=_sha256(inf/"inference_benchmarks.csv"),
                cases=[dict(task="acm", model="threshold", device="cpu", parity="pass")]))
            (rate/"decisions.csv").write_text("fixture", encoding="utf-8")
            rate_report = dict(model_type="intelligent_adaptive_rate", source="simulation",
                source_split="test", **shared, **more, max_feedback_age_s=.5,
                inference_report_sha256=_sha256(inf/"report.json"),
                decisions_sha256=_sha256(rate/"decisions.csv"))
            save(rate/"report.json", rate_report)
            output = root/"result"
            report = run_experiment(datafile, comp, inf, rate, output, "fixture")
            self.assertTrue(report["all_exact"])
            self.assertEqual(report["packet_bytes"], 32)
            self.assertEqual(report["attempts_sha256"], _sha256(output/"attempts.csv"))
            for kind, (suffix, original) in sample_media().items():
                self.assertEqual((output/(kind+"_received"+suffix)).read_bytes(), original)
            with self.assertRaises(FileExistsError):
                run_experiment(datafile, comp, inf, rate, output, "fixture")
            (rate/"decisions.csv").write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance"):
                load_verified(datafile, comp, inf, rate)


if __name__ == "__main__":
    unittest.main()
