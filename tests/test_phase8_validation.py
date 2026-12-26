"""Audit tests use real small PHY/transfer runs with synthetic prior-model evidence.

The latter is only an audit fixture, not proof of actual neural training/GPU.
"""
from dataclasses import asdict
import csv
import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree as ET

from adaptive_sdr.intelligence.adaptive_multimedia import run_experiment as multimedia_run
from adaptive_sdr.intelligence.adaptive_rate import run_experiment as rate_run
from adaptive_sdr.intelligence.channel_features import _sha256, write_feature_dataset
from adaptive_sdr.intelligence.evm_quality import write_evm_dataset
from adaptive_sdr.intelligence.link_quality import write_quality_dataset
from adaptive_sdr.intelligence.link_dataset import DatasetConfig, write_dataset
from adaptive_sdr.intelligence.model_comparison import ACM_READERS, choose_acm
from adaptive_sdr.intelligence.phase8_validation import (
    DOMAINS, Evidence, Inventory, check_junit, run_validation)
from adaptive_sdr.intelligence.threshold_acm import (
    calibrate_thresholds, evaluate_controller, read_trials)

MODULES = ("test_foundation", "test_link_dataset", "test_channel_features",
           "test_link_quality", "test_evm_quality", "test_channel_classifier",
           "test_modulation_recognition", "test_threshold_acm", "test_decision_tree_acm",
           "test_random_forest_acm", "test_xgboost_acm", "test_ann_acm", "test_cnn_iq",
           "test_recurrent_iq", "test_rl_acm", "test_model_comparison", "test_inference_engine",
           "test_adaptive_rate", "test_adaptive_multimedia", "test_phase8_validation")


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return _sha256(path)


def file(path, data="fixture"):
    path.write_text(data, encoding="utf-8")
    return _sha256(path)


def junit(path, skip_native=False):
    suite = ET.Element("testsuite")
    for module in MODULES:
        ET.SubElement(suite, "testcase", classname=module, name="test_fixture")
    for k in ("ann","cnn","rnn"):
        t = ET.SubElement(suite, "testcase", classname="test_inference_engine.TestNativeInference",
                          name="test_"+k+"_native_cpu_and_optional_cuda")
        if skip_native:
            ET.SubElement(t, "skipped", message="optional torch missing")
    suite.attrib.update(tests=str(len(suite)), failures="0", errors="0",
                        skipped="3" if skip_native else "0")
    ET.ElementTree(suite).write(path, encoding="utf-8")


def fixture(root):
    datasets, runs, env = (root/x for x in ("datasets","runs","evidence"))
    for d in (datasets,runs,env):
        d.mkdir()
    def directory(name):
        d = runs/name
        d.mkdir()
        return d
    sim = dict(source="simulation", source_commit="fixture")
    csv_path = datasets/"raw.csv"
    cfg = DatasetConfig(snr_values=(15,25,35), scenarios=("awgn",),
                        modulations=("BPSK","QPSK"), codings=("none","repetition"),
                        payload_sizes=(32,), repeats=12)
    write_dataset(csv_path,cfg,"fixture")
    for name, writer in (("features",write_feature_dataset),
                         ("quality",write_quality_dataset),("evm",write_evm_dataset)):
        writer(csv_path,datasets/(name+".csv"),"fixture")
    rows = read_trials(csv_path)
    data_hash = _sha256(csv_path)
    threshold = calibrate_thresholds(rows, min_samples=1)
    def metrics(split):
        m=evaluate_controller(threshold,rows,split)
        m.pop("decisions")
        return m
    validation, test = {"threshold":metrics("validation")}, {"threshold":metrics("test")}
    # Distinct synthetic ineligible competitors; real threshold metrics above.
    for model in ACM_READERS:
        for mode in ("raw","calibrated"):
            key=model+":"+mode
            validation[key]=dict(validation["threshold"], attempted=0, delivered=0,
                                 attempted_success_rate=None, delivery_rate=0., mean_group_goodput_bps=0.)
            test[key]=dict(test["threshold"], attempted=0, delivered=0)
    selection=choose_acm(validation,.9,3)
    assert selection["selected"]=="threshold"
    p = directory("threshold")
    save(p/"report.json",dict(**sim,input_sha256=data_hash,fit_split="train",
                             model_sha256=save(p/"thresholds.json",threshold.to_dict())))
    file(p/"decisions.csv")
    p=directory("classifier")
    save(p/"report.json",dict(**sim,interpretation="scenario preset classification, not unique physical impairment identification",
        dataset_sha256=file(p/"observations.csv"),model_sha256=save(p/"model.json",{"model_type":"standardized_logistic_regression"}),
        splits={k:{} for k in ("train","validation","test")}))
    models={}
    info={}
    profiles=[asdict(p) for p in sorted({r.profile for r in rows},key=lambda p:p.key)]
    for name,(model_type,_) in ACM_READERS.items():
        p=directory(name)
        model={"model_type":model_type,"profiles":profiles}
        models[name]=dict(model=model)
        digest=save(p/"model.json",model)
        report=dict(**sim,input_sha256=data_hash,fit_split="train",model_sha256=digest)
        file(p/"decisions.csv")
        if name=="xgboost":
            report["native_model_sha256"]=file(p/"native_xgboost.json")
        save(p/"report.json",report)
        info[name]=dict(source_run=name,source_commit="fixture",model_sha256=digest)
    comp=directory("comparison")
    bundle=dict(schema_version=1,model_type="acm_comparison_bundle",threshold=threshold.to_dict(),
                models=models,selection=selection)
    bundle_hash=save(comp/"acm_bundle.json",bundle)
    amr, amr_hashes = {}, {}
    for domain in DOMAINS:
        p=directory("amr_"+domain)
        save(p/"report.json",dict(**sim,model_type="ExtraTreesClassifier",domain=domain,
                                 dataset_sha256=file(p/"observations.csv"),model_sha256=file(p/"model.joblib"),
                                 splits={k:{} for k in ("train","validation","test")}))
        cnn, rnn=directory("cnn_"+domain),directory("rnn_"+domain)
        iq_hash=file(cnn/"iq_observations.npz")
        hashes={"cnn":save(cnn/"model.json",{"fixture":"cnn"})}
        save(cnn/"report.json",dict(**sim,model_type="iq_cnn",domain=domain,fit_split="train",
             dataset_sha256=iq_hash,model_sha256=hashes["cnn"],decisions_sha256=file(cnn/"decisions.csv")))
        for name in ("lstm","gru"):
            hashes[name]=save(rnn/(name+"_model.json"),{"fixture":name})
        save(rnn/"report.json",dict(**sim,model_type="iq_recurrent_comparison",domain=domain,fit_split="train",
            input_dataset_sha256=iq_hash,input_cnn_sha256=hashes["cnn"],input_report_sha256=_sha256(cnn/"report.json"),
            models={k:dict(model_sha256=hashes[k]) for k in ("lstm","gru")},decisions_sha256=file(rnn/"decisions.csv")))
        ranking=["extra_trees","cnn","lstm","gru"]
        calibration={k:dict(parameters={}) for k in ranking}
        amr[domain]=dict(source_cnn_run=cnn.name,source_recurrent_run=rnn.name,dataset_sha256=iq_hash,
            model_hashes=hashes,selection_split="validation",selected="extra_trees",validation_rank=ranking,
            calibration=calibration,validation={k:dict(calibrated=dict(end_to_end_correct=1.-i/4,
                macro_f1=1.-i/4,probability=dict(log_loss=.1+i))) for i,k in enumerate(ranking)})
        amr_hashes[domain]=save(comp/("amr_"+domain+"_selection.json"),
                                dict(selected="extra_trees",domain=domain,calibrator={}))
    cp=dict(**sim,model_type="ai_model_comparison",input_sha256=data_hash,acm_bundle_sha256=bundle_hash,
            selection_split="validation",calibration_split="validation",test_used_for_selection=False,
            acm=dict(selection=selection,validation=validation,test=test,models=info),amr=amr,
            amr_selection_sha256=amr_hashes,comparison_sha256=file(comp/"comparison.csv"))
    cp_hash=save(comp/"report.json",cp)
    inf=directory("inference")
    cases=[]
    for variant in test:
        for device in (("cpu","cuda") if variant.startswith("ann:") else ("cpu",)):
            cases.append(dict(task="acm",domain="link",model=variant,device=device,parity="pass",items_per_second=1.))
    for domain in DOMAINS:
        for model in ("extra_trees","cnn","lstm","gru"):
            for device in (("cpu",) if model=="extra_trees" else ("cpu","cuda")):
                cases.append(dict(task="amr",domain=domain,model=model,device=device,parity="pass",items_per_second=1.))
    with (inf/"inference_benchmarks.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=tuple(cases[0]))
        w.writeheader()
        w.writerows(cases)
    save(inf/"report.json",dict(**sim,model_type="ai_inference_benchmark",input_sha256=data_hash,
        acm_bundle_sha256=bundle_hash,comparison_report_sha256=cp_hash,selected_acm="threshold",
        source_split="test",cuda_tested=True,gpu="fixture GPU",cuda="fixture",cases=cases,
        amr_selection_sha256=amr_hashes,selected_amr={d:"extra_trees" for d in DOMAINS},
        benchmarks_sha256=_sha256(inf/"inference_benchmarks.csv")))
    # Real waveform replay and complete multimedia transfer.
    rate=runs/"rate"
    rate_run(csv_path,comp,inf,rate,"fixture")
    media=runs/"multimedia"
    result=multimedia_run(csv_path,comp,inf,rate,media,"fixture")
    assert result["all_exact"]
    for name in ("asdr-sdr","asdr-ai"):
        file(env/(name+".pip-check.txt"),"No broken requirements found.\n")
        junit(env/(name+".junit.xml"),skip_native=name=="asdr-sdr")
    save(env/"cuda-check.json",dict(cuda_available=True,computation_pass=True,torch="fixture",gpu="fixture",cuda="fixture"))
    return datasets,runs,media,env


class TestPhase8Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        cls.datasets,cls.runs,cls.media,cls.env=fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def verify(self, suffix):
        return run_validation(self.datasets,self.runs,self.media,self.env,self.root/(suffix+".json"),"fixture")

    def test_full_chain_audit(self):
        r=self.verify("complete")
        self.assertEqual(r["status"],"PASS")
        self.assertEqual(len(r["milestones"]),20)
        self.assertFalse(r["hardware_validated"])
        self.assertEqual(r["runtime"]["asdr-sdr"]["skipped"],3)
        self.assertEqual(r["runtime"]["asdr-ai"]["skipped"],0)
        self.assertGreater(len(r["verified_artifacts"]),40)
        with self.assertRaisesRegex(ValueError,"output exists"):
            self.verify("complete")

    def test_tampered_received_file_rejected(self):
        path=self.media/"image_received.png"
        original=path.read_bytes()
        try:
            path.write_bytes(original+b"x")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                self.verify("tampered")
        finally:
            path.write_bytes(original)

    def test_semantically_wrong_trace_rejected_even_if_rehashed(self):
        path, report=self.media/"attempts.csv",self.media/"report.json"
        original, original_report=path.read_bytes(),report.read_bytes()
        try:
            with path.open(newline="",encoding="utf-8") as f:
                rows=list(csv.DictReader(f))
            rows[0]["frame_sequence"]="99"
            with path.open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            doc=json.loads(original_report)
            doc["attempts_sha256"]=_sha256(path)
            save(report,doc)
            with self.assertRaisesRegex(ValueError,"stop-and-wait"):
                self.verify("invalid_trace")
        finally:
            path.write_bytes(original)
            report.write_bytes(original_report)

    def test_dataset_hash_and_feature_group_counts(self):
        path=self.datasets/"features.csv"
        original=path.read_bytes()
        try:
            path.write_bytes(original+b"x")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                self.verify("invalid_feature")
        finally:
            path.write_bytes(original)

    def test_pytest_subtest_aggregate_surplus_counted_separately(self):
        path = self.root/"subtest-surplus.junit.xml"
        junit(path)
        suite = ET.parse(path).getroot()
        n = int(suite.attrib["tests"])
        suite.attrib["tests"] = str(n+8)
        ET.ElementTree(suite).write(path)
        result = check_junit(path, Evidence(), require_native=True)
        self.assertEqual(result["tests"], n)
        self.assertEqual(result["passed"], n)
        self.assertEqual(result["junit_declared_tests"], n+8)
        self.assertEqual(result["junit_unitemized_reports"], 8)

    def test_junit_surplus_does_not_hide_failures_or_bad_counts(self):
        path = self.root/"subtest-invalid.junit.xml"
        junit(path, skip_native=True)
        original = path.read_bytes()
        for attr, value, message in (
                ("tests", "1", "counts mismatch"),
                ("skipped", "4", "counts mismatch"),
                ("failures", "1", "failure/error"),
                ("errors", "1", "failure/error")):
            with self.subTest(attribute=attr):
                suite = ET.fromstring(original)
                suite.attrib["tests"] = str(int(suite.attrib["tests"])+8)
                suite.attrib[attr] = value
                ET.ElementTree(suite).write(path)
                with self.assertRaisesRegex(ValueError, message):
                    check_junit(path, Evidence())
        suite = ET.fromstring(original)
        suite.attrib["tests"] = str(int(suite.attrib["tests"])+8)
        ET.SubElement(suite[0], "failure", message="failed subtest")
        ET.ElementTree(suite).write(path)
        with self.assertRaisesRegex(ValueError, "test failed"):
            check_junit(path, Evidence())

    def test_multiple_skipped_subtests_not_counted_as_passes(self):
        path = self.root/"subtest-skips.junit.xml"
        junit(path)
        suite = ET.parse(path).getroot()
        ET.SubElement(suite[0], "skipped", message="subtest one")
        ET.SubElement(suite[0], "skipped", message="subtest two")
        # Retain another executed test from the same required module.
        ET.SubElement(suite, "testcase", classname=MODULES[0], name="test_other")
        suite.attrib["tests"] = str(len(suite)+2)
        suite.attrib["skipped"] = "2"
        ET.ElementTree(suite).write(path)
        result = check_junit(path, Evidence(), require_native=True)
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(len(result["skip_details"]), 2)
        self.assertEqual(result["junit_declared_skips"], 2)
        self.assertEqual(result["passed"], len(suite)-1)

    def test_missing_or_failed_tests_and_gpu_evidence(self):
        path=self.env/"asdr-ai.junit.xml"
        original=path.read_bytes()
        try:
            junit(path,skip_native=True)
            with self.assertRaisesRegex(ValueError,"AI native test missing"):
                self.verify("native_skip")
            root=ET.fromstring(original)
            ET.SubElement(root[0],"failure")
            ET.ElementTree(root).write(path)
            with self.assertRaisesRegex(ValueError,"test failed"):
                self.verify("failed_test")
        finally:
            path.write_bytes(original)


if __name__=="__main__":
    unittest.main()
