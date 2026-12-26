"""Phase 8.20 — audit saved simulation evidence and cumulative test results.

Read-only checks, no model training, RF access, or unsafe model deserialization.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as ET

from adaptive_sdr.intelligence.adaptive_multimedia import (
    KINDS, MANIFEST, ReplaySchedule, held_out_groups, load_verified)
from adaptive_sdr.intelligence.channel_features import FEATURE_NAMES, _sha256
from adaptive_sdr.intelligence.link_quality import QUALITY_FIELDS
from adaptive_sdr.intelligence.evm_quality import EVM_FIELDS
from adaptive_sdr.intelligence.model_comparison import ACM_READERS, choose_acm

SPLITS = ("train", "validation", "test")
DOMAINS = ("ofdm", "single_carrier")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10)


class Evidence:
    def __init__(self):
        self.files = {}
        self.stages = {}

    def check(self, path, expected=None):
        path = Path(path)
        require(path.is_file(), f"missing artifact: {path}")
        digest = _sha256(path)
        if expected is not None:
            require(digest == expected, f"SHA-256 mismatch: {path}")
        self.files[str(path)] = digest
        return path

    def json(self, path, expected=None):
        return read_json(self.check(path, expected))

    def stage(self, number, description):
        self.stages[str(number)] = description


class Inventory:
    def __init__(self, datasets, runs, evidence):
        self.e = evidence
        self.runs = Path(runs)
        self.reports = []
        self.manifests = []
        self.raw_cache = {}
        for p in self.runs.glob("*/report.json"):
            try:
                self.reports.append((p.parent, read_json(p)))
            except (OSError, ValueError):
                continue
        self.reports.sort(key=lambda x: (x[0]/"report.json").stat().st_mtime_ns, reverse=True)
        for p in Path(datasets).rglob("*.manifest.json"):
            try:
                self.manifests.append((p, read_json(p)))
            except (OSError, ValueError):
                continue
        self.manifests.sort(key=lambda x: x[0].stat().st_mtime_ns, reverse=True)

    def find_report(self, predicate, message):
        found = next(((p, r) for p, r in self.reports if predicate(p, r)), None)
        require(found is not None, message)
        p, r = found
        self.e.check(p/"report.json")
        require(r.get("source") == "simulation" and r.get("source_commit"), f"missing simulation provenance: {p}")
        return p, r

    def report_hash(self, digest, model_type):
        p, r = self.find_report(
            lambda p,r: r.get("model_type") == model_type and _sha256(p/"report.json") == digest,
            f"missing report matching {model_type}: {digest}")
        self.e.check(p/"report.json", digest)
        return p, r

    def named_run(self, name):
        require(isinstance(name, str) and Path(name).name == name and name not in (".", ".."),
                "invalid recorded run name")
        p = self.runs/name
        r = self.e.json(p/"report.json")
        require(r.get("source") == "simulation" and r.get("source_commit"), f"missing simulation provenance: {p}")
        return p, r

    def raw(self, digest):
        if digest in self.raw_cache:
            return self.raw_cache[digest]
        p_m = next(((p, m) for p,m in self.manifests if m.get("sha256") == digest
                    and "config" in m and "rows" in m and "input_sha256" not in m), None)
        require(p_m is not None, f"missing raw dataset manifest for {digest}")
        p, m = p_m
        self.e.check(p)
        data = self.e.check(p.with_name(p.name.removesuffix(".manifest.json")+".csv"), digest)
        require(m.get("source") == "simulation" and m.get("source_commit"), "missing dataset provenance")
        group_info, candidates, rows, successes = {}, {}, Counter(), 0
        with data.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                gid, split = row["group_id"], row["split"]
                context = int(row["payload_bytes"]), float(row["sample_rate"])
                require(split in SPLITS and context[0] > 0 and context[1] > 0, "invalid dataset context")
                info = (split, context)
                require(group_info.setdefault(gid, info) == info, "group leakage or conflicting context")
                rows[split] += 1
                success = int(row["packet_success"])
                require(success in (0,1) and int(row["packet_error"]) == 1-success, "invalid packet outcome")
                successes += success
                key = row["modulation"], row["coding"]
                by_group = candidates.setdefault(gid, {})
                require(key not in by_group, "duplicate native profile outcome")
                by_group[key] = dict(success=success, tx_samples=int(row["tx_samples"]),
                                     offered_bps=float(row["offered_bps"]), code_rate=float(row["code_rate"]))
        require(sum(rows.values()) == m["rows"] and len(group_info) == m["groups"]
                and successes == m["successful_packets"]
                and all(rows[s] == m["split_rows"][s] for s in SPLITS), "dataset manifest counts mismatch")
        by_context = {}
        for gid, info in group_info.items():
            profiles = set(candidates[gid])
            require(profiles == by_context.setdefault(info[1], profiles), "incomplete candidate group")
        result = data, m, group_info, candidates
        self.raw_cache[digest] = result
        return result

    def feature_sidecar(self, features, label):
        match = next(((p,m) for p,m in self.manifests if m.get("feature_names") == list(features)
                      and "input_sha256" in m), None)
        require(match is not None, f"missing {label} sidecar")
        p, m = match
        self.e.check(p)
        data = self.e.check(p.with_name(p.name.removesuffix(".manifest.json")+".csv"), m["sha256"])
        _, raw, groups, _ = self.raw(m["input_sha256"])
        require(m.get("source") == "simulation" and m.get("source_commit")
                and m["input_rows"] == raw["rows"] and m["groups"] == len(groups), f"{label} manifest mismatch")
        seen, count = set(), Counter()
        with data.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            require(set(reader.fieldnames or []) == {"group_id","split",*features}, f"{label} schema mismatch")
            for row in reader:
                gid, split = row["group_id"], row["split"]
                require(gid not in seen and gid in groups and groups[gid][0] == split, f"{label} group split mismatch")
                require(all(math.isfinite(float(row[k])) for k in features), f"{label} nonfinite feature")
                seen.add(gid)
                count[split] += 1
        require(seen == set(groups) and all(count[s] == m["split_rows"][s] for s in SPLITS), f"{label} rows mismatch")
        return str(data)


def check_junit(path, evidence, require_native=False):
    root = ET.parse(evidence.check(path)).getroot()
    cases = list(root.iter("testcase"))
    require(bool(cases), "empty cumulative test result")
    skipped = []
    executed = set()
    skipped_cases = 0
    for c in cases:
        name = c.get("classname", "")+"::"+c.get("name", "")
        require(c.find("failure") is None and c.find("error") is None, f"test failed: {name}")
        skips = c.findall("skipped")
        if skips:
            skipped_cases += 1
            for skip in skips:
                skipped.append(dict(test=name, reason=skip.get("message") or (skip.text or "unspecified").strip()))
        else:
            executed.add(name)
    for module in ("test_foundation", "test_link_dataset", "test_channel_features", "test_link_quality",
                   "test_evm_quality", "test_channel_classifier", "test_modulation_recognition", "test_threshold_acm",
                   "test_decision_tree_acm", "test_random_forest_acm", "test_xgboost_acm",
                   "test_ann_acm", "test_cnn_iq", "test_recurrent_iq", "test_rl_acm",
                   "test_model_comparison", "test_inference_engine", "test_adaptive_rate",
                   "test_adaptive_multimedia", "test_phase8_validation"):
        require(any(module in name for name in executed), f"cumulative suite did not execute {module}")
    if require_native:
        for test in ("test_ann_native_cpu_and_optional_cuda", "test_cnn_native_cpu_and_optional_cuda",
                     "test_rnn_native_cpu_and_optional_cuda"):
            require(any(name.endswith("::"+test) for name in executed), f"AI native test missing: {test}")

    # pytest 9 may count successful subtests in the suite aggregate without
    # emitting separate testcase elements (pytest issue #13876, PR #15236).
    # Only the itemized top-level cases establish named test coverage.
    # An aggregate surplus is reported, never added to the pass count.
    suites = list(root.iter("testsuite"))
    require(suites and all(s.find("testsuite") is None for s in suites)
            and sum(len(s.findall("testcase")) for s in suites) == len(cases),
            "invalid JUnit suite structure")
    declared_tests = declared_skips = 0
    for suite in suites:
        totals = {key: int(suite.attrib[key]) for key in ("tests", "skipped", "errors", "failures")}
        nodes = suite.findall("testcase")
        skip_events = sum(len(node.findall("skipped")) for node in nodes)
        passed_nodes = sum(node.find("skipped") is None for node in nodes)
        require(all(v >= 0 for v in totals.values()) and
                totals["errors"] == totals["failures"] == 0,
                "JUnit aggregate reports failure/error or invalid counts")
        require(totals["tests"] >= len(nodes) and totals["skipped"] == skip_events
                and totals["tests"] - totals["skipped"] >= passed_nodes,
                "JUnit aggregate counts mismatch: "
                f"declared tests={totals['tests']}, testcase nodes={len(nodes)}, "
                f"declared skips={totals['skipped']}, skip elements={skip_events}")
        declared_tests += totals["tests"]
        declared_skips += totals["skipped"]
    surplus = declared_tests-len(cases)
    return dict(tests=len(cases), passed=len(cases)-skipped_cases, skipped=skipped_cases,
                skip_details=skipped, junit_declared_tests=declared_tests,
                junit_declared_skips=declared_skips, junit_unitemized_reports=surplus,
                junit_count_note=("Aggregate includes reports without individual testcase nodes; "
                                  "only itemized cases counted as passed/skipped."
                                  if surplus else "Aggregate and itemized testcase counts agree."))


def check_runtime(evidence_dir, evidence):
    base = Path(evidence_dir)
    results = {}
    for name in ("asdr-sdr", "asdr-ai"):
        text = evidence.check(base/(name+".pip-check.txt")).read_text(encoding="utf-8-sig")
        require("No broken requirements found." in text, f"dependency check failed or missing: {name}")
        results[name] = check_junit(base/(name+".junit.xml"), evidence, require_native=name=="asdr-ai")
    gpu = evidence.json(base/"cuda-check.json")
    require(gpu.get("cuda_available") is True and gpu.get("computation_pass") is True
            and gpu.get("gpu") and gpu.get("torch") and gpu.get("cuda"), "GPU runtime evidence failed")
    return results, gpu


def check_independent_runs(inventory):
    e = inventory.e
    for features, label, number in ((FEATURE_NAMES, "channel features", 3),
                                    (QUALITY_FIELDS, "SNR/SINR", 4),
                                    (EVM_FIELDS, "EVM", 5)):
        e.stage(number, inventory.feature_sidecar(features, label))
    p, r = inventory.find_report(lambda p,r: (p/"model.json").is_file() and
                                  (p/"observations.csv").is_file() and
                                  r.get("interpretation") == "scenario preset classification, not unique physical impairment identification",
                                  "missing channel classifier report")
    e.check(p/"observations.csv", r["dataset_sha256"])
    model = e.json(p/"model.json", r["model_sha256"])
    require(model.get("model_type") == "standardized_logistic_regression" and set(r["splits"]) == set(SPLITS),
            "channel classifier evidence invalid")
    e.stage(6, str(p))
    amr = {}
    for domain in DOMAINS:
        p, r = inventory.find_report(lambda p,r: r.get("model_type")=="ExtraTreesClassifier"
                                     and r.get("domain")==domain, f"missing classical AMR run: {domain}")
        e.check(p/"observations.csv", r["dataset_sha256"])
        e.check(p/"model.joblib", r["model_sha256"])  # hash only, never deserialize
        require(set(r["splits"]) == set(SPLITS), "classical AMR split evidence invalid")
        amr[domain] = str(p)
    e.stage(7, amr)
    p, r = inventory.find_report(lambda p,r: (p/"thresholds.json").is_file() and r.get("fit_split")=="train",
                                  "missing threshold ACM run")
    inventory.raw(r["input_sha256"])
    e.check(p/"thresholds.json", r["model_sha256"])
    e.check(p/"decisions.csv")
    e.stage(8, str(p))


def check_comparison(inventory, comparison, cp, bundle, data_hash):
    e = inventory.e
    require(cp.get("selection_split") == cp.get("calibration_split") == "validation"
            and cp.get("test_used_for_selection") is False, "invalid comparison split policy")
    selection = bundle["selection"]
    actual = choose_acm(cp["acm"]["validation"], selection["target_success"], selection["min_validation_attempts"])
    require(actual == selection == cp["acm"]["selection"], "ACM validation selection mismatch")
    variants = {"threshold", *(name+":"+mode for name in ACM_READERS for mode in ("raw","calibrated"))}
    require(set(cp["acm"]["validation"]) == set(cp["acm"]["test"]) == variants, "missing ACM comparison variants")
    require(set(bundle["models"]) == set(ACM_READERS), "missing frozen ACM models")
    for name, number in (("decision_tree",9), ("random_forest",10), ("xgboost",11),
                         ("ann",12), ("rl",15)):
        info = cp["acm"]["models"][name]
        p, r = inventory.named_run(info["source_run"])
        require(r.get("input_sha256") == data_hash and r.get("fit_split") == "train" and
                r.get("model_sha256") == info["model_sha256"] and r.get("source_commit") == info["source_commit"],
                f"{name} training provenance mismatch")
        model = e.json(p/"model.json", info["model_sha256"])
        require(model.get("model_type") == ACM_READERS[name][0]
                and model == bundle["models"][name]["model"], f"{name} frozen model mismatch")
        e.check(p/"decisions.csv", r.get("decisions_sha256"))
        if name == "xgboost":
            e.check(p/"native_xgboost.json", r["native_model_sha256"])
        e.stage(number, str(p))
    cnn_paths, rnn_paths = {}, {}
    for domain in DOMAINS:
        info = cp["amr"][domain]
        cnn, cr = inventory.named_run(info["source_cnn_run"])
        rnn, rr = inventory.named_run(info["source_recurrent_run"])
        hashes = info["model_hashes"]
        require(cr.get("model_type") == "iq_cnn" and rr.get("model_type") == "iq_recurrent_comparison"
                and cr.get("domain") == rr.get("domain") == domain and cr.get("fit_split") == rr.get("fit_split") == "train"
                and cr["dataset_sha256"] == rr["input_dataset_sha256"] == info["dataset_sha256"]
                and cr["model_sha256"] == rr["input_cnn_sha256"] == hashes["cnn"]
                and rr["input_report_sha256"] == _sha256(cnn/"report.json"), f"{domain} IQ provenance mismatch")
        e.check(cnn/"iq_observations.npz", cr["dataset_sha256"])
        neural = {"cnn": e.json(cnn/"model.json", hashes["cnn"])}
        e.check(cnn/"decisions.csv", cr["decisions_sha256"])
        for name in ("lstm", "gru"):
            require(rr["models"][name]["model_sha256"] == hashes[name], f"{domain} recurrent hash mismatch")
            neural[name] = e.json(rnn/(name+"_model.json"), hashes[name])
        e.check(rnn/"decisions.csv", rr["decisions_sha256"])
        b = e.json(comparison/("amr_"+domain+"_selection.json"), cp["amr_selection_sha256"][domain])
        require(info["selection_split"] == "validation" and b["selected"] == info["selected"] and b["domain"] == domain,
                f"{domain} AMR selection mismatch")
        rank = sorted(("extra_trees","cnn","lstm","gru"),
                      key=lambda k:(-info["validation"][k]["calibrated"]["end_to_end_correct"],
                      -(info["validation"][k]["calibrated"]["macro_f1"] or 0.),
                      (info["validation"][k]["calibrated"]["probability"]["log_loss"]
                       if info["validation"][k]["calibrated"]["probability"]["log_loss"] is not None else math.inf)))
        require(rank == info["validation_rank"] and (b["selected"] is None or b["selected"] == rank[0]),
                f"{domain} AMR ranking mismatch")
        if b["selected"] is not None:
            require(b["calibrator"] == info["calibration"][b["selected"]]["parameters"],
                    f"{domain} calibration mismatch")
        if b["selected"] in neural:
            require(b["model"] == neural[b["selected"]], f"{domain} frozen neural model mismatch")
        cnn_paths[domain], rnn_paths[domain] = str(cnn), str(rnn)
    e.stage(13, cnn_paths)
    e.stage(14, rnn_paths)
    e.check(comparison/"comparison.csv", cp["comparison_sha256"])
    e.stage(16, str(comparison))


def check_inference(inference, ip, cp, evidence):
    evidence.check(inference/"inference_benchmarks.csv", ip["benchmarks_sha256"])
    require(ip.get("source_split") == "test" and ip.get("cuda_tested") is True
            and ip.get("gpu") and ip.get("cuda"), "CUDA inference benchmark evidence missing")
    require(ip["amr_selection_sha256"] == cp["amr_selection_sha256"]
            and ip["selected_amr"] == {d:cp["amr"][d]["selected"] for d in DOMAINS},
            "AMR inference selection provenance mismatch")
    cases = ip["cases"]
    require(bool(cases) and all(c["parity"] == "pass" and float(c["items_per_second"]) > 0
                and math.isfinite(float(c["items_per_second"])) for c in cases), "invalid inference cases")
    keys = {(c["task"], c["domain"], c["model"], c["device"]) for c in cases}
    for variant in cp["acm"]["test"]:
        require(("acm","link",variant,"cpu") in keys, f"missing CPU ACM parity: {variant}")
        if variant.startswith("ann:"):
            require(("acm","link",variant,"cuda") in keys, f"missing CUDA ANN parity: {variant}")
    for domain in DOMAINS:
        for model in ("cnn","lstm","gru"):
            for device in ("cpu","cuda"):
                require(("amr",domain,model,device) in keys, f"missing {device} {domain} {model} parity")
        selected = ip["selected_amr"][domain]
        if selected is not None:
            require(("amr",domain,selected,"cpu") in keys, "missing selected AMR parity")
    with (inference/"inference_benchmarks.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(cases) and all(row["parity"]=="pass" for row in rows), "inference CSV mismatch")
    evidence.stage(17, dict(run=str(inference), cases=len(cases), gpu=ip["gpu"]))


def check_rate(rate, rp, cp, raw, evidence):
    _, _, groups, candidates = raw
    expected = {gid for gid, info in groups.items() if info[0]=="test"}
    seen, profiles = set(), Counter()
    attempted = delivered = recorded = 0
    total_goodput = 0.
    evidence.check(rate/"decisions.csv", rp["decisions_sha256"])
    with (rate/"decisions.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gid = row["group_id"]
            require(gid in expected and gid not in seen, "rate decision not in unique held-out group")
            seen.add(gid)
            require((int(row["payload_bytes"]), float(row["sample_rate"])) == groups[gid][1],
                    "rate decision context mismatch")
            require(row["model"] == (rp["selected_acm"] or ""), "rate decision model mismatch")
            ack = int(row["delivered"])
            ref = int(row["recorded_success"])
            require(ack in (0,1) and ref in (0,1), "invalid rate outcome")
            if row["modulation"]:
                key = row["modulation"], row["coding"]
                p = candidates[gid].get(key)
                require(p is not None and row["reason"]=="selected" and ref == p["success"]
                        and int(row["tx_samples"]) == p["tx_samples"] and close(row["offered_bps"],p["offered_bps"])
                        and close(row["code_rate"],p["code_rate"]), "invalid rate selected profile")
                profiles[":".join(key)] += 1
                attempted += 1
                delivered += ack
                recorded += ref
                total_goodput += ref*p["offered_bps"]
            else:
                require(ack == ref == 0 and int(row["tx_samples"]) == 0, "outage produced a packet")
    require(seen == expected, "rate decisions incomplete")
    m = rp["metrics"]
    previous = cp["acm"]["test"][rp["selected_acm"]]
    require(len(seen) == m["groups"] == previous["groups"]
            and attempted == m["attempted"] == previous["attempted"]
            and m["outages"] == len(seen)-attempted
            and delivered == m["delivered"]
            and recorded == m["reference_recorded_delivered"] == previous["delivered"]
            and dict(profiles) == m["profile_counts"] == previous["profile_counts"]
            and close(total_goodput/len(seen), m["reference_mean_group_goodput_bps"])
            and close(total_goodput/len(seen), previous["mean_group_goodput_bps"]),
            "rate summary disagrees with records or frozen comparison")
    evidence.stage(18, dict(run=str(rate), attempted=attempted, delivered=delivered, outages=m["outages"]))


def check_multimedia(path, mp, raw, evidence):
    data, _, groups, candidates = raw
    require(mp["source"] == "simulation" and mp["source_split"] == "test_channel_parameters"
            and mp["all_exact"] is True and mp["manifest_bytes"] == MANIFEST.size,
            "multimedia simulation incomplete or invalid manifest")
    context = (mp["packet_bytes"], mp["sample_rate"])
    schedule = ReplaySchedule(tuple(g for g in held_out_groups(data)
                                   if (g.payload_bytes,g.channel.sample_rate)==context), mp["seed"])
    require(mp["held_out_groups"] == len(schedule.groups), "multimedia channel schedule mismatch")
    media = {m["media"]:m for m in mp["media"]}
    require(len(mp["media"]) == 3 and set(media) == set(KINDS), "missing multimedia session")
    state = {k:dict(sequence=0, opportunity=1, tx=0, missed=0, withheld=0, samples=0,
                    probes=0, profiles=Counter(), reasons=Counter()) for k in media}
    evidence.check(path/"attempts.csv", mp["attempts_sha256"])
    with (path/"attempts.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            kind = row["media"]
            require(kind in state, "unknown media trace")
            s = state[kind]
            i, base, trial = schedule.next()
            require(int(row["feedback_sequence"])==i and row["source_group"]==base.group_id
                    and row["trial_group"]==trial.group_id and row["scenario"]==base.scenario,
                    "multimedia channel schedule trace mismatch")
            require(int(row["frame_sequence"])==s["sequence"] and int(row["opportunity"])==s["opportunity"]
                    and s["opportunity"] <= mp["max_opportunities_per_packet"], "invalid stop-and-wait trace")
            tx, probe, ack = int(row["tx_samples"]), int(row["probe_samples"]), int(row["ack"])
            require(ack in (0,1) and probe>0 and tx>=0, "invalid multimedia trace counters")
            s["probes"] += probe
            s["reasons"][row["reason"]] += 1
            if tx:
                key = row["modulation"], row["coding"]
                p = candidates[base.group_id].get(key)
                require(p and row["reason"]=="selected" and tx==p["tx_samples"]
                        and close(row["offered_bps"],p["offered_bps"]) and close(row["code_rate"],p["code_rate"]),
                        "invalid multimedia selected profile")
                s["tx"]+=1
                s["missed"]+=1-ack
                s["samples"]+=tx
                s["profiles"][":".join(key)]+=1
            else:
                require(not ack and not row["modulation"], "withheld multimedia opportunity produced ACK")
                s["withheld"]+=1
            if ack:
                s["sequence"]+=1
                s["opportunity"]=1
            else:
                s["opportunity"]+=1
    for kind, m in media.items():
        suffix = m["extension"]
        require(re.fullmatch(r"\.[a-z0-9]{1,9}", suffix) is not None, "invalid media extension")
        source = evidence.check(path/(kind+"_source"+suffix), m["source_sha256"])
        recovered = evidence.check(path/(kind+"_received"+suffix), m["recovered_sha256"])
        require(m["exact_recovery"] is True and source.stat().st_size==recovered.stat().st_size
                ==m["source_bytes"]==m["recovered_bytes"] and m["source_sha256"]==m["recovered_sha256"],
                f"{kind} exact file integrity failed")
        s=state[kind]
        n=(MANIFEST.size+m["source_bytes"]+context[0]-1)//context[0]
        require(n==m["expected_packets"]==m["received_packets"]==m["acked_packets"]==s["sequence"]
                and s["opportunity"]==1 and s["tx"]==m["tx_attempts"] and s["missed"]==m["failed_tx_attempts"]
                and s["withheld"]==m["no_tx_opportunities"] and s["tx"]+s["withheld"]==m["sounding_opportunities"]
                and s["samples"]==m["tx_samples"] and s["probes"]==m["probe_samples"]
                and dict(s["profiles"])==m["profile_counts"] and dict(s["reasons"])==m["decision_reasons"],
                f"{kind} packet summary mismatch")
        require(close(m["application_data_goodput_bps"], 8*m["source_bytes"]*context[1]/s["samples"])
                and close(m["probe_inclusive_goodput_bps"], 8*m["source_bytes"]*context[1]/(s["samples"]+s["probes"])),
                f"{kind} goodput mismatch")
    evidence.stage(19, dict(run=str(path), exact_media=list(media),
                            packets=sum(m["acked_packets"] for m in media.values())))


def run_validation(datasets_root, runs_root, multimedia_run, evidence_dir, output, source_commit):
    dest = Path(output)
    require(not dest.exists(), "validation output exists; choose a new path")
    e = Evidence()
    runtime, gpu = check_runtime(evidence_dir, e)
    e.stage(1, dict(dependency_checks="pass", cuda_check="pass"))
    inventory = Inventory(datasets_root, runs_root, e)
    multimedia = Path(multimedia_run)
    mp = e.json(multimedia/"report.json")
    require(mp.get("model_type")=="ai_adaptive_multimedia" and mp.get("source_commit"),
            "invalid multimedia report")
    rate, rp = inventory.report_hash(mp["adaptive_rate_report_sha256"], "intelligent_adaptive_rate")
    inference, ip = inventory.report_hash(mp["inference_report_sha256"], "ai_inference_benchmark")
    comparison, cp = inventory.report_hash(mp["comparison_report_sha256"], "ai_model_comparison")
    raw = inventory.raw(mp["input_sha256"])
    bundle, _, _, hashes = load_verified(raw[0], comparison, inference, rate)
    require(all(mp.get(k)==v for k,v in hashes.items())
            and mp["selected_acm"] == bundle["selection"]["selected"], "multimedia chain mismatch")
    e.check(comparison/"acm_bundle.json", hashes["acm_bundle_sha256"])
    require(set(info[0] for info in raw[2].values()) == set(SPLITS), "reference dataset split missing")
    e.stage(2, dict(dataset=str(raw[0]), rows=raw[1]["rows"], groups=raw[1]["groups"]))
    check_independent_runs(inventory)
    check_comparison(inventory, comparison, cp, bundle, hashes["input_sha256"])
    check_inference(inference, ip, cp, e)
    check_rate(rate, rp, cp, raw, e)
    check_multimedia(multimedia, mp, raw, e)
    require(set(e.stages)=={str(n) for n in range(1,20)}, "incomplete milestone evidence")
    e.stage(20, "cumulative artifact and software audit passed")
    report = dict(model_type="phase8_final_validation", status="PASS", source="simulation",
                  source_commit=source_commit, selected_acm=bundle["selection"]["selected"],
                  selected_amr=ip["selected_amr"], milestones=e.stages, runtime=runtime,
                  gpu=gpu, verified_artifacts=e.files, hardware_validated=False,
                  limitations=["saved artifact audit; no retraining", "local simulation only",
                               "no RF or live-stream validation", "hash checks are not signatures"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets-root", default="datasets")
    p.add_argument("--runs-root", default="results/runs")
    p.add_argument("--multimedia-run", required=True)
    p.add_argument("--evidence-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source-commit")
    args = p.parse_args(argv)
    commit = args.source_commit or subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    result = run_validation(args.datasets_root,args.runs_root,args.multimedia_run,
                            args.evidence_dir,args.output,commit)
    print(json.dumps({k:result[k] for k in ("status","selected_acm","selected_amr","milestones","gpu")}, indent=2))
    for name,r in result["runtime"].items():
        print(f"{name}: {r['passed']} itemized passed, {r['skipped']} itemized skipped")
        if r["junit_unitemized_reports"]:
            print(f"  JUnit aggregate: {r['junit_declared_tests']} reports; "
                  f"{r['junit_unitemized_reports']} not individually itemized")
    print(f"Verified artifacts: {len(result['verified_artifacts'])}")
    print("PHASE 0 TO 8 CUMULATIVE VERIFICATION: PASS")
    print("PHASE 8 SOFTWARE VALIDATION: COMPLETE")


if __name__ == "__main__":
    main()
