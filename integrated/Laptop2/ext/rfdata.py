"""Build a training set from REAL feedback reports and evaluate a candidate AI model.

Collect on Laptop 1:  $env:ASDR_DATASET="C:\\sdr_data\\rf.jsonl"   then transmit as usual.
Train:                python -m ext.rfdata rf.jsonl candidate.json
The shipped asdr_ai_model.json is never overwritten. 64-QAM trees are copied unchanged.
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np

MODS = ("BPSK", "QPSK", "16QAM")


def record(path, report, **context):
    """Append one measured report. Never interrupts a transfer."""
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), **context, "report": report}) + "\n")
    except (OSError, TypeError, ValueError) as exc:
        print(f"[DATASET] not recorded: {exc}", flush=True)


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def examples(rows):
    """Features from the report BEFORE a data round; label from that round's measured packet success."""
    out, previous = [], {}
    for r in rows:
        rep, run = r["report"], r.get("run")
        data = rep.get("data") or {}
        before = previous.get(run)
        if before and before.get("frame_seq") != rep.get("frame_seq") and data.get("slots") and data.get("mod") in MODS and rep.get("frame_seq") == r.get("sent_seq"):
            out.append((run, before, data["mod"], int(data["ok"] / data["slots"] >= 0.9), rep.get("kind")))
        previous[run] = rep
    return out


def to_csv(rows, path):
    keys = ["time", "run", "freq", "gain", "rate", "mod", "snr_db", "cfo_hz", "per", "throughput_bps"]
    keys += [f"{n}_{m}" for m in MODS for n in ("evm_snr_db", "ber", "sounding_per")]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            rep, d = r["report"], r["report"].get("data") or {}
            row = {k: r.get(k) for k in keys[:5]}
            row.update(mod=r.get("mod"), snr_db=rep.get("snr_db"), cfo_hz=rep.get("cfo_hz"),
                       per=1 - d["ok"] / d["slots"] if d.get("slots") else None,
                       throughput_bps=r.get("throughput_bps"))
            for m, q in (rep.get("quality") or {}).items():
                if m in MODS:
                    row.update({f"evm_snr_db_{m}": q.get("evm_snr_db"), f"ber_{m}": q.get("ber"),
                                f"sounding_per_{m}": 1 - q["ok"] / q["n"] if q.get("n") else None})
            w.writerow(row)


def train(dataset, out, baseline=None):
    from sklearn.tree import DecisionTreeClassifier
    import asdr_ai_model as am
    baseline = Path(baseline or am.MODEL_FILE)
    out = Path(out)
    if out.resolve() == baseline.resolve():
        raise ValueError("refusing to overwrite the shipped model")
    ex = examples(load(dataset))
    runs = sorted({str(e[0]) for e in ex})
    if len(runs) < 5:
        raise ValueError(f"need at least 5 separate transfer runs with data rounds, found {len(runs)}")
    held = set(runs[::5])
    spec = json.loads(baseline.read_text())
    old = am.ReliabilityModel(spec)
    report = {}
    for m in MODS:
        tr = [e for e in ex if e[2] == m and str(e[0]) not in held]
        te = [e for e in ex if e[2] == m and str(e[0]) in held]
        if len(tr) < 30 or not te or len({e[3] for e in tr}) < 2:
            report[m] = "not enough data; baseline trees kept"
            continue
        X = np.array([am.feature_vector(e[1], e[4]) for e in tr])
        Xt = np.array([am.feature_vector(e[1], e[4]) for e in te])
        yt = np.array([e[3] for e in te])
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(X, [e[3] for e in tr])
        t = clf.tree_
        v = t.value[:, 0, :]
        spec["models"][m] = [{"l": t.children_left.tolist(), "r": t.children_right.tolist(),
                              "f": np.maximum(t.feature, -1).tolist(), "t": t.threshold.tolist(),
                              "v": (v[:, 1] / v.sum(1)).tolist()}]
        new_p = am.TreeEnsemble(spec["models"][m]).predict_proba1(Xt)
        old_p = old.predict(Xt)[:, am.P.MODS.index(m)]
        report[m] = {name: {"accuracy": float(np.mean((p >= 0.8) == yt)),
                            "false_optimistic": float(np.mean((p >= 0.8) & (yt == 0)))}
                     for name, p in (("simulation_model", old_p), ("rf_candidate", new_p))}
        report[m]["test_rounds"] = len(te)
    out.write_text(json.dumps(spec))
    return report


if __name__ == "__main__":
    import ext  # noqa: F401
    to_csv(load(sys.argv[1]), Path(sys.argv[1]).with_suffix(".csv"))
    print(json.dumps(train(sys.argv[1], sys.argv[2]), indent=2))
