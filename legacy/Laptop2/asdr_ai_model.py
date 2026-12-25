#!/usr/bin/env python3
"""Pure-NumPy inference for the trained modulation-reliability model (no scikit-learn needed on the laptops).

The model is exported by asdr_ai_train.py (Decision Tree or Random Forest, chosen by grouped
cross-validation).  For each modulation it holds one binary classifier answering
    "will >= 90 % of packets sent in this modulation pass CRC on the channel that was just measured?"
Features are ONLY things Laptop 2 measures before the decision (pilot SNR, sounding-packet pass rate and
EVM-SNR per modulation) plus the media type; nothing from the file transfer that follows.

PART 6 changes (the trees, FEATURE_NAMES, feature ORDER and the JSON file are unchanged):
  * extract_measurements(report): validates a Part 5 feedback report field by field.  Missing, None,
    NaN, infinite, out-of-range or self-contradicting values are never passed on as measurements.
    Honours snr_valid, quality[mod]["avail"] / "det", ber=None, evm_known_snr_db, clip_frac, snr_spread_db.
  * feature_vector(report, media): same name, signature and shape as before, but now always finite.  For
    reports in the OLD format (no snr_valid / avail / det / evm_known_snr_db keys) it returns exactly the
    numbers the previous implementation returned.  Where Part 5 reports a known-symbol EVM it is used in
    preference to the decision-directed EVM (which is over-optimistic for high-order QAM at low SNR).
  * A modulation that was not measured is encoded the way the model was trained for "no usable signal"
    (pass rate 0, EVM-SNR EVM_MISSING_DB).  That is an IMPUTATION for the trees only; the controller never
    treats an imputed value as evidence that a modulation works (see extract_measurements()["mods"]).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import asdr_mm_protocol as P

HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "asdr_ai_model.json"
MEDIA = ("image", "audio", "video")
FEATURE_NAMES = (["pilot_snr_db"]
                 + [f"snd_evm_snr_db_{m}" for m in P.MODS]
                 + [f"snd_pass_rate_{m}" for m in P.MODS]
                 + [f"media_{k}" for k in MEDIA])
EVM_MISSING_DB = 0.0          # no sounding packet could be located -> treat as "no usable signal"

SNR_RANGE_DB = (-20.0, 60.0)  # outside this a reported pilot Es/N0 is physically implausible -> invalid
EVM_RANGE_DB = (-60.0, 80.0)  # same for an EVM-SNR figure


# ------------------------------------------------------------------------------------ small helpers
def _num(v):
    """float(v) if v is a real finite number (bool excluded), else None."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _int(v):
    """int(v) if v is an integral finite number (bool excluded), else None."""
    f = _num(v)
    if f is None or f != int(f):
        return None
    return int(f)


# ------------------------------------------------------------------------------ measurement validation
def extract_measurements(report) -> dict:
    """Validate one Part 5 feedback report.  Never raises, never returns NaN/inf as a measurement.

    Returns a dict with
      report_ok            bool   - a non-empty dict was supplied
      sess, seq, frame_seq, kind  (identity / media type, None if absent)
      pilot                {valid, snr_db, why}         snr_db is None unless valid
      mods[m]              {present, valid, avail, n, ok, det, pass_rate, ber, evm_db, evm_src, why}
                           avail=True  <=> at least one complete sounding packet of m was DETECTED
                           valid=False <=> the entry is self-contradicting / malformed (counted in invalid_count)
                           evm_src is "known" (evm_known_snr_db), "dd" (evm_snr_db) or None
      health               {clip_frac, clip, rms_dbfs, peak, snr_spread_db, cfo_spread_hz, snr_n}
      n_measured           number of modulations with valid AND avail sounding
      invalid_count        number of fields that were present but unusable (NaN, inf, wrong type, ok > n ...)
      issues               human-readable list of every problem found
      legacy               True if the report lacks the Part 5 keys (snr_valid / avail / det)
    """
    out = {"report_ok": False, "sess": None, "seq": None, "frame_seq": None, "kind": None,
           "pilot": {"valid": False, "snr_db": None, "why": "no report"},
           "mods": {m: {"present": False, "valid": True, "avail": False, "n": 0, "ok": 0, "det": 0,
                        "pass_rate": None, "ber": None, "evm_db": None, "evm_src": None,
                        "why": "not reported"} for m in P.MODS},
           "health": {"clip_frac": None, "clip": False, "rms_dbfs": None, "peak": None,
                      "snr_spread_db": None, "cfo_spread_hz": None, "snr_n": None},
           "n_measured": 0, "invalid_count": 0, "issues": [], "legacy": False}
    if not isinstance(report, dict) or not report:
        out["issues"].append("no report")
        return out
    out["report_ok"] = True
    issues, bad = out["issues"], 0

    out["sess"] = report.get("sess") if isinstance(report.get("sess"), str) else None
    out["seq"] = _int(report.get("seq"))
    out["frame_seq"] = _int(report.get("frame_seq"))
    out["kind"] = report.get("kind") if report.get("kind") in MEDIA else None

    # ---- pilot Es/N0
    raw, has_flag = report.get("snr_db"), "snr_valid" in report
    snr = _num(raw)
    pilot = out["pilot"]
    if raw is not None and snr is None:
        bad += 1
        issues.append("snr_db is not a finite number")
    if has_flag and not isinstance(report["snr_valid"], bool):
        bad += 1
        issues.append("snr_valid is not a boolean")
        pilot["why"] = "snr_valid malformed"
    elif has_flag and report["snr_valid"] is False:
        pilot["why"] = "receiver reports pilot Es/N0 unavailable (snr_valid=False)"
        issues.append("pilot Es/N0 unavailable")
    elif snr is None:
        pilot["why"] = "snr_db missing or not finite"
        issues.append("pilot Es/N0 missing")
    elif snr < SNR_RANGE_DB[0] or snr > SNR_RANGE_DB[1]:
        bad += 1
        pilot["why"] = "snr_db out of plausible range"
        issues.append(f"snr_db {snr} outside plausible range")
    elif not has_flag and snr == 0.0:
        pilot["why"] = "legacy report: 0.0 is the old 'unmeasured' placeholder"
        issues.append("legacy report: snr_db 0.0 treated as unmeasured")
    else:
        pilot["valid"], pilot["snr_db"], pilot["why"] = True, snr, None

    # ---- sounding quality per modulation
    q = report.get("quality")
    if q is None:
        q = {}
    elif not isinstance(q, dict):
        bad += 1
        issues.append("quality is not a mapping")
        q = {}
    for m in P.MODS:
        e, d = q.get(m), out["mods"][m]
        if e is None:
            continue
        d["present"], d["why"] = True, None
        if not isinstance(e, dict):
            d["valid"], d["why"] = False, "entry is not a mapping"
            bad += 1
            issues.append(f"{m}: malformed quality entry")
            continue
        n, ok = _int(e.get("n")), _int(e.get("ok"))
        if n is None or ok is None or n < 0 or ok < 0 or ok > n:
            d["valid"], d["why"] = False, "n/ok missing, negative or ok > n"
            bad += 1
            issues.append(f"{m}: n/ok invalid ({e.get('n')!r}/{e.get('ok')!r})")
            continue
        det = _int(e["det"]) if "det" in e else None
        if "det" in e and (det is None or det < 0 or det > n or ok > det):
            d["valid"], d["why"] = False, "det inconsistent with n/ok"
            bad += 1
            issues.append(f"{m}: det inconsistent")
            continue
        flag = e.get("avail") if "avail" in e else None
        if flag is not None and not isinstance(flag, bool):
            d["valid"], d["why"] = False, "avail is not a boolean"
            bad += 1
            issues.append(f"{m}: avail malformed")
            continue
        if flag is not None and det is not None and flag != (det > 0):
            d["valid"], d["why"] = False, "avail inconsistent with det"
            bad += 1
            issues.append(f"{m}: avail={flag} but det={det}")
            continue
        if flag is not None:
            avail = flag
        elif det is not None:
            avail = det > 0
        else:
            avail = n > 0                        # legacy report: no detection count
        if n == 0:
            avail = False
        d.update(n=n, ok=ok, det=det if det is not None else (n if avail else 0), avail=bool(avail),
                 pass_rate=(ok / n) if n else None)
        # BER: None is the Part 5 way of saying "nothing measured"; non-finite numbers are corruption
        braw = e.get("ber")
        if braw is not None:
            b = _num(braw)
            if b is None or not 0.0 <= b <= 1.0:
                bad += 1
                issues.append(f"{m}: ber unusable ({braw!r})")
            else:
                d["ber"] = b
        # EVM-SNR: known-symbol figure preferred, decision-directed as fallback; only meaningful if avail
        vals = {}
        for nm in ("evm_known_snr_db", "evm_snr_db"):
            rawv = e.get(nm)
            val = _num(rawv)
            if rawv is not None and (val is None or not EVM_RANGE_DB[0] <= val <= EVM_RANGE_DB[1]):
                bad += 1
                issues.append(f"{m}: {nm} unusable ({rawv!r})")
                val = None
            vals[nm] = val
        known, dd = vals["evm_known_snr_db"], vals["evm_snr_db"]
        if d["avail"]:
            if known is not None:
                d["evm_db"], d["evm_src"] = known, "known"
            elif dd is not None:
                d["evm_db"], d["evm_src"] = dd, "dd"
        if not d["avail"]:
            d["why"] = "no complete sounding packet detected"
        if d["valid"] and d["avail"]:
            out["n_measured"] += 1

    # ---- receiver health
    h = out["health"]
    for key, lo, hi in (("clip_frac", 0.0, 1.0), ("rms_dbfs", -200.0, 20.0), ("peak", 0.0, 100.0),
                        ("snr_spread_db", 0.0, 200.0), ("cfo_spread_hz", 0.0, 1e7)):
        if key in report and report[key] is not None:
            v = _num(report[key])
            if v is None or not lo <= v <= hi:
                bad += 1
                issues.append(f"{key} unusable ({report[key]!r})")
            else:
                h[key] = v
    if "snr_n" in report:
        h["snr_n"] = _int(report.get("snr_n"))
    if "clip" in report:
        if isinstance(report["clip"], bool):
            h["clip"] = report["clip"]
        else:
            bad += 1
            issues.append("clip is not a boolean")
    out["legacy"] = not has_flag            # every Part 5 report carries snr_valid
    out["invalid_count"] = bad
    return out


# --------------------------------------------------------------------------------------- features
def features_from_measurements(meas: dict, media: str | None = None) -> np.ndarray:
    """12-element, always finite feature vector (order = FEATURE_NAMES) from extract_measurements()."""
    x = np.zeros(len(FEATURE_NAMES), np.float64)
    p = meas["pilot"]
    if p["valid"]:
        x[0] = float(np.clip(p["snr_db"], -10.0, 45.0))
    else:
        # old-format reports carried the number even when it was the 0.0 placeholder; clip() reproduces that
        x[0] = 0.0
    for i, m in enumerate(P.MODS):
        e = meas["mods"][m]
        if e["valid"] and e["n"] > 0 and e["pass_rate"] is not None:
            x[5 + i] = e["pass_rate"]
        else:
            x[5 + i] = 0.0
        if e["valid"] and e["avail"] and e["evm_db"] is not None:
            x[1 + i] = float(np.clip(e["evm_db"], -10.0, 60.0))
        else:
            x[1 + i] = EVM_MISSING_DB
    kind = media or meas.get("kind")
    if kind in MEDIA:
        x[9 + MEDIA.index(kind)] = 1.0
    return x


def feature_vector(report: dict | None, media: str | None = None) -> np.ndarray:
    """Feature vector (len(FEATURE_NAMES)) from a receiver feedback report.  Identical code is used
    for training (dataset rows are converted to reports) and for live inference."""
    meas = extract_measurements(report)
    x = features_from_measurements(meas, media)
    # old-format reports: reproduce the previous behaviour for the pilot value exactly
    if isinstance(report, dict) and "snr_valid" not in report:
        v = _num(report.get("snr_db", 0.0))
        x[0] = float(np.clip(0.0 if v is None else v, -10.0, 45.0))
    return x


class TreeEnsemble:
    """Average of class-1 probabilities over one or more fitted sklearn trees (exported arrays)."""

    def __init__(self, trees):
        self.trees = [{k: np.asarray(t[k]) for k in ("l", "r", "f", "t", "v")} for t in trees]

    def predict_proba1(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, np.float64))
        out = np.zeros(len(X))
        for t in self.trees:
            node = np.zeros(len(X), np.int64)
            for _ in range(64):
                feat = t["f"][node]
                leaf = feat < 0
                if leaf.all():
                    break
                nxt = np.where(X[np.arange(len(X)), np.maximum(feat, 0)] <= t["t"][node], t["l"][node], t["r"][node])
                node = np.where(leaf, node, nxt)
            out += t["v"][node]
        return out / len(self.trees)


class ReliabilityModel:
    def __init__(self, spec: dict):
        self.spec = spec
        self.kind = spec["kind"]
        if tuple(spec["feature_names"]) != tuple(FEATURE_NAMES) or tuple(spec["mods"]) != tuple(P.MODS):
            raise ValueError("model file does not match this protocol version (features/modulations differ)")
        self.ens = {m: TreeEnsemble(spec["models"][m]) for m in P.MODS}
        self.target_psr = spec.get("target_psr", 0.9)

    @classmethod
    def load(cls, path: Path = MODEL_FILE):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(N, n_mods) probabilities that each modulation meets the packet-success target."""
        X = np.atleast_2d(X)
        if not np.all(np.isfinite(X)):
            raise ValueError("non-finite feature value: refusing to evaluate the trees (NaN would take the 'high SNR' branch)")
        return np.stack([self.ens[m].predict_proba1(X) for m in P.MODS], axis=1)
