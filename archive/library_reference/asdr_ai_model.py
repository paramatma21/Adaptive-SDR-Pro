#!/usr/bin/env python3
"""Pure-NumPy inference for the trained modulation-reliability model (no scikit-learn needed on the laptops).

The model is exported by asdr_ai_train.py (Decision Tree or Random Forest, chosen by grouped
cross-validation).  For each modulation it holds one binary classifier answering
    "will >= 90 % of packets sent in this modulation pass CRC on the channel that was just measured?"
Features are ONLY things Laptop 2 measures before the decision (pilot SNR, sounding-packet pass rate and
EVM-SNR per modulation) plus the media type; nothing from the file transfer that follows.
"""
from __future__ import annotations

import json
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


def feature_vector(report: dict | None, media: str | None = None) -> np.ndarray:
    """Feature vector (len(FEATURE_NAMES)) from a receiver feedback report.  Identical code is used
    for training (dataset rows are converted to reports) and for live inference."""
    x = np.zeros(len(FEATURE_NAMES), np.float64)
    report = report or {}
    snr = float(np.clip(report.get("snr_db", 0.0), -10.0, 45.0))
    x[0] = snr
    q = report.get("quality", {}) or {}
    for i, m in enumerate(P.MODS):
        e = q.get(m)
        if e and e.get("n", 0) > 0:
            x[5 + i] = e["ok"] / e["n"]
            ev = e.get("evm_snr_db")
            x[1 + i] = float(np.clip(EVM_MISSING_DB if ev is None else ev, -10.0, 60.0))
        else:
            x[5 + i] = 0.0
            x[1 + i] = EVM_MISSING_DB
    kind = media or report.get("kind")
    if kind in MEDIA:
        x[9 + MEDIA.index(kind)] = 1.0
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
        return np.stack([self.ens[m].predict_proba1(X) for m in P.MODS], axis=1)