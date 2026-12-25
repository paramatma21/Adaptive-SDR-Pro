"""Conservative AWGN modulation guard. No modifications to input data/model.

Usage:
  python ai_reliability_guard.py --snr 18 --noise-power 0.016
  python ai_reliability_guard.py --show-thresholds

The empirical thresholds are *not* a guarantee of reliability on new channels.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "adaptive_modulation_model_best_50000.pkl"
DATA_PATH = ROOT / "adaptive_training_dataset_50000.csv"
ORDER = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"]
NONE = "NO_RELIABLE_MODULATION"
REQUIRED = {"modulation", "configured_noise_voltage", "trial", "estimated_snr_db", "estimated_noise_power", "ber"}


def build_thresholds(data: pd.DataFrame, limit: float, margin_db: float) -> dict:
    """A modulation is allowed only above the highest observed failing-condition SNR.

    Conditions with *any* trial exceeding BER limit count as failing.
    This is intentionally conservative and may decline usable modulations.
    """
    conditions = (
        data.groupby(["configured_noise_voltage", "modulation"], as_index=False)
        .agg(worst_ber=("ber", "max"), mean_snr=("estimated_snr_db", "mean"), trials=("trial", "nunique"))
    )
    expected_trials = int(data.groupby(["configured_noise_voltage", "modulation"])["trial"].nunique().max())
    if (conditions["trials"] != expected_trials).any():
        raise ValueError("Dataset contains incomplete channel/modulation conditions")
    thresholds = {}
    for mod in ORDER:
        rows = conditions.loc[conditions.modulation == mod]
        if rows.empty:
            raise ValueError(f"No experimental data for {mod}")
        failed = rows.loc[rows.worst_ber > limit]
        passed = rows.loc[rows.worst_ber <= limit]
        if passed.empty:
            thresholds[mod] = float("inf")
        elif failed.empty:
            # No measured failures: do not extrapolate below the least favorable tested pass.
            thresholds[mod] = float(passed.mean_snr.min() + margin_db)
        else:
            thresholds[mod] = float(failed.mean_snr.max() + margin_db)
    return thresholds


def predict(model_bundle: dict, snr: float, noise_power: float, thresholds: dict,
            confidence_floor: float) -> dict:
    features = list(model_bundle["features"])
    values = {
        "estimated_snr_db": snr,
        "estimated_noise_power": noise_power,
    }
    missing = [feature for feature in features if feature not in values]
    if missing:
        raise ValueError(f"Unsupported model features: {missing}")
    x = pd.DataFrame([{name: values[name] for name in features}], columns=features)
    estimator = model_bundle["model"]
    raw = str(estimator.predict(x)[0])
    confidence = None
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(x)[0]
        classes = list(estimator.classes_)
        confidence = float(probabilities[classes.index(raw)])

    bounds = [
        ("minimum_snr_db", "maximum_snr_db", snr),
        ("minimum_noise_power", "maximum_noise_power", noise_power),
    ]
    for low_key, high_key, value in bounds:
        if low_key in model_bundle and high_key in model_bundle:
            if not float(model_bundle[low_key]) <= value <= float(model_bundle[high_key]):
                return {"ai_prediction": raw, "confidence": confidence,
                        "selected": NONE, "reason": f"Outside training range: {low_key}/{high_key}"}

    if confidence is not None and confidence < confidence_floor:
        return {"ai_prediction": raw, "confidence": confidence,
                "selected": NONE, "reason": "AI confidence below minimum; refuse transmission"}
    if raw == NONE:
        return {"ai_prediction": raw, "confidence": confidence,
                "selected": NONE, "reason": "AI reports no reliable modulation"}
    if raw not in ORDER:
        raise ValueError(f"Unexpected model prediction: {raw}")

    # Never upgrade beyond the AI prediction. Try slower, empirically safer options.
    allowed = ORDER[:ORDER.index(raw) + 1]
    for mod in reversed(allowed):
        if snr >= thresholds[mod]:
            return {"ai_prediction": raw, "confidence": confidence,
                    "selected": mod, "reason": "AI choice passed guard" if mod == raw
                    else f"Downgraded from {raw} due to empirical SNR guard"}
    return {"ai_prediction": raw, "confidence": confidence,
            "selected": NONE, "reason": "No modulation passed empirical SNR guard"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Conservative AWGN AI modulation guard")
    parser.add_argument("--snr", type=float, help="Measured pilot SNR, dB")
    parser.add_argument("--noise-power", type=float, help="Measured pilot noise power")
    parser.add_argument("--margin-db", type=float, default=0.5,
                        help="Additional SNR safety margin in dB (default: 0.5)")
    parser.add_argument("--confidence", type=float, default=0.65,
                        help="Minimum model class probability (default: 0.65)")
    parser.add_argument("--show-thresholds", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.margin_db) or args.margin_db < 0:
        parser.error("--margin-db must be nonnegative and finite")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if not MODEL_PATH.is_file() or not DATA_PATH.is_file():
        parser.error("Model or experiment CSV missing from script folder")

    bundle = joblib.load(MODEL_PATH)  # Load only your own trusted model file.
    if not isinstance(bundle, dict) or not {"model", "features", "ber_threshold"} <= bundle.keys():
        raise ValueError("Unexpected model bundle format")
    data = pd.read_csv(DATA_PATH)
    if not REQUIRED <= set(data.columns):
        raise ValueError(f"Dataset missing columns: {sorted(REQUIRED - set(data.columns))}")
    if len(data) != 50000:
        raise ValueError(f"Expected 50000 experimental rows; found {len(data)}")
    for column in ["estimated_snr_db", "estimated_noise_power", "ber"]:
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values in {column}")
    thresholds = build_thresholds(data, float(bundle["ber_threshold"]), args.margin_db)
    print("\n===== EMPIRICAL AWGN RELIABILITY GUARD =====")
    print(f"BER threshold: {bundle['ber_threshold']} | SNR margin: {args.margin_db:.2f} dB")
    for mod in ORDER:
        val = thresholds[mod]
        print(f"{mod:6s}: measured SNR must be >= {val:.2f} dB" if np.isfinite(val)
              else f"{mod:6s}: not permitted")
    print("Note: thresholds derived from all 50,000 experiments; not independently validated.")
    if args.show_thresholds and args.snr is None and args.noise_power is None:
        return
    if args.snr is None or args.noise_power is None:
        parser.error("Supply both --snr and --noise-power, or use --show-thresholds")
    if not np.isfinite(args.snr) or not np.isfinite(args.noise_power) or args.noise_power <= 0:
        parser.error("SNR must be finite and noise power must be positive and finite")
    result = predict(bundle, args.snr, args.noise_power, thresholds, args.confidence)
    print("\n===== AI DECISION =====")
    print("Measured SNR:", args.snr, "dB")
    print("Measured noise power:", args.noise_power)
    print("Raw AI prediction:", result["ai_prediction"])
    print("AI confidence:", "N/A" if result["confidence"] is None else f"{result['confidence']:.2%}")
    print("Guarded selection:", result["selected"])
    print("Reason:", result["reason"])
    print("IMPORTANT: BER<=threshold does not guarantee exact file recovery.")


if __name__ == "__main__":
    main()
