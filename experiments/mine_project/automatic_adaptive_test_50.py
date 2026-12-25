"""Automatic 50-condition AI/GNU Radio multimedia simulation.
Run from the project folder with the Python environment containing pandas and sklearn.
Only a file-selection dialog is required; channel noise is simulated, not measured from hardware.
"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog

import joblib
import numpy as np
import pandas as pd

import ai_reliability_guard as guard
from adaptive_multimedia_controller_new import run_worker, ROOT, PREAMBLE, MODS, RADIO, WORKER

NOISE_LEVELS = tuple(round(i / 100, 2) for i in range(1, 51))
FIELDS = ["noise_voltage", "measured_snr_db", "measured_noise_power", "ai_prediction",
          "ai_confidence", "guarded_selection", "decision_reason", "status", "payload_ber",
          "preamble_errors", "sha256_match", "original_sha256", "recovered_sha256",
          "run_folder", "error"]


def pick_file() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    try:
        filename = filedialog.askopenfilename(
            parent=root, title="Select image, audio, or video for automatic testing",
            filetypes=[("Media files", "*.png *.jpg *.jpeg *.bmp *.webp *.mp3 *.wav *.aac *.flac *.mp4 *.mov *.avi *.mkv"),
                       ("All files", "*.*")])
        return Path(filename) if filename else None
    finally:
        root.destroy()


def transmit_and_check(source: Path, payload: bytes, mod: str, noise: float, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=False)
    frame = b"\xA5" * 32 + PREAMBLE + len(payload).to_bytes(8, "big") + payload + b"\xA5" * 256
    tx = folder / "tx_frame.bin"
    rx = folder / "rx_bits_packed.bin"
    tx.write_bytes(frame)
    stats = run_worker("--noise", noise, "--frame", tx, "--rx", rx, "--mod", mod)
    rx_bits = np.unpackbits(np.frombuffer(rx.read_bytes(), dtype=np.uint8))[:int(stats["rx_bits"])]
    offset = int(stats["offset_bits"])
    marker = np.unpackbits(np.frombuffer(PREAMBLE, dtype=np.uint8))
    preamble_start = 32 * 8 - offset
    if preamble_start < 0 or preamble_start + len(marker) + 64 > len(rx_bits):
        raise RuntimeError("Preamble/header not present in received bitstream")
    preamble_errors = int(np.count_nonzero(rx_bits[preamble_start:preamble_start + len(marker)] != marker))
    start = preamble_start + len(marker)
    declared = int.from_bytes(np.packbits(rx_bits[start:start + 64]).tobytes(), "big")
    start += 64
    recovered_bits = rx_bits[start:start + 8 * len(payload)]
    if len(recovered_bits) != 8 * len(payload):
        raise RuntimeError("Received payload is shorter than expected")
    recovered = np.packbits(recovered_bits).tobytes()
    original_hash = hashlib.sha256(payload).hexdigest()
    recovered_hash = hashlib.sha256(recovered).hexdigest()
    bit_errors = int(np.count_nonzero(
        np.unpackbits(np.frombuffer(payload, dtype=np.uint8)) != recovered_bits))
    exact = original_hash == recovered_hash and preamble_errors == 0 and declared == len(payload)
    out = folder / ("recovered_" + source.name)
    out.write_bytes(recovered)
    return {"status": "PASS" if exact else "FAIL", "payload_ber": bit_errors / (8 * len(payload)) if payload else 0,
            "preamble_errors": preamble_errors, "sha256_match": original_hash == recovered_hash,
            "original_sha256": original_hash, "recovered_sha256": recovered_hash}


def main() -> None:
    if not RADIO.is_file() or not WORKER.is_file():
        raise FileNotFoundError("radioconda Python or adaptive_gnuradio_runner.py not found")
    source = pick_file()
    if source is None:
        print("No file selected; nothing changed.")
        return
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = source.read_bytes()
    if not payload:
        raise ValueError("Choose a non-empty file")
    print(f"Selected file: {source}\nSize: {len(payload):,} bytes")
    print("Simulated noise levels:", ", ".join(map(str, NOISE_LEVELS)))
    bundle = joblib.load(guard.MODEL_PATH)  # Only load your own trusted model file.
    data = pd.read_csv(guard.DATA_PATH)
    if len(data) != 50000 or not guard.REQUIRED <= set(data.columns):
        raise ValueError("Expected complete 50,000-row training dataset")
    thresholds = guard.build_thresholds(data, float(bundle["ber_threshold"]), 0.5)
    parent = ROOT / "adaptive_runs" / ("automatic_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parent.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, noise in enumerate(NOISE_LEVELS, 1):
        print(f"\n[{index}/{len(NOISE_LEVELS)}] Noise voltage {noise:.2f}", flush=True)
        row = dict.fromkeys(FIELDS, "")
        row["noise_voltage"] = noise
        try:
            measurement = run_worker("--noise", noise, "--measure")
            snr, power = float(measurement["snr_db"]), float(measurement["noise_power"])
            row["measured_snr_db"] = round(snr, 4)
            row["measured_noise_power"] = power
            decision = guard.predict(bundle, snr, power, thresholds, 0.65)
            mod = decision["selected"]
            row["ai_prediction"] = decision["ai_prediction"]
            row["ai_confidence"] = decision["confidence"]
            row["guarded_selection"] = mod
            row["decision_reason"] = decision["reason"]
            print(f"  Measured SNR: {snr:.2f} dB | AI: {decision['ai_prediction']} | Guard: {mod}")
            if mod == guard.NONE:
                row["status"] = "SKIPPED_NO_RELIABLE_MODULATION"
                print("  SKIPPED: guard rejected transmission")
            else:
                folder = parent / f"noise_{noise:.2f}_{mod}"
                row["run_folder"] = str(folder)
                row.update(transmit_and_check(source, payload, mod, noise, folder))
                print(f"  {row['status']}: payload BER {row['payload_ber']:.8g} | SHA-256 match: {row['sha256_match']}")
        except Exception as exc:
            row["status"] = "ERROR"
            row["error"] = str(exc)
            print("  ERROR:", exc)
        rows.append(row)
        # Persist results after each condition, even if a later run fails.
        with (parent / "automatic_test_results.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    print("\n===== AUTOMATIC TEST SUMMARY =====")
    for row in rows:
        print(f"Noise {row['noise_voltage']:.2f} | SNR {str(row['measured_snr_db']):>7} | "
              f"Mod {str(row['guarded_selection']):>23} | {row['status']}")
    print("\nCSV report:", parent / "automatic_test_results.csv")
    print("Simulation only; no wireless SDR hardware was used.")
    print("Measured SNR is from simulated pilots; BER limits do not guarantee exact file recovery.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERROR:", exc)
        sys.exit(1)
