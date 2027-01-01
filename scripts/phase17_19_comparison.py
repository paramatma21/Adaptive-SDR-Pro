"""Run a matched fixed-robust versus adaptive-ACM software comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from adaptive_sdr.mac.integrated_simulation import SimulationConfig
from adaptive_sdr.research.validation import run_adaptive_baseline_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=919)
    parser.add_argument("--snr-db", type=float, default=28.0)
    parser.add_argument("--cfo-hz", type=float, default=800.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = SimulationConfig(seed=args.seed, snr_db=args.snr_db, cfo_hz=args.cfo_hz)
    report = run_adaptive_baseline_comparison(model_path=args.model, config=config)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
