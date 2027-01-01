"""Compare two provenance-bearing SDR benchmark datasets from JSON.

Input JSON shape:
{
  "baseline": { ... BenchmarkDataset fields ... },
  "candidate": { ... BenchmarkDataset fields ... }
}
"""
import argparse
import json
from pathlib import Path

from adaptive_sdr.research.benchmark import BenchmarkDataset, compare_benchmark_datasets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON file containing baseline and candidate datasets")
    parser.add_argument("--output", type=Path, help="optional JSON report destination")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        baseline = BenchmarkDataset(**payload["baseline"])
        candidate = BenchmarkDataset(**payload["candidate"])
        report = compare_benchmark_datasets(candidate, baseline)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"invalid benchmark input: {exc}")
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
