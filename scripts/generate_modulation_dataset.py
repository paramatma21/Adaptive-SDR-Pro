"""Write a local reproducible dataset for later AI experiments."""
import argparse
import csv
from pathlib import Path
from adaptive_sdr.intelligence.modulation_dataset import generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols",type=int,default=2000)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--output",type=Path,default=Path("datasets/modulation_awgn.csv"))
    a = p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    rows = iter(generate(symbols=a.symbols,repeats=a.repeats))
    first = next(rows)
    count = 1
    with a.output.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        for row in rows:
            writer.writerow(row)
            count += 1
    print(f"Generated {count} simulated trials: {a.output.resolve()}")


if __name__=="__main__":
    main()
