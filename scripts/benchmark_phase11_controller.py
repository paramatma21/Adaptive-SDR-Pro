"""Reproducible software-only Phase 11 controller microbenchmark.

Run from the repository root with:
    python scripts/benchmark_phase11_controller.py --repetitions 2000

No radio, RF samples, capture devices or external services are used.
"""
import argparse
import json

from adaptive_sdr.intelligence.advanced_controller import (
    AdvancedAIController,
    ChannelState,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2000)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")

    states = tuple(
        ChannelState(
            sequence=index,
            measured_at_s=float(index),
            snr_db=18.0 + (index % 5),
            ber=0.001,
            packet_loss=0.01,
            rtt_ms=12.0,
            jitter_ms=2.0,
            queue_depth=4,
            throughput_bps=1_000_000.0,
        )
        for index in range(1, 9)
    )
    controller = AdvancedAIController()
    result = controller.benchmark(states, repetitions=args.repetitions)
    result["scope"] = "software-only controller decision benchmark; no RF or USRP"
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
