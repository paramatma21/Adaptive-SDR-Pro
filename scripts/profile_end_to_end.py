"""Profile the complete software multimedia benchmark.

Run from the repository root:
    python scripts/profile_end_to_end.py
    python scripts/profile_end_to_end.py --audio-frames 100 --video-frames 60

This runs simulated bidirectional MAC/OFDM/TDD transport and independent
in-memory Opus/H.264 codec checks. It does not open media devices or USRPs,
and it does not measure RF throughput or over-the-air latency.
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.multimedia.benchmark import benchmark_multimedia_stack
from adaptive_sdr.multimedia.profiling import profile_callable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-frames", type=int, default=100)
    parser.add_argument("--video-frames", type=int, default=60)
    parser.add_argument("--top-functions", type=int, default=20)
    args = parser.parse_args()
    if args.audio_frames < 1 or args.video_frames < 1 or args.top_functions < 1:
        parser.error("frame counts and top-functions must be positive")

    model_path = Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
    model = CompactModel.load(model_path)
    measured = profile_callable(
        benchmark_multimedia_stack,
        model,
        audio_frames=args.audio_frames,
        video_frames=args.video_frames,
        top_functions=args.top_functions,
    )
    report = {
        "milestone": "Phase 17.1 — end-to-end system performance profiling",
        "scope": "software-only simulated transport and in-memory native codec checks",
        "hardware_used": False,
        "media_capture_devices_opened": False,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "workload": {
            "audio_frames": args.audio_frames,
            "video_frames": args.video_frames,
            "top_functions": args.top_functions,
        },
        "profiling": {key: value for key, value in measured.items() if key != "result"},
        "benchmark": measured["result"],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
