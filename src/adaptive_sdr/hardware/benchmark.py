"""Measure software IQ loopback throughput, not RF payload goodput."""
import argparse
import json
from time import perf_counter
import numpy as np
from .config import RadioConfig
from .session import RadioSession
from .simulated import SimulatedBackend
from .worker import RadioWorker


def benchmark(block=16384, blocks=200, channels=1):
    if blocks < 1 or channels not in (1, 2) or not 1 <= block <= 65536:
        raise ValueError("invalid benchmark parameters")
    config = RadioConfig(2.45e9, channels=tuple(range(channels)))
    x = np.full((channels, block), 0.25+0.25j, dtype=np.complex64)
    session = RadioSession(SimulatedBackend(), config)
    latencies = []
    with RadioWorker(session) as worker:
        start = perf_counter()
        for _ in range(blocks):
            t = perf_counter()
            if worker.send(x).result(timeout=5) != block:
                raise RuntimeError("short write")
            y = worker.receive(block).result(timeout=5)
            if not np.array_equal(x, y):
                raise RuntimeError("IQ mismatch")
            latencies.append((perf_counter()-t)*1000)
        elapsed = perf_counter()-start
    return {"backend":"software_loopback", "channels":channels,
            "block_samples_per_channel":block, "blocks":blocks,
            "elapsed_seconds":elapsed,
            "samples_per_second_per_channel":block*blocks/elapsed,
            "verified_iq_bytes_per_second":x.nbytes*blocks/elapsed,
            "roundtrip_ms_p50":float(np.percentile(latencies,50)),
            "roundtrip_ms_p95":float(np.percentile(latencies,95))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--block", type=int, default=16384)
    p.add_argument("--blocks", type=int, default=200)
    p.add_argument("--channels", type=int, choices=(1,2), default=1)
    a = p.parse_args()
    print(json.dumps(benchmark(a.block,a.blocks,a.channels), indent=2))
