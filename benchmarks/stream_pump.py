"""Bounded software TDD benchmark; excludes RF and modem processing."""
import argparse
import json
from time import perf_counter
import numpy as np
from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.simulated import SimulatedBackend
from adaptive_sdr.hardware.pump import StreamPump


def run(channels, block, batches):
    if batches < 1:
        raise ValueError("batches must be positive")
    x = np.full((channels, block), 0.25+0.5j, dtype=np.complex64)
    tx_seconds = rx_seconds = 0.0
    with RadioSession(SimulatedBackend(capacity=8),
                      RadioConfig(2.45e9, channels=tuple(range(channels)))) as session:
        for _ in range(batches):
            t = perf_counter()
            tx = StreamPump(session, "tx", block=block, timeout=0.01).start()
            try:
                for _ in range(8):
                    tx.submit(x)
            finally:
                tx.close()
            assert tx.samples == block*8
            tx_seconds += perf_counter()-t
            t = perf_counter()
            rx = StreamPump(session, "rx", block=block, timeout=0.5).start()
            try:
                for _ in range(8):
                    np.testing.assert_array_equal(rx.read(), x)
            finally:
                rx.close()
            rx_seconds += perf_counter()-t
    count = block*8*batches
    return {"channels": channels, "block": block, "verified_samples_per_channel": count,
            "tx_samples_per_second_per_channel": count/tx_seconds,
            "rx_samples_per_second_per_channel": count/rx_seconds,
            "tdd_loopback_samples_per_second_per_channel": count/(tx_seconds+rx_seconds),
            "note": "Includes thread startup, shutdown, simulated buffering and RX verification; not sustained RF throughput."}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--channels", type=int, choices=(1,2), default=1)
    p.add_argument("--block", type=int, default=65536)
    p.add_argument("--batches", type=int, default=5)
    a = p.parse_args()
    print(json.dumps(run(a.channels,a.block,a.batches), indent=2))
