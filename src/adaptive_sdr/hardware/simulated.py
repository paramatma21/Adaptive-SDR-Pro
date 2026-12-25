"""Bounded, deterministic IQ loopback backend; no RF."""
from queue import Queue, Empty, Full
import numpy as np


class SimulatedBackend:
    def __init__(self, capacity=8):
        self.queue = Queue(maxsize=capacity)
        self.config = None

    def open(self, config):
        if self.config is not None:
            raise RuntimeError("already open")
        self.config = config

    def send(self, samples, timeout=0.1):
        if self.config is None:
            raise RuntimeError("not open")
        try:
            self.queue.put(samples.copy(), timeout=timeout)
        except Full:
            return 0
        return samples.shape[1]

    def receive(self, count, timeout=0.1):
        if self.config is None:
            raise RuntimeError("not open")
        try:
            samples = self.queue.get(timeout=timeout)
        except Empty:
            return np.empty((len(self.config.channels), 0), dtype=np.complex64)
        if samples.shape[1] != count:
            raise ValueError("simulation requires matching TX/RX block sizes")
        return samples

    def close(self):
        self.config = None
        while True:
            try:
                self.queue.get_nowait()
            except Empty:
                break
