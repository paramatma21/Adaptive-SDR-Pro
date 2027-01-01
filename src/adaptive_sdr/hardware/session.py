"""Persistent session with explicit TDD direction and bounded block size."""
from threading import RLock
import numpy as np


class RadioSession:
    def __init__(self, backend, config, *, max_block=65536):
        if max_block <= 0:
            raise ValueError("invalid block size")
        self.backend = backend
        self.config = config
        self.max_block = max_block
        self._lock = RLock()
        self._open = False
        self.tx_samples = 0
        self.rx_samples = 0
        self.short_writes = 0

    @property
    def is_open(self):
        with self._lock:
            return self._open

    def open(self):
        with self._lock:
            if self._open:
                raise RuntimeError("already open")
            self.backend.open(self.config)
            self._open = True
        return self

    def hardware_time_ns(self):
        """Read the backend's hardware clock for shared-timebase scheduling."""
        with self._lock:
            if not self._open:
                raise RuntimeError("session closed")
            getter = getattr(self.backend, "get_time_now_ns", None)
            if not callable(getter):
                raise NotImplementedError("radio backend does not expose hardware time")
            value = getter()
            if type(value) is not int or value < 0:
                raise RuntimeError("backend returned invalid hardware time")
            return value

    def send(self, samples, *, timeout=0.1):
        with self._lock:
            if not self._open:
                raise RuntimeError("session closed")
            x = np.asarray(samples, dtype=np.complex64)
            if x.ndim != 2 or x.shape[0] != len(self.config.channels) or not 0 < x.shape[1] <= self.max_block:
                raise ValueError("expected channel-major bounded IQ block")
            if not np.isfinite(x).all():
                raise ValueError("nonfinite IQ")
            n = self.backend.send(np.ascontiguousarray(x), timeout)
            if not 0 <= n <= x.shape[1]:
                raise RuntimeError("invalid backend count")
            self.tx_samples += n
            self.short_writes += int(n != x.shape[1])
            return n

    def send_at(self, samples, device_time_s, *, timeout=0.1):
        """Submit one IQ block using backend hardware-time metadata."""
        with self._lock:
            if not self._open:
                raise RuntimeError("session closed")
            sender = getattr(self.backend, "send_at", None)
            if not callable(sender):
                raise NotImplementedError("radio backend does not support timed TX")
            x = np.asarray(samples, dtype=np.complex64)
            if (x.ndim != 2 or x.shape[0] != len(self.config.channels)
                    or not 0 < x.shape[1] <= self.max_block or not np.isfinite(x).all()):
                raise ValueError("expected finite channel-major bounded IQ block")
            n = sender(np.ascontiguousarray(x), device_time_s, timeout)
            if type(n) is not int or not 0 <= n <= x.shape[1]:
                raise RuntimeError("invalid timed backend TX count")
            self.tx_samples += n
            self.short_writes += int(n != x.shape[1])
            return n

    def receive_at(self, count, device_time_s, *, timeout=0.1):
        """Capture a finite IQ block at a specified USRP hardware time."""
        with self._lock:
            if not self._open:
                raise RuntimeError("session closed")
            receiver = getattr(self.backend, "receive_at", None)
            if not callable(receiver):
                raise NotImplementedError("radio backend does not support timed RX")
            if type(count) is not int or not 0 < count <= self.max_block:
                raise ValueError("invalid timed RX block size")
            x = receiver(count, device_time_s, timeout)
            if (x.ndim != 2 or x.shape[0] != len(self.config.channels)
                    or x.shape[1] > count or not np.isfinite(x).all()):
                raise RuntimeError("invalid timed backend RX shape")
            self.rx_samples += x.shape[1]
            return x

    def receive(self, count, *, timeout=0.1):
        with self._lock:
            if not self._open:
                raise RuntimeError("session closed")
            if not 0 < count <= self.max_block:
                raise ValueError("invalid block size")
            x = self.backend.receive(count, timeout)
            if x.ndim != 2 or x.shape[0] != len(self.config.channels) or x.shape[1] > count:
                raise RuntimeError("invalid backend IQ shape")
            self.rx_samples += x.shape[1]
            return x

    def _stream_control(self, name):
        with self._lock:
            if not self._open:
                raise RuntimeError("session closed")
            getattr(self.backend, name)()

    def start_rx(self):
        self._stream_control("start_rx")

    def stop_rx(self):
        self._stream_control("stop_rx")

    def start_tx(self):
        self._stream_control("start_tx")

    def stop_tx(self):
        self._stream_control("stop_tx")

    def close(self):
        with self._lock:
            if self._open:
                try:
                    self.backend.close()
                finally:
                    self._open = False

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()
