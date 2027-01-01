"""Timed IQ burst transport over an already-open UHD RadioSession.

The scheduler and transport must use the same timebase. The basic send_burst/
receive_burst methods use best-effort host scheduling only. The send_burst_at/
receive_burst_at methods use UHD hardware-time metadata and require both radios
to share an externally synchronized 10 MHz/PPS reference and time register.
The adapter does not silently synchronize radios or claim RF validation.
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np


class UhdBurstTransport:
    def __init__(self, session, *, clock_ns: Callable[[], int] = time.monotonic_ns,
                 wait_until_ns: Callable[[int], None] | None = None,
                 maximum_lateness_ns: int = 250_000) -> None:
        if session is None or not callable(getattr(session, "send", None)) or not callable(
            getattr(session, "receive", None)
        ):
            raise ValueError("an open RadioSession-compatible object is required")
        if not callable(clock_ns):
            raise ValueError("clock_ns must be callable")
        if wait_until_ns is not None and not callable(wait_until_ns):
            raise ValueError("wait_until_ns must be callable")
        if type(maximum_lateness_ns) is not int or maximum_lateness_ns < 0:
            raise ValueError("maximum_lateness_ns must be a non-negative integer")
        self.session = session
        self.clock_ns = clock_ns
        self.wait_until_ns = wait_until_ns or self._sleep_until
        self.maximum_lateness_ns = maximum_lateness_ns

    def _sleep_until(self, target_ns: int) -> None:
        while True:
            remaining = target_ns - self.clock_ns()
            if remaining <= 0:
                return
            if remaining > 1_000_000:
                time.sleep((remaining - 500_000) / 1_000_000_000)
            elif remaining > 50_000:
                time.sleep(remaining / 2_000_000_000)
            # Spin only for the final 50 microseconds to avoid coarse sleep
            # overshoot. This remains best-effort host scheduling, not UHD timed TX.

    @staticmethod
    def _reservation(reservation):
        start = getattr(reservation, "start_ns", None)
        end = getattr(reservation, "end_ns", None)
        count = getattr(reservation, "sample_count", None)
        rate = getattr(reservation, "sample_rate_hz", None)
        if (type(start) is not int or type(end) is not int or end <= start
                or type(count) is not int or count <= 0
                or isinstance(rate, bool) or not isinstance(rate, (int, float))
                or not math.isfinite(rate) or rate <= 0):
            raise ValueError("invalid TDD reservation")
        return start, end, count, float(rate)

    def _validate_iq(self, iq, expected_count: int):
        x = np.asarray(iq, dtype=np.complex64)
        channels = len(self.session.config.channels)
        if x.ndim == 1 and channels == 1:
            x = x.reshape(1, -1)
        if (x.ndim != 2 or x.shape != (channels, expected_count)
                or not np.isfinite(x).all()):
            raise ValueError("IQ burst shape does not match reservation and radio channels")
        return np.ascontiguousarray(x)

    def send_burst(self, iq, reservation) -> dict:
        """Transmit one reserved IQ burst; reject late starts and report overruns."""
        start_ns, end_ns, count, rate = self._reservation(reservation)
        samples = self._validate_iq(iq, count)
        duration_ns = math.ceil(count * 1_000_000_000 / rate)
        if duration_ns > end_ns - start_ns:
            raise ValueError("IQ burst cannot fit its reserved TDD interval")
        if self.clock_ns() > start_ns:
            raise TimeoutError("TX reservation start has already passed")
        self.session.start_tx()
        actual_start = None
        sent = 0
        try:
            self.wait_until_ns(start_ns)
            actual_start = self.clock_ns()
            if actual_start > start_ns + self.maximum_lateness_ns:
                raise TimeoutError("TX stream started outside the allowed TDD start tolerance")
            if actual_start + duration_ns > end_ns:
                raise TimeoutError("TX burst would cross the reserved TDD slot")
            offset = 0
            while offset < count:
                block = samples[:, offset:min(count, offset + self.session.max_block)]
                written = self.session.send(block)
                if type(written) is not int or written <= 0 or written > block.shape[1]:
                    raise RuntimeError("UHD TX returned an invalid or stalled write")
                offset += written
                sent += written
            actual_end = self.clock_ns()
            if actual_end > end_ns:
                raise TimeoutError("UHD TX completed after the reserved TDD slot")
            return {
                "samples_sent": sent,
                "actual_start_ns": actual_start,
                "actual_end_ns": actual_end,
                "start_lateness_ns": actual_start - start_ns,
                "slot_overrun": False,
                "hardware_timed": False,
            }
        finally:
            self.session.stop_tx()

    def send_burst_at(self, iq, reservation, *, device_time_s: float,
                      timeout: float = 0.1) -> dict:
        """Transmit a burst using UHD hardware-time metadata, not host sleep."""
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 10:
            raise ValueError("timeout must be in (0, 10]")
        start_ns, end_ns, count, rate = self._reservation(reservation)
        samples = self._validate_iq(iq, count)
        when = float(device_time_s)
        if not math.isfinite(when) or when < 0:
            raise ValueError("device_time_s must be finite and non-negative")
        if not math.isclose(when, start_ns / 1_000_000_000, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("device_time_s must match the TDD reservation start")
        duration_ns = math.ceil(count * 1_000_000_000 / rate)
        if duration_ns > end_ns - start_ns:
            raise ValueError("IQ burst cannot fit its reserved TDD interval")
        if not callable(getattr(self.session, "send_at", None)):
            raise NotImplementedError("RadioSession backend has no hardware-time TX")
        self.session.start_tx()
        sent = 0
        try:
            while sent < count:
                block = samples[:, sent:min(count, sent + self.session.max_block)]
                block_time = when + sent / rate
                written = self.session.send_at(block, block_time, timeout=timeout)
                if type(written) is not int or written <= 0 or written > block.shape[1]:
                    raise RuntimeError("UHD timed TX returned an invalid or stalled write")
                sent += written
            return {
                "samples_sent": sent,
                "device_start_time_s": when,
                "device_end_time_s": when + sent / rate,
                "slot_start_ns": start_ns,
                "slot_end_ns": end_ns,
                "slot_overrun": False,
                "hardware_timed": True,
            }
        finally:
            self.session.stop_tx()

    def receive_burst_at(self, reservation, *, device_time_s: float,
                         timeout: float = 0.1) -> tuple[np.ndarray, dict]:
        """Capture a reserved burst using a finite UHD hardware-time RX command."""
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 10:
            raise ValueError("timeout must be in (0, 10]")
        start_ns, end_ns, count, rate = self._reservation(reservation)
        when = float(device_time_s)
        if not math.isfinite(when) or when < 0:
            raise ValueError("device_time_s must be finite and non-negative")
        if not math.isclose(when, start_ns / 1_000_000_000, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("device_time_s must match the TDD reservation start")
        duration_ns = math.ceil(count * 1_000_000_000 / rate)
        if duration_ns > end_ns - start_ns:
            raise ValueError("RX burst cannot fit its reserved TDD interval")
        if not callable(getattr(self.session, "receive_at", None)):
            raise NotImplementedError("RadioSession backend has no hardware-time RX")
        channels = len(self.session.config.channels)
        result = np.empty((channels, count), dtype=np.complex64)
        received = 0
        while received < count:
            block_count = min(self.session.max_block, count - received)
            block = self.session.receive_at(
                block_count, when + received / rate, timeout=timeout
            )
            if (block.ndim != 2 or block.shape[0] != channels
                    or not 0 < block.shape[1] <= block_count):
                raise RuntimeError("UHD timed RX returned an invalid or empty block")
            result[:, received:received + block.shape[1]] = block
            received += block.shape[1]
        return result, {
            "samples_received": received,
            "device_start_time_s": when,
            "device_end_time_s": when + received / rate,
            "slot_start_ns": start_ns,
            "slot_end_ns": end_ns,
            "slot_overrun": False,
            "hardware_timed": True,
        }

    def receive_burst(self, reservation, *, timeout: float = 0.1) -> tuple[np.ndarray, dict]:
        """Receive the exact reserved sample count; reject late/overrunning RX."""
        start_ns, end_ns, count, rate = self._reservation(reservation)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 10:
            raise ValueError("timeout must be in (0, 10]")
        duration_ns = math.ceil(count * 1_000_000_000 / rate)
        if duration_ns > end_ns - start_ns:
            raise ValueError("RX burst cannot fit its reserved TDD interval")
        if self.clock_ns() > start_ns:
            raise TimeoutError("RX reservation start has already passed")
        channels = len(self.session.config.channels)
        result = np.empty((channels, count), dtype=np.complex64)
        self.session.start_rx()
        actual_start = None
        received = 0
        try:
            self.wait_until_ns(start_ns)
            actual_start = self.clock_ns()
            if actual_start > start_ns + self.maximum_lateness_ns:
                raise TimeoutError("RX stream started outside the allowed TDD start tolerance")
            if actual_start + duration_ns > end_ns:
                raise TimeoutError("RX burst would cross the reserved TDD slot")
            while received < count:
                block = self.session.receive(min(self.session.max_block, count - received), timeout=timeout)
                if block.ndim != 2 or block.shape[0] != channels or not 0 < block.shape[1] <= count - received:
                    raise RuntimeError("UHD RX returned an invalid or empty block")
                result[:, received:received + block.shape[1]] = block
                received += block.shape[1]
            actual_end = self.clock_ns()
            if actual_end > end_ns:
                raise TimeoutError("UHD RX completed after the reserved TDD slot")
            return result, {
                "samples_received": received,
                "actual_start_ns": actual_start,
                "actual_end_ns": actual_end,
                "start_lateness_ns": actual_start - start_ns,
                "slot_overrun": False,
            }
        finally:
            self.session.stop_rx()
