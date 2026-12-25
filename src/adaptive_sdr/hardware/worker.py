"""Bounded asynchronous command worker for a persistent radio session."""
from concurrent.futures import Future
from queue import Queue, Full
from threading import Lock, Thread
import numpy as np


class RadioWorker:
    """Single I/O owner; serializes TDD operations without blocking callers."""
    def __init__(self, session, capacity=8):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.session = session
        self._queue = Queue(capacity)
        self._lock = Lock()
        self._thread = None
        self._accepting = False

    def start(self):
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("worker already started")
            self.session.open()
            self._thread = Thread(target=self._run, name="asdr-radio")
            self._accepting = True
            self._thread.start()
        return self

    def _run(self):
        while True:
            job = self._queue.get()
            if job is None:
                return
            future, fn, args, kwargs = job
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(fn(*args, **kwargs))
                except Exception as exc:
                    future.set_exception(exc)

    def _submit(self, fn, *args, **kwargs):
        with self._lock:
            if not self._accepting:
                raise RuntimeError("worker not running")
            future = Future()
            try:
                self._queue.put_nowait((future, fn, args, kwargs))
            except Full:
                raise BufferError("radio command queue full") from None
            return future

    def send(self, samples, timeout=0.1):
        x = np.asarray(samples, dtype=np.complex64)
        if x.ndim != 2 or x.shape[0] != len(self.session.config.channels) or not 0 < x.shape[1] <= self.session.max_block:
            raise ValueError("invalid IQ block")
        return self._submit(self.session.send, x.copy(), timeout=timeout)

    def receive(self, count, timeout=0.1):
        return self._submit(self.session.receive, count, timeout=timeout)

    def start_rx(self):
        return self._submit(self.session.start_rx)

    def stop_rx(self):
        return self._submit(self.session.stop_rx)

    def start_tx(self):
        return self._submit(self.session.start_tx)

    def stop_tx(self):
        return self._submit(self.session.stop_tx)

    def close(self):
        with self._lock:
            if not self._accepting:
                return
            self._accepting = False
            thread = self._thread
        self._queue.put(None)
        thread.join()
        try:
            self.session.close()
        finally:
            with self._lock:
                self._thread = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
