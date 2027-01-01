"""Dedicated producer/consumer pump for one TDD direction at a time."""
from queue import Queue, Empty, Full
from threading import Event, Thread, Lock
import numpy as np


class StreamPump:
    def __init__(self, session, direction, block=4096, capacity=8, timeout=0.1):
        if direction not in ("tx", "rx") or not 1 <= block <= session.max_block or capacity < 1 or not 0 < timeout <= 1:
            raise ValueError("invalid pump settings")
        self.session = session
        self.direction = direction
        self.block = block
        self.timeout = timeout
        self.queue = Queue(capacity)
        # One slot may be in flight while up to capacity slots wait.
        # Reuse these fixed-size arrays instead of allocating on every submit.
        self._tx_buffers = (
            [np.empty((len(session.config.channels), block), dtype=np.complex64)
             for _ in range(capacity + 1)]
            if direction == "tx" else []
        )
        self._free_tx_buffers = Queue(capacity + 1)
        for buffer in self._tx_buffers:
            self._free_tx_buffers.put_nowait(buffer)
        self.tx_buffer_count = len(self._tx_buffers)
        self.tx_blocks_submitted = 0
        self.stop_event = Event()
        self.draining = Event()
        self.submit_lock = Lock()
        self.thread = None
        self.error = None
        self.samples = 0
        self.empty_reads = 0
        self.backpressure = 0

    def start(self):
        if self.thread is not None:
            raise RuntimeError("pump already started")
        getattr(self.session, "start_" + self.direction)()
        self.thread = Thread(target=self._run, name="asdr-" + self.direction)
        self.thread.start()
        return self

    def _run(self):
        try:
            while not self.stop_event.is_set():
                if self.direction == "tx":
                    try:
                        x = self.queue.get(timeout=self.timeout)
                    except Empty:
                        if self.draining.is_set():
                            break
                        continue
                    try:
                        offset = 0
                        while offset < x.shape[1] and not self.stop_event.is_set():
                            n = self.session.send(x[:, offset:], timeout=self.timeout)
                            if n <= 0 or n > x.shape[1] - offset:
                                raise RuntimeError("invalid or stalled TX write")
                            offset += n
                            self.samples += n
                    finally:
                        self._free_tx_buffers.put_nowait(x)
                else:
                    x = self.session.receive(self.block, timeout=self.timeout)
                    if not x.shape[1]:
                        self.empty_reads += 1
                        continue
                    self.samples += x.shape[1]
                    while not self.stop_event.is_set():
                        try:
                            self.queue.put(x, timeout=self.timeout)
                            break
                        except Full:
                            self.backpressure += 1
        except Exception as exc:
            self.error = exc
            self.stop_event.set()
        finally:
            try:
                getattr(self.session, "stop_" + self.direction)()
            except Exception as exc:
                if self.error is None:
                    self.error = exc

    def _check(self, direction):
        if self.error is not None:
            raise RuntimeError("stream pump failed") from self.error
        if self.direction != direction or self.thread is None or self.stop_event.is_set():
            raise RuntimeError("pump unavailable")

    def submit(self, samples):
        self._check("tx")
        x = np.asarray(samples, dtype=np.complex64)
        if x.shape != (len(self.session.config.channels), self.block) or not np.isfinite(x).all():
            raise ValueError("invalid TX block")
        with self.submit_lock:
            self._check('tx')
            if self.draining.is_set():
                raise RuntimeError('TX queue is draining')
            try:
                slot = self._free_tx_buffers.get_nowait()
            except Empty:
                raise Full
            try:
                np.copyto(slot, x, casting="no")
                self.queue.put_nowait(slot)
            except Exception:
                self._free_tx_buffers.put_nowait(slot)
                raise
            self.tx_blocks_submitted += 1

    def read(self):
        self._check("rx")
        return self.queue.get(timeout=self.timeout)

    def close(self, *, drain=True):
        with self.submit_lock:
            if drain and self.direction == 'tx':
                self.draining.set()
            else:
                self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                self.stop_event.set()
                raise TimeoutError("pump did not stop")
        if self.error is not None:
            raise RuntimeError("stream pump failed") from self.error
