"""Background desktop service for the live bidirectional MAC runtime."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, RLock, Thread
from typing import Callable

from adaptive_sdr.mac.architecture import DeliveryPolicy, ServiceRequest, UINT64_MAX
from adaptive_sdr.mac.runtime import UhdMacRuntime


@dataclass(frozen=True, slots=True)
class MacCommunicationSnapshot:
    active: bool
    worker_alive: bool
    submitted_sdus: int
    delivered_sdus: int
    queued_deliveries: int
    dropped_deliveries: int
    errors: int
    last_error: str | None


class MacCommunicationService:
    """Own the background packet pump and application SDU boundary.

    The supplied UhdMacRuntime must already have completed the peer handshake.
    Applications submit immutable SDUs; fragmentation, sequencing, ARQ,
    receiver feedback, QoS and adaptive PHY preparation remain in the MAC
    runtime. Decoded indications are queued for application/media consumers.
    """

    def __init__(
        self,
        runtime: UhdMacRuntime,
        *,
        on_delivery: Callable | None = None,
        delivery_queue_limit: int = 64,
        idle_wait_s: float = 0.002,
    ) -> None:
        if not isinstance(runtime, UhdMacRuntime):
            raise ValueError("expected an established UhdMacRuntime")
        if on_delivery is not None and not callable(on_delivery):
            raise ValueError("on_delivery must be callable")
        if type(delivery_queue_limit) is not int or delivery_queue_limit < 1:
            raise ValueError("delivery_queue_limit must be positive")
        if (isinstance(idle_wait_s, bool) or not isinstance(idle_wait_s, (int, float))
                or idle_wait_s <= 0):
            raise ValueError("idle_wait_s must be positive")
        self.runtime = runtime
        self._on_delivery = on_delivery
        self._limit = delivery_queue_limit
        self._idle_wait_s = float(idle_wait_s)
        self._deliveries = deque()
        self._handlers = [] if on_delivery is None else [on_delivery]
        self._lock = RLock()
        self._runtime_lock = RLock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._next_request_id = 1
        self._submitted = self._delivered = self._dropped = self._errors = 0
        self._last_error = None
        self._closed = False

    def start(self) -> MacCommunicationSnapshot:
        with self._lock:
            if self._closed or self._thread is not None:
                raise RuntimeError("MAC communication service cannot be started")
            self._stop.clear()
            self._thread = Thread(
                target=self._run, name="adaptive-sdr-mac", daemon=True
            )
            self._thread.start()
            return self.snapshot()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with self._runtime_lock:
                    result = self.runtime.service_once()
                for indication in result["delivered"]:
                    with self._lock:
                        if len(self._deliveries) >= self._limit:
                            self._deliveries.popleft()
                            self._dropped += 1
                        self._deliveries.append(indication)
                        self._delivered += 1
                    with self._lock:
                        handlers = tuple(self._handlers)
                    for handler in handlers:
                        try:
                            handler(indication)
                        except Exception as exc:
                            with self._lock:
                                self._errors += 1
                                self._last_error = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                with self._lock:
                    self._errors += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                self._stop.set()
                break
            self._stop.wait(self._idle_wait_s)

    def add_delivery_handler(self, handler: Callable) -> None:
        if not callable(handler):
            raise ValueError("delivery handler must be callable")
        with self._lock:
            if self._closed:
                raise RuntimeError("MAC communication service is closed")
            if handler in self._handlers:
                raise ValueError("delivery handler is already registered")
            self._handlers.append(handler)

    def remove_delivery_handler(self, handler: Callable) -> None:
        with self._lock:
            if handler in self._handlers:
                self._handlers.remove(handler)

    @contextmanager
    def suspend_transport(self):
        """Pause all MAC pump/submission work during a guarded radio retune."""
        with self._runtime_lock:
            if self._closed:
                raise RuntimeError("MAC communication service is closed")
            yield

    def submit_request(self, request: ServiceRequest):
        """Submit a prebuilt MAC service request under the shared runtime lock."""
        if not isinstance(request, ServiceRequest):
            raise ValueError("expected a ServiceRequest")
        with self._runtime_lock:
            with self._lock:
                if self._closed or self._thread is None or not self._thread.is_alive():
                    raise RuntimeError("MAC communication service is not running")
                now_ns = self.runtime.radio_endpoint.session.hardware_time_ns()
                if request.submitted_ns > now_ns:
                    raise ValueError("prebuilt MAC request timestamp is in the future")
                result = self.runtime.node.submit(request, now_ns)
                if result.accepted:
                    self._submitted += 1
                return result

    def submit(
        self,
        payload: bytes,
        *,
        stream_id: int,
        policy: DeliveryPolicy = DeliveryPolicy.RELIABLE,
    ):
        """Submit one application SDU using the radio's hardware timebase."""
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("SDU payload must be nonempty immutable bytes")
        if type(stream_id) is not int or not 0 <= stream_id <= 0xFFFFFFFF:
            raise ValueError("invalid stream ID")
        if not isinstance(policy, DeliveryPolicy):
            raise ValueError("invalid delivery policy")
        with self._runtime_lock:
            with self._lock:
                if self._closed or self._thread is None or not self._thread.is_alive():
                    raise RuntimeError("MAC communication service is not running")
                if self._next_request_id > UINT64_MAX:
                    raise OverflowError("application request ID space exhausted")
                request_id = self._next_request_id
                self._next_request_id += 1
                now_ns = self.runtime.radio_endpoint.session.hardware_time_ns()
                request = ServiceRequest(request_id, stream_id, payload, policy, now_ns)
                result = self.runtime.node.submit(request, now_ns)
                if result.accepted:
                    self._submitted += 1
                return result

    def receive_deliveries(self, maximum: int | None = None) -> tuple:
        """Return and remove up to maximum completed application SDUs."""
        if maximum is not None and (type(maximum) is not int or maximum < 1):
            raise ValueError("maximum must be positive or None")
        with self._lock:
            count = len(self._deliveries) if maximum is None else min(
                maximum, len(self._deliveries)
            )
            return tuple(self._deliveries.popleft() for _ in range(count))

    def snapshot(self) -> MacCommunicationSnapshot:
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
            return MacCommunicationSnapshot(
                alive and not self._closed, alive, self._submitted,
                self._delivered, len(self._deliveries), self._dropped,
                self._errors, self._last_error,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
            if thread.is_alive():
                with self._lock:
                    self._errors += 1
                    self._last_error = "MAC worker did not stop within five seconds"
        self.runtime.close()
        with self._lock:
            self._deliveries.clear()
