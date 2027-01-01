"""File/data SDU adapter that submits through the live MAC runtime."""
from __future__ import annotations

from collections import deque
import hashlib
from dataclasses import dataclass
from threading import RLock

from adaptive_sdr.desktop.services.mac import MacCommunicationService
from adaptive_sdr.desktop.services.transfer import (
    CompletedTransfer,
    FileDataTransferService,
    FileDataTransferSnapshot,
    _KIND_DATA,
    _KIND_FILE,
)
from adaptive_sdr.mac.architecture import DeliveryPolicy


@dataclass(frozen=True, slots=True)
class MacTransferSubmission:
    transfer_id: int
    stream_id: int
    kind: str
    name: str | None
    size_bytes: int
    sha256: str
    accepted: bool


class MacFileDataTransferService:
    """Send file/data envelopes as reliable SDUs through the active MAC queue.

    Unlike FileDataTransferService's standalone fragmentation endpoint, this
    adapter does not create a parallel fragmentation/ARQ path. The live
    MacNodeRuntime owns fragmentation, sequence numbering, retransmission,
    acknowledgements and reassembly.
    """

    submits_via_mac = True

    def __init__(
        self,
        mac: MacCommunicationService,
        *,
        stream_id: int = 4,
        receive_limit: int = 32,
    ) -> None:
        if not isinstance(mac, MacCommunicationService):
            raise ValueError("expected a MacCommunicationService")
        if type(stream_id) is not int or not 1 <= stream_id <= 0xFFFFFFFF:
            raise ValueError("transfer stream ID must be a positive uint32")
        if type(receive_limit) is not int or receive_limit < 1:
            raise ValueError("receive_limit must be positive")
        self.mac = mac
        self.stream_id = stream_id
        self._receive_limit = receive_limit
        self._completed = deque()
        self._next_id = 1
        self._outgoing = self._outgoing_bytes = 0
        self._incoming = self._incoming_bytes = self._rejected = 0
        self._last_error = None
        self._closed = False
        self._lock = RLock()
        self.mac.add_delivery_handler(self._on_delivery)

    def _send(self, kind: int, name: bytes, payload: bytes) -> MacTransferSubmission:
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("transfer payload must be nonempty bytes")
        with self._lock:
            if self._closed:
                raise RuntimeError("MAC file/data transfer service is closed")
            if self._next_id > 0xFFFFFFFFFFFFFFFF:
                raise OverflowError("transfer ID space exhausted")
            transfer_id = self._next_id
            self._next_id += 1
            envelope = FileDataTransferService._encode(kind, name, payload)
            result = self.mac.submit(
                envelope, stream_id=self.stream_id, policy=DeliveryPolicy.RELIABLE
            )
            if not result.accepted:
                raise BufferError("MAC flow controller did not admit the transfer SDU")
            self._outgoing += 1
            self._outgoing_bytes += len(payload)
            return MacTransferSubmission(
                transfer_id, self.stream_id,
                "file" if kind == _KIND_FILE else "data",
                name.decode("utf-8") if name else None,
                len(payload), hashlib.sha256(payload).hexdigest(), True,
            )

    def send_data(self, payload: bytes) -> MacTransferSubmission:
        return self._send(_KIND_DATA, b"", payload)

    def send_file(self, filename: str, payload: bytes, *, stream_id: int | None = None,
                  now_ns: int | None = None) -> MacTransferSubmission:
        # stream_id/now_ns are accepted for compatibility with the desktop
        # transfer button; this service owns its reserved stream and hardware clock.
        if stream_id is not None and stream_id != self.stream_id:
            raise ValueError("transfer stream is configured by the MAC adapter")
        name = FileDataTransferService._filename(filename)
        return self._send(_KIND_FILE, name, payload)

    def _on_delivery(self, indication) -> None:
        if getattr(indication, "stream_id", None) != self.stream_id:
            return
        try:
            kind, name, payload, digest = FileDataTransferService._decode(
                indication.payload
            )
            with self._lock:
                if self._closed:
                    return
                completed = CompletedTransfer(
                    self._incoming + 1, self.stream_id, kind, name, payload,
                    digest, indication.received_ns,
                )
                if len(self._completed) >= self._receive_limit:
                    self._completed.popleft()
                    self._rejected += 1
                self._completed.append(completed)
                self._incoming += 1
                self._incoming_bytes += len(payload)
        except (ValueError, TypeError, AttributeError) as exc:
            with self._lock:
                self._rejected += 1
                self._last_error = f"{type(exc).__name__}: {exc}"

    def receive_completed(self, maximum: int | None = None) -> tuple[CompletedTransfer, ...]:
        if maximum is not None and (type(maximum) is not int or maximum < 1):
            raise ValueError("maximum must be positive or None")
        with self._lock:
            count = len(self._completed) if maximum is None else min(
                maximum, len(self._completed)
            )
            return tuple(self._completed.popleft() for _ in range(count))

    def snapshot(self) -> FileDataTransferSnapshot:
        with self._lock:
            return FileDataTransferSnapshot(
                not self._closed, self._outgoing, self._outgoing_bytes,
                self._incoming, self._incoming_bytes, self._rejected,
                self._last_error,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._completed.clear()
        self.mac.remove_delivery_handler(self._on_delivery)
