"""Desktop file/data transfer service over the established MAC fragmentation layer."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from threading import RLock

from adaptive_sdr.mac.architecture import DeliveryPolicy, ServiceRequest
from adaptive_sdr.mac.fragmentation import (
    FragmentationEndpoint, FragmentedSdu, ReassembledSdu,
)

_MAGIC = b"AFDT"
_VERSION = 1
_HEADER = struct.Struct("!4sBBHQ32s")
_KIND_DATA = 1
_KIND_FILE = 2
_MAX_NAME_BYTES = 255


@dataclass(frozen=True, slots=True)
class TransferBatch:
    message_id: int
    stream_id: int
    kind: str
    name: str | None
    size_bytes: int
    sha256: str
    packets: tuple


@dataclass(frozen=True, slots=True)
class CompletedTransfer:
    message_id: int
    stream_id: int
    kind: str
    name: str | None
    payload: bytes
    sha256: str
    received_ns: int


@dataclass(frozen=True, slots=True)
class FileDataTransferSnapshot:
    active: bool
    outgoing_transfers: int
    outgoing_bytes: int
    incoming_transfers: int
    incoming_bytes: int
    rejected_transfers: int
    last_error: str | None


class FileDataTransferService:
    """Package files/data, fragment through the established MAC session, and verify reassembly.

    Returned MAC packets must still be submitted by the caller to its existing
    MAC/PHY scheduler. This service does not write files to disk, transmit IQ,
    or claim peer delivery from local packet creation.
    """

    def __init__(self, endpoint: FragmentationEndpoint, *, first_request_id: int = 1):
        if not isinstance(endpoint, FragmentationEndpoint):
            raise ValueError("expected an established FragmentationEndpoint")
        if type(first_request_id) is not int or first_request_id < 0:
            raise ValueError("invalid first request ID")
        self.endpoint = endpoint
        self._next_request_id = first_request_id
        self._outgoing = self._outgoing_bytes = 0
        self._incoming = self._incoming_bytes = self._rejected = 0
        self._last_error = None
        self._closed = False
        self._lock = RLock()

    @staticmethod
    def _filename(name: str) -> bytes:
        if not isinstance(name, str) or not name or name in (".", ".."):
            raise ValueError("file name must be a nonempty base name")
        if "/" in name or "\\" in name or "\x00" in name:
            raise ValueError("file name cannot contain a path or NUL")
        try:
            raw = name.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("file name is not valid UTF-8") from exc
        if not 1 <= len(raw) <= _MAX_NAME_BYTES:
            raise ValueError("file name exceeds 255 UTF-8 bytes")
        return raw

    @staticmethod
    def _encode(kind: int, name: bytes, payload: bytes) -> bytes:
        digest = hashlib.sha256(payload).digest()
        return _HEADER.pack(_MAGIC, _VERSION, kind, len(name), len(payload), digest) + name + payload

    @staticmethod
    def _decode(raw: bytes):
        if not isinstance(raw, bytes) or len(raw) < _HEADER.size:
            raise ValueError("truncated transfer envelope")
        magic, version, kind, name_len, payload_len, digest = _HEADER.unpack_from(raw)
        if magic != _MAGIC or version != _VERSION or kind not in (_KIND_DATA, _KIND_FILE):
            raise ValueError("unsupported transfer envelope")
        if name_len > _MAX_NAME_BYTES or len(raw) != _HEADER.size + name_len + payload_len:
            raise ValueError("invalid transfer envelope lengths")
        if (kind == _KIND_DATA and name_len != 0) or (kind == _KIND_FILE and name_len == 0):
            raise ValueError("invalid transfer name metadata")
        name_raw = raw[_HEADER.size:_HEADER.size + name_len]
        try:
            name = name_raw.decode("utf-8") if name_len else None
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 file name") from exc
        if name is not None and (
            name in (".", "..") or "/" in name or "\\" in name or "\x00" in name
        ):
            raise ValueError("received file name contains a path")
        payload = raw[_HEADER.size + name_len:]
        actual = hashlib.sha256(payload).digest()
        if actual != digest:
            raise ValueError("transfer SHA-256 mismatch")
        return ("file" if kind == _KIND_FILE else "data", name, payload, actual.hex())

    def _require_active(self):
        if self._closed or not self.endpoint.snapshot(0).active:
            raise RuntimeError("file/data transfer service is not active")

    def _send(self, kind: int, name: bytes, payload: bytes, stream_id: int,
              policy: DeliveryPolicy, now_ns: int) -> TransferBatch:
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("transfer payload must be nonempty bytes")
        if type(stream_id) is not int or stream_id < 0:
            raise ValueError("invalid stream ID")
        if not isinstance(policy, DeliveryPolicy):
            raise ValueError("invalid delivery policy")
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("invalid transfer timestamp")
        with self._lock:
            if self._closed:
                raise RuntimeError("file/data transfer service is closed")
            if self._next_request_id > 2**64 - 1:
                raise OverflowError("transfer request ID space exhausted")
            envelope = self._encode(kind, name, payload)
            request = ServiceRequest(
                self._next_request_id, stream_id, envelope, policy, now_ns
            )
            fragmented: FragmentedSdu = self.endpoint.fragment(request, now_ns)
            self._next_request_id += 1
            self._outgoing += 1
            self._outgoing_bytes += len(payload)
            return TransferBatch(
                fragmented.message_id, stream_id,
                "file" if kind == _KIND_FILE else "data",
                name.decode("utf-8") if name else None,
                len(payload), hashlib.sha256(payload).hexdigest(),
                fragmented.packets,
            )

    def send_data(self, payload: bytes, stream_id: int, now_ns: int,
                  policy: DeliveryPolicy = DeliveryPolicy.RELIABLE) -> TransferBatch:
        return self._send(_KIND_DATA, b"", payload, stream_id, policy, now_ns)

    def send_file(self, filename: str, payload: bytes, stream_id: int, now_ns: int,
                  policy: DeliveryPolicy = DeliveryPolicy.RELIABLE) -> TransferBatch:
        name = self._filename(filename)
        return self._send(_KIND_FILE, name, payload, stream_id, policy, now_ns)

    def receive_packet(self, packet, now_ns: int) -> CompletedTransfer | None:
        with self._lock:
            if self._closed:
                raise RuntimeError("file/data transfer service is closed")
            try:
                reassembled: ReassembledSdu | None = self.endpoint.on_packet(packet, now_ns)
                if reassembled is None:
                    return None
                kind, name, payload, digest = self._decode(reassembled.indication.payload)
                completed = CompletedTransfer(
                    reassembled.message_id, reassembled.indication.stream_id,
                    kind, name, payload, digest, reassembled.indication.received_ns,
                )
                self._incoming += 1
                self._incoming_bytes += len(payload)
                return completed
            except (ValueError, TypeError) as exc:
                self._rejected += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                raise

    def snapshot(self, now_ns: int) -> FileDataTransferSnapshot:
        with self._lock:
            active = not self._closed and self.endpoint.snapshot(now_ns).active
            return FileDataTransferSnapshot(
                active, self._outgoing, self._outgoing_bytes,
                self._incoming, self._incoming_bytes, self._rejected,
                self._last_error,
            )

    def close(self):
        with self._lock:
            self._closed = True
