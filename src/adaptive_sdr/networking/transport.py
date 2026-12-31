"""Bounded UDP transport with per-peer authenticated secure channels."""
from __future__ import annotations

import socket
import threading

from adaptive_sdr.security.channel import SecureChannel

MAX_DATAGRAM_BYTES = 65507


class SecurePeerNetwork:
    """One UDP socket and independent secure channel per explicitly paired peer."""
    def __init__(self, bind_host: str = "0.0.0.0", bind_port: int = 0,
                 max_datagram_bytes: int = 65507):
        if type(bind_port) is not int or not 0 <= bind_port <= 65535:
            raise ValueError("invalid bind port")
        if type(max_datagram_bytes) is not int or not 64 <= max_datagram_bytes <= MAX_DATAGRAM_BYTES:
            raise ValueError("invalid datagram limit")
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind((bind_host, bind_port))
        self._socket.settimeout(0.5)
        self.max_datagram_bytes = max_datagram_bytes
        self._peers: dict[str, tuple[tuple[str, int], SecureChannel]] = {}
        self._lock = threading.RLock()
        self._closed = False

    @property
    def local_address(self) -> tuple[str, int]:
        return self._socket.getsockname()

    def add_peer(self, peer_id: str, address: tuple[str, int], channel: SecureChannel) -> None:
        if not isinstance(peer_id, str) or not peer_id or not isinstance(address, tuple) or len(address) != 2:
            raise ValueError("invalid peer")
        host, port = address
        if not isinstance(host, str) or not host or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid peer address")
        if not isinstance(channel, SecureChannel):
            raise ValueError("peer requires an established SecureChannel")
        with self._lock:
            if self._closed:
                raise RuntimeError("network is closed")
            self._peers[peer_id] = ((host, port), channel)

    def remove_peer(self, peer_id: str) -> bool:
        with self._lock:
            return self._peers.pop(peer_id, None) is not None

    def send(self, peer_id: str, plaintext: bytes, associated_data: bytes = b"") -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("network is closed")
            if peer_id not in self._peers:
                raise KeyError("peer has no authenticated session")
            address, channel = self._peers[peer_id]
            wire = channel.encrypt(plaintext, associated_data)
            if len(wire) > self.max_datagram_bytes:
                raise ValueError("encrypted datagram exceeds configured limit")
            return self._socket.sendto(wire, address)

    def receive(self, timeout: float = 0.5, associated_data: bytes = b"") -> tuple[str, bytes] | None:
        if not isinstance(timeout, (int, float)) or timeout < 0:
            raise ValueError("invalid timeout")
        with self._lock:
            if self._closed:
                raise RuntimeError("network is closed")
            self._socket.settimeout(timeout)
            try:
                wire, source = self._socket.recvfrom(self.max_datagram_bytes + 1)
            except socket.timeout:
                return None
            if len(wire) > self.max_datagram_bytes:
                return None
            for peer_id, (address, channel) in self._peers.items():
                if address == source:
                    return peer_id, channel.decrypt(wire, associated_data)
            return None

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._socket.close()
                self._peers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
