"""Bounded UDP multicast discovery; advertisements are hints, not authenticated identities."""
from __future__ import annotations

from dataclasses import dataclass
import json
import socket
import time


@dataclass(frozen=True, slots=True)
class NodeAdvertisement:
    device_id: str
    mac_address: int
    host: str
    port: int
    capabilities: tuple[str, ...] = ()
    timestamp: float = 0.0
    ttl_seconds: float = 10.0

    def __post_init__(self):
        if not isinstance(self.device_id, str) or not self.device_id or len(self.device_id.encode()) > 128:
            raise ValueError("invalid device_id")
        if type(self.mac_address) is not int or not 1 <= self.mac_address < 0xFFFFFFFF:
            raise ValueError("invalid unicast MAC address")
        if not isinstance(self.host, str) or not self.host or len(self.host) > 255:
            raise ValueError("invalid host")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("invalid UDP port")
        if not isinstance(self.capabilities, tuple) or len(self.capabilities) > 64:
            raise ValueError("capabilities must be a tuple of at most 64 items")
        if any(not isinstance(x, str) or not x or len(x) > 64 for x in self.capabilities):
            raise ValueError("invalid capability")
        if not isinstance(self.timestamp, (int, float)) or self.timestamp < 0:
            raise ValueError("invalid timestamp")
        if not isinstance(self.ttl_seconds, (int, float)) or not 0.1 <= self.ttl_seconds <= 300:
            raise ValueError("TTL must be in [0.1, 300] seconds")

    def encode(self) -> bytes:
        body = {"v": 1, "device_id": self.device_id, "mac": self.mac_address,
                "host": self.host, "port": self.port, "capabilities": list(self.capabilities),
                "timestamp": float(self.timestamp), "ttl": float(self.ttl_seconds)}
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(raw) > 4096:
            raise ValueError("discovery advertisement too large")
        return raw

    @classmethod
    def decode(cls, raw: bytes) -> "NodeAdvertisement":
        if not isinstance(raw, bytes) or not 1 <= len(raw) <= 4096:
            raise ValueError("invalid discovery datagram size")
        try:
            obj = json.loads(raw)
            if set(obj) != {"v", "device_id", "mac", "host", "port", "capabilities", "timestamp", "ttl"} or obj["v"] != 1:
                raise ValueError
            if not isinstance(obj["capabilities"], list):
                raise ValueError
            return cls(obj["device_id"], obj["mac"], obj["host"], obj["port"],
                       tuple(obj["capabilities"]), obj["timestamp"], obj["ttl"])
        except Exception as exc:
            raise ValueError("malformed discovery advertisement") from exc


class DiscoveryService:
    """Explicitly managed multicast socket. Caller must close it."""
    def __init__(self, group: str = "239.255.42.99", port: int = 45454,
                 interface: str = "0.0.0.0"):
        socket.inet_aton(group)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid discovery port")
        socket.inet_aton(interface)
        self.group, self.port, self.interface = group, port, interface
        self._socket: socket.socket | None = None

    def open(self) -> None:
        if self._socket is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", self.port))
            membership = socket.inet_aton(self.group) + socket.inet_aton(self.interface)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
            sock.settimeout(0.5)
        except Exception:
            sock.close()
            raise
        self._socket = sock

    def advertise(self, node: NodeAdvertisement) -> None:
        if self._socket is None:
            raise RuntimeError("discovery service is not open")
        self._socket.sendto(node.encode(), (self.group, self.port))

    def receive(self, timeout: float = 0.5) -> NodeAdvertisement | None:
        if self._socket is None:
            raise RuntimeError("discovery service is not open")
        if not isinstance(timeout, (int, float)) or timeout < 0:
            raise ValueError("invalid receive timeout")
        self._socket.settimeout(timeout)
        try:
            raw, _ = self._socket.recvfrom(4097)
        except socket.timeout:
            return None
        return NodeAdvertisement.decode(raw)

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()
