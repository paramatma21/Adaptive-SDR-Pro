"""Thread-safe multi-node registry with expiry and connection health telemetry."""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time

from adaptive_sdr.networking.discovery import NodeAdvertisement


@dataclass(frozen=True, slots=True)
class NodeSnapshot:
    advertisement: NodeAdvertisement
    last_seen: float
    online: bool


class NodeRegistry:
    def __init__(self):
        self._nodes: dict[str, tuple[NodeAdvertisement, float]] = {}
        self._lock = threading.RLock()

    def observe(self, node: NodeAdvertisement, now: float | None = None) -> None:
        if not isinstance(node, NodeAdvertisement):
            raise ValueError("expected NodeAdvertisement")
        current = time.monotonic() if now is None else now
        if not isinstance(current, (int, float)) or current < 0:
            raise ValueError("invalid monotonic timestamp")
        with self._lock:
            old = self._nodes.get(node.device_id)
            if old is None or node.timestamp >= old[0].timestamp:
                self._nodes[node.device_id] = (node, float(current))

    def remove(self, device_id: str) -> bool:
        with self._lock:
            return self._nodes.pop(device_id, None) is not None

    def snapshot(self, now: float | None = None) -> tuple[NodeSnapshot, ...]:
        current = time.monotonic() if now is None else now
        if not isinstance(current, (int, float)) or current < 0:
            raise ValueError("invalid monotonic timestamp")
        with self._lock:
            result = []
            for node, seen in self._nodes.values():
                online = current - seen <= node.ttl_seconds
                result.append(NodeSnapshot(node, seen, online))
            return tuple(sorted(result, key=lambda item: item.advertisement.device_id))

    def prune(self, now: float | None = None) -> int:
        current = time.monotonic() if now is None else now
        with self._lock:
            expired = [key for key, (node, seen) in self._nodes.items()
                       if current - seen > node.ttl_seconds]
            for key in expired:
                del self._nodes[key]
            return len(expired)


@dataclass(frozen=True, slots=True)
class PeerHealth:
    peer_id: str
    connected: bool
    last_activity: float
    missed_heartbeats: int


class NetworkMonitor:
    def __init__(self, heartbeat_timeout: float = 5.0):
        if not isinstance(heartbeat_timeout, (int, float)) or heartbeat_timeout <= 0:
            raise ValueError("heartbeat_timeout must be positive")
        self.heartbeat_timeout = float(heartbeat_timeout)
        self._peers: dict[str, tuple[float, int]] = {}
        self._lock = threading.RLock()

    def touch(self, peer_id: str, now: float | None = None) -> None:
        if not isinstance(peer_id, str) or not peer_id:
            raise ValueError("peer_id is required")
        current = time.monotonic() if now is None else now
        with self._lock:
            self._peers[peer_id] = (float(current), 0)

    def miss_heartbeat(self, peer_id: str) -> None:
        with self._lock:
            last, misses = self._peers.get(peer_id, (0.0, 0))
            self._peers[peer_id] = (last, misses + 1)

    def snapshot(self, now: float | None = None) -> tuple[PeerHealth, ...]:
        current = time.monotonic() if now is None else now
        with self._lock:
            return tuple(PeerHealth(peer, current-last <= self.heartbeat_timeout,
                                    last, misses)
                         for peer, (last, misses) in sorted(self._peers.items()))
