import pytest

from adaptive_sdr.networking import NetworkMonitor, NodeAdvertisement, NodeRegistry
from adaptive_sdr.security import DeviceIdentity, TrustStore, accept_offer, create_offer, finish_handshake
from adaptive_sdr.networking.transport import SecurePeerNetwork


def test_discovery_advertisement_roundtrip_and_strict_validation():
    node = NodeAdvertisement("node-a", 11, "127.0.0.1", 5001,
                             ("sdr", "audio"), timestamp=10.0, ttl_seconds=3.0)
    assert NodeAdvertisement.decode(node.encode()) == node
    with pytest.raises(ValueError):
        NodeAdvertisement.decode(b'{"v":1}')
    with pytest.raises(ValueError):
        NodeAdvertisement("bad", 0, "127.0.0.1", 5001)


def test_registry_tracks_multiple_nodes_expires_and_ignores_older_updates():
    registry = NodeRegistry()
    a = NodeAdvertisement("a", 11, "127.0.0.1", 5001, timestamp=2, ttl_seconds=3)
    b = NodeAdvertisement("b", 12, "127.0.0.1", 5002, timestamp=1, ttl_seconds=10)
    registry.observe(a, now=100)
    registry.observe(b, now=100)
    registry.observe(NodeAdvertisement("a", 11, "127.0.0.2", 5001, timestamp=1), now=101)
    snapshot = registry.snapshot(now=102)
    assert len(snapshot) == 2
    assert snapshot[0].advertisement.host == "127.0.0.1"
    assert snapshot[0].online
    assert registry.prune(now=104) == 1
    assert [x.advertisement.device_id for x in registry.snapshot(now=104)] == ["b"]


def test_network_monitor_tracks_peer_activity_and_missed_heartbeats():
    monitor = NetworkMonitor(heartbeat_timeout=2)
    monitor.touch("peer-a", now=10)
    monitor.miss_heartbeat("peer-a")
    monitor.touch("peer-b", now=11)
    state = {x.peer_id: x for x in monitor.snapshot(now=13)}
    assert not state["peer-a"].connected
    assert state["peer-a"].missed_heartbeats == 1
    assert state["peer-b"].connected


def test_secure_peer_network_sends_to_multiple_authenticated_peers():
    a_id, b_id, c_id = (DeviceIdentity.generate(x) for x in ("a", "b", "c"))

    def pair(left, right):
        left_trust = TrustStore({right.device_id: right.public_key_bytes})
        right_trust = TrustStore({left.device_id: left.public_key_bytes})
        offer, left_eph = create_offer(left)
        response, right_channel = accept_offer(offer, right, right_trust)
        left_channel = finish_handshake(offer, response, left_eph, left_trust)
        return left_channel, right_channel

    a_b, b_a = pair(a_id, b_id)
    a_c, c_a = pair(a_id, c_id)
    with SecurePeerNetwork("127.0.0.1", 0) as a, \
         SecurePeerNetwork("127.0.0.1", 0) as b, \
         SecurePeerNetwork("127.0.0.1", 0) as c:
        a.add_peer("b", b.local_address, a_b)
        a.add_peer("c", c.local_address, a_c)
        b.add_peer("a", a.local_address, b_a)
        c.add_peer("a", a.local_address, c_a)
        a.send("b", b"private-to-b")
        a.send("c", b"private-to-c")
        assert b.receive(timeout=0.5) == ("a", b"private-to-b")
        assert c.receive(timeout=0.5) == ("a", b"private-to-c")
