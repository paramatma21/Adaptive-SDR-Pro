from queue import Queue
from threading import Thread
from types import SimpleNamespace

from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.security import DeviceIdentity, TrustStore, UhdSecurePeerHandshake


def _established_pair():
    a = ConnectionEndpoint(11, 22, ConnectionRole.INITIATOR, nonce_factory=lambda: 111)
    b = ConnectionEndpoint(22, 11, ConnectionRole.RESPONDER, nonce_factory=lambda: 222)
    request = a.start(0)
    response = b.on_packet(request, 1)
    confirm = a.on_packet(response, 2)
    ready = b.on_packet(confirm, 3)
    a.on_packet(ready, 4)
    return a, b


class _FakeEndpoint:
    def __init__(self, local, peer, role):
        self.port = SimpleNamespace(
            local_address=local,
            peer_address=peer,
            scheduler=SimpleNamespace(role=role),
        )
        self.inbox = Queue()
        self.peer_endpoint = None

    def send_packet(self, packet, **kwargs):
        self.peer_endpoint.inbox.put(packet)

    def receive_peer_slot(self, timeout=0.25):
        packet = self.inbox.get(timeout=timeout)
        return SimpleNamespace(
            result=SimpleNamespace(
                accepted=(SimpleNamespace(packet=packet),)
            )
        )


def test_mutual_device_authentication_over_tdd_control_packets():
    a, b = _established_pair()
    alice = DeviceIdentity.generate("alice-radio")
    bob = DeviceIdentity.generate("bob-radio")
    alice_trust = TrustStore({"bob-radio": bob.public_key_bytes})
    bob_trust = TrustStore({"alice-radio": alice.public_key_bytes})
    endpoint_a = _FakeEndpoint(11, 22, ConnectionRole.INITIATOR)
    endpoint_b = _FakeEndpoint(22, 11, ConnectionRole.RESPONDER)
    endpoint_a.peer_endpoint = endpoint_b
    endpoint_b.peer_endpoint = endpoint_a

    result = {}
    failures = []

    def responder():
        try:
            result["bob"] = UhdSecurePeerHandshake.establish(
                b, endpoint_b, bob, bob_trust, timeout_s=2.0,
                expected_peer_device_id="alice-radio"
            )
        except Exception as exc:
            failures.append(exc)

    thread = Thread(target=responder)
    thread.start()
    result["alice"] = UhdSecurePeerHandshake.establish(
        a, endpoint_a, alice, alice_trust, timeout_s=2.0,
        expected_peer_device_id="bob-radio"
    )
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert not failures
    wire = result["alice"].encrypt(b"authenticated multimedia payload")
    assert result["bob"].decrypt(wire) == b"authenticated multimedia payload"
    reply = result["bob"].encrypt(b"peer acknowledgement")
    assert result["alice"].decrypt(reply) == b"peer acknowledgement"
