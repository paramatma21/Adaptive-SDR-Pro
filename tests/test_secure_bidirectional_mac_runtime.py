from pathlib import Path

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.architecture import DeliveryPolicy, PhyTxResult, ServiceRequest
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.runtime import MacNodeRuntime
from adaptive_sdr.mac.tdd import TddConfig, TddPlan
from adaptive_sdr.security import SecureChannel, SecureTddScheduledPort


def _connected_pair():
    a = ConnectionEndpoint(11, 22, ConnectionRole.INITIATOR, nonce_factory=lambda: 101)
    b = ConnectionEndpoint(22, 11, ConnectionRole.RESPONDER, nonce_factory=lambda: 202)
    request = a.start(0)
    response = b.on_packet(request, 1)
    confirm = a.on_packet(response, 2)
    ready = b.on_packet(confirm, 3)
    a.on_packet(ready, 4)

    plan = TddPlan(TddConfig(
        initiator_slot_ns=20_000_000,
        responder_slot_ns=20_000_000,
        guard_ns=500_000,
    ))
    session_id = b"software-secure-session"
    key_ab, key_ba = b"A" * 32, b"B" * 32
    port_a = SecureTddScheduledPort(
        plan, ConnectionRole.INITIATOR, 11, 22, a.limits,
        sample_rate_hz=4e6,
        secure_channel=SecureChannel(key_ab, key_ba, session_id),
    )
    port_b = SecureTddScheduledPort(
        plan, ConnectionRole.RESPONDER, 22, 11, b.limits,
        sample_rate_hz=4e6,
        secure_channel=SecureChannel(key_ba, key_ab, session_id),
    )
    model = CompactModel.load(
        Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
    )
    return (
        MacNodeRuntime(a, port_a, model),
        port_a,
        MacNodeRuntime(b, port_b, model),
        port_b,
    )


def _deliver_until_payload(tx_node, tx_port, rx_node, rx_port, phy_sequence, now_ns, expected_payload):
    for _ in range(32):
        lease = tx_node.prepare_next(phy_sequence, now_ns)
        if lease is None:
            raise AssertionError("MAC TX queue became idle before payload delivery")
        burst = lease.adaptive.burst
        tx_node.complete(
            lease.lease_id,
            PhyTxResult(phy_sequence, True, burst.reservation.end_ns),
        )
        received = rx_port.receive(
            burst.iq,
            noise_variance=1e-3,
            start_ns=burst.reservation.start_ns,
            received_ns=burst.reservation.end_ns,
        )
        delivered = rx_node.receive(received, burst.iq, burst.reservation.end_ns)
        next_time = burst.reservation.end_ns
        if any(item.payload == expected_payload for item in delivered):
            return burst, delivered, next_time
        now_ns = next_time
        phy_sequence = (phy_sequence + 1) & 0xFFFFFFFF
    raise AssertionError("MAC did not deliver the expected payload within 32 scheduled bursts")

def test_secure_mac_runtime_delivers_reliable_payloads_in_both_directions():
    node_a, port_a, node_b, port_b = _connected_pair()
    payload_a = b"secure bidirectional A to B"
    payload_b = b"secure bidirectional B to A"

    node_a.submit(
        ServiceRequest(1, 4, payload_a, DeliveryPolicy.RELIABLE, 0),
        0,
    )
    burst_a, delivered_b, now_ns = _deliver_until_payload(
        node_a, port_a, node_b, port_b, 1, 0, payload_a
    )

    node_b.submit(
        ServiceRequest(1, 4, payload_b, DeliveryPolicy.RELIABLE, now_ns),
        now_ns,
    )
    burst_b, delivered_a, _ = _deliver_until_payload(
        node_b, port_b, node_a, port_a, 1, now_ns, payload_b
    )

    assert port_a.secure_codec is not None
    assert port_b.secure_codec is not None
    assert burst_a.packet.payload == payload_a
    assert burst_b.packet.payload == payload_b
    node_a.close()
    node_b.close()
