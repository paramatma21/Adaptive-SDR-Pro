from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.connection import ConnectionRole
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.tdd import TddConfig, TddPlan
from adaptive_sdr.security import SecureChannel, SecureTddScheduledPort


def test_secure_tdd_mac_phy_delivers_payloads_in_both_directions():
    plan = TddPlan(TddConfig(
        initiator_slot_ns=20_000_000,
        responder_slot_ns=20_000_000,
        guard_ns=500_000,
    ))
    session_id = b"software-secure-session"
    key_ab, key_ba = b"A" * 32, b"B" * 32
    port_a = SecureTddScheduledPort(
        plan, ConnectionRole.INITIATOR, 11, 22,
        secure_channel=SecureChannel(key_ab, key_ba, session_id),
        sample_rate_hz=4e6,
    )
    port_b = SecureTddScheduledPort(
        plan, ConnectionRole.RESPONDER, 22, 11,
        secure_channel=SecureChannel(key_ba, key_ab, session_id),
        sample_rate_hz=4e6,
    )
    payload_a = b"secure MAC/PHY A to B"
    payload_b = b"secure MAC/PHY B to A"
    packet_a = MacPacket(
        11, 22, 1001, 4, PacketKind.DATA, DeliveryPolicy.RELIABLE, payload_a
    )
    packet_b = MacPacket(
        22, 11, 2001, 4, PacketKind.DATA, DeliveryPolicy.RELIABLE, payload_b
    )

    burst_a = port_a.prepare(packet_a, 1, "BPSK", "none", 0)
    received_b = port_b.receive(
        burst_a.iq, noise_variance=1e-3,
        start_ns=burst_a.reservation.start_ns,
        received_ns=burst_a.reservation.end_ns,
    )
    assert [item.packet for item in received_b.accepted] == [packet_a]

    burst_b = port_b.prepare(packet_b, 1, "BPSK", "none", 20_500_000)
    received_a = port_a.receive(
        burst_b.iq, noise_variance=1e-3,
        start_ns=burst_b.reservation.start_ns,
        received_ns=burst_b.reservation.end_ns,
    )
    assert [item.packet for item in received_a.accepted] == [packet_b]

    assert port_a.secure_codec is not None
    assert port_b.secure_codec is not None
