from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.connection import ConnectionRole
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.tdd import TddConfig, TddPlan
from adaptive_sdr.security import SecureChannel, SecureTddScheduledPort


def _packet():
    return MacPacket(
        source=11, destination=22, packet_id=9001, stream_id=4,
        kind=PacketKind.DATA, policy=DeliveryPolicy.RELIABLE,
        payload=b"authenticated TDD MAC/PHY payload",
    )


def test_secure_tdd_ports_encrypt_and_decrypt_at_mac_phy_boundary():
    key_a, key_b = b"A" * 32, b"B" * 32
    session_id = b"secure-tdd-session"
    plan = TddPlan(TddConfig(
        initiator_slot_ns=100_000_000,
        responder_slot_ns=100_000_000,
        guard_ns=1_000_000,
    ))
    tx = SecureTddScheduledPort(
        plan, ConnectionRole.INITIATOR, 11, 22,
        secure_channel=SecureChannel(key_a, key_b, session_id),
        sample_rate_hz=4e6,
    )
    rx = SecureTddScheduledPort(
        plan, ConnectionRole.RESPONDER, 22, 11,
        secure_channel=SecureChannel(key_b, key_a, session_id),
        sample_rate_hz=4e6,
    )

    burst = tx.prepare(_packet(), 1, "BPSK", "none", 0)
    assert burst.packet == _packet()
    assert b"authenticated TDD MAC/PHY payload" not in tx.port.codec.encode(_packet())

    received = rx.receive(
        burst.iq, noise_variance=1e-3,
        start_ns=burst.reservation.start_ns,
        received_ns=burst.reservation.end_ns,
    )
    assert len(received.accepted) == 1
    assert received.accepted[0].packet == _packet()


def test_secure_tdd_endpoints_reject_wrong_directional_key():
    key_a, key_b = b"C" * 32, b"D" * 32
    session_id = b"secure-tdd-session2"
    plan = TddPlan(TddConfig(
        initiator_slot_ns=100_000_000,
        responder_slot_ns=100_000_000,
        guard_ns=1_000_000,
    ))
    tx = SecureTddScheduledPort(
        plan, ConnectionRole.INITIATOR, 11, 22,
        secure_channel=SecureChannel(key_a, key_b, session_id),
        sample_rate_hz=4e6,
    )
    rx = SecureTddScheduledPort(
        plan, ConnectionRole.RESPONDER, 22, 11,
        secure_channel=SecureChannel(b"X" * 32, b"Y" * 32, session_id),
        sample_rate_hz=4e6,
    )
    burst = tx.prepare(_packet(), 1, "BPSK", "none", 0)

    received = rx.receive(
        burst.iq, noise_variance=1e-3,
        start_ns=burst.reservation.start_ns,
        received_ns=burst.reservation.end_ns,
    )
    assert received.accepted == ()
    assert received.decoded.malformed == 1
