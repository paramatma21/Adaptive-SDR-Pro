from adaptive_sdr.mac.architecture import DeliveryPolicy, PhyRxIndication
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.phy.advanced_frame import FrameHeader
from adaptive_sdr.security import SecureChannel, SecureMacPacketCodec, SecureMacPhyAdapter


class LoopbackPhy:
    def __init__(self):
        self.wire = None

    def encode(self, request):
        self.wire = request.payload
        return self.wire

    def receive(self, iq, noise_variance, received_ns):
        header = FrameHeader(
            modulation="BPSK", coding="none", sequence=1,
            payload_length=len(self.wire), information_bits=8,
            coded_bits=8,
        )
        return (PhyRxIndication(header, self.wire, received_ns, 0, 0.0),)


def _packet():
    return MacPacket(
        source=1, destination=2, packet_id=7, stream_id=3,
        kind=PacketKind.DATA, policy=DeliveryPolicy.RELIABLE,
        payload=b"secure live MAC payload",
    )


def test_secure_mac_phy_adapter_encrypts_and_authenticates_phy_payload():
    key_a = b"a" * 32
    key_b = b"b" * 32
    session_id = b"session-id-123456"
    tx_channel = SecureChannel(key_a, key_b, session_id)
    rx_channel = SecureChannel(key_b, key_a, session_id)
    phy = LoopbackPhy()
    tx = SecureMacPhyAdapter(
        phy, SecureMacPacketCodec(tx_channel), sample_rate_hz=1e6
    )
    rx = SecureMacPhyAdapter(
        phy, SecureMacPacketCodec(rx_channel), sample_rate_hz=1e6
    )

    encoded = tx.encode_packet(
        _packet(), phy_sequence=1, modulation="BPSK", coding="none"
    )
    assert isinstance(encoded, bytes)
    assert b"secure live MAC payload" not in encoded

    received = rx.receive_packets(encoded, 1.0, 10)
    assert received == (_packet(),)
    assert tx.snapshot["encrypted_packets_sent"] == 1
    assert rx.snapshot["authenticated_packets_received"] == 1


def test_secure_mac_phy_adapter_rejects_tampered_packet():
    key_a = b"c" * 32
    key_b = b"d" * 32
    session_id = b"session-id-654321"
    tx_channel = SecureChannel(key_a, key_b, session_id)
    rx_channel = SecureChannel(key_b, key_a, session_id)
    phy = LoopbackPhy()
    tx = SecureMacPhyAdapter(phy, SecureMacPacketCodec(tx_channel), sample_rate_hz=1e6)
    rx = SecureMacPhyAdapter(phy, SecureMacPacketCodec(rx_channel), sample_rate_hz=1e6)

    wire = bytearray(tx.encode_packet(
        _packet(), phy_sequence=1, modulation="BPSK", coding="none"
    ))
    wire[-1] ^= 1
    # Supply tampered bytes through the fake PHY receive path.
    phy.wire = bytes(wire)
    assert rx.receive_packets(bytes(wire), 1.0, 11) == ()
    assert rx.snapshot["rejected_packets"] == 1
