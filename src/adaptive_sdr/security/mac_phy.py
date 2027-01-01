"""Secure MAC-to-PHY endpoint adapter.

This adapter places the authenticated/encrypted MAC PDU inside the existing
PHY payload boundary. Each peer owns a directional SecureChannel established
by the authenticated handshake. It has no plaintext fallback.
"""
from __future__ import annotations

from adaptive_sdr.mac.architecture import PhyRxIndication, PhyTxRequest
from adaptive_sdr.mac.packet import MacPacket, MacPacketCodec
from adaptive_sdr.security.packet import SecureMacPacketCodec


class SecureMacPhyAdapter:
    """Encrypt MAC packets before PHY encoding and authenticate after PHY RX."""

    def __init__(self, phy_port, secure_codec: SecureMacPacketCodec, *, sample_rate_hz: float):
        if phy_port is None or not callable(getattr(phy_port, "encode", None)) or not callable(
            getattr(phy_port, "receive", None)
        ):
            raise ValueError("phy_port must implement encode and receive")
        if not isinstance(secure_codec, SecureMacPacketCodec):
            raise ValueError("secure_codec must be an established SecureMacPacketCodec")
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, (int, float)) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        self.phy_port = phy_port
        self.secure_codec = secure_codec
        self.sample_rate_hz = float(sample_rate_hz)
        self._tx_count = 0
        self._rx_count = 0
        self._rejected_count = 0

    def encode_packet(self, packet: MacPacket, *, phy_sequence: int,
                      modulation: str, coding: str):
        if not isinstance(packet, MacPacket):
            raise ValueError("expected MacPacket")
        wire = self.secure_codec.encode(packet)
        request = PhyTxRequest(
            payload=wire,
            phy_sequence=phy_sequence,
            modulation=modulation,
            coding=coding,
            sample_rate_hz=self.sample_rate_hz,
        )
        samples = self.phy_port.encode(request)
        self._tx_count += 1
        return samples

    def receive_packets(self, iq, noise_variance: float, received_ns: int) -> tuple[MacPacket, ...]:
        indications = self.phy_port.receive(iq, noise_variance, received_ns)
        packets = []
        for indication in indications:
            if not isinstance(indication, PhyRxIndication):
                self._rejected_count += 1
                continue
            try:
                packet = self.secure_codec.decode(indication.payload)
            except (ValueError, TypeError):
                self._rejected_count += 1
                continue
            packets.append(packet)
            self._rx_count += 1
        return tuple(packets)

    @property
    def snapshot(self) -> dict[str, int]:
        return {
            "encrypted_packets_sent": self._tx_count,
            "authenticated_packets_received": self._rx_count,
            "rejected_packets": self._rejected_count,
        }
