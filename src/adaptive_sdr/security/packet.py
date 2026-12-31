"""Authenticated encryption wrapper for existing addressable MAC packets."""
from dataclasses import replace
import struct

from adaptive_sdr.mac.architecture import DeliveryPolicy\nfrom adaptive_sdr.mac.packet import MacPacket
from adaptive_sdr.security.channel import SecureChannel

_AAD = struct.Struct("!IIQIBB")


class SecurePacketHandler:
    """Protects MAC payloads while retaining the existing MAC header and CRC layer."""
    @staticmethod
    def _associated_data(packet: MacPacket) -> bytes:
        if not isinstance(packet, MacPacket):
            raise ValueError("expected MacPacket")
        return _AAD.pack(packet.source, packet.destination, packet.packet_id, packet.stream_id,
                         int(packet.kind), int(packet.policy == DeliveryPolicy.RELIABLE))

    def protect(self, packet: MacPacket, channel: SecureChannel) -> MacPacket:
        if not isinstance(channel, SecureChannel):
            raise ValueError("expected established SecureChannel")
        encrypted = channel.encrypt(packet.payload, self._associated_data(packet))
        return replace(packet, payload=encrypted)

    def unprotect(self, packet: MacPacket, channel: SecureChannel) -> MacPacket:
        if not isinstance(channel, SecureChannel):
            raise ValueError("expected established SecureChannel")
        plaintext = channel.decrypt(packet.payload, self._associated_data(packet))
        return replace(packet, payload=plaintext)
