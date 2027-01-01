"""Authenticated encryption wrapper for existing addressable MAC packets."""
from dataclasses import replace
import struct

from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.packet import MacPacket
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


class SecureMacPacketCodec:
    """Fail-closed encrypted wire codec for one authenticated MAC peer session.

    The ordinary MAC codec still validates the serialized header and CRC.
    Encryption is applied before serialization and decryption only after the
    MAC frame has passed those checks. Use one instance per peer/channel;
    there is deliberately no plaintext fallback.
    """

    def __init__(self, channel: SecureChannel, codec=None):
        from adaptive_sdr.mac.packet import MacPacketCodec

        if not isinstance(channel, SecureChannel):
            raise ValueError("expected established SecureChannel")
        if codec is None:
            codec = MacPacketCodec()
        if not isinstance(codec, MacPacketCodec):
            raise ValueError("expected MacPacketCodec")
        self.channel = channel
        self.codec = codec
        self.handler = SecurePacketHandler()

    def encode(self, packet: MacPacket) -> bytes:
        protected = self.handler.protect(packet, self.channel)
        return self.codec.encode(protected)

    def decode(self, wire: bytes) -> MacPacket:
        protected = self.codec.decode(wire)
        return self.handler.unprotect(protected, self.channel)
