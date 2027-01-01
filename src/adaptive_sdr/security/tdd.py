"""Authenticated-encryption binding for the existing TDD MAC/PHY endpoint."""
from __future__ import annotations

from adaptive_sdr.mac.tdd import TddScheduledPort
from adaptive_sdr.security.channel import SecureChannel
from adaptive_sdr.security.packet import SecureMacPacketCodec


class SecureTddScheduledPort(TddScheduledPort):
    """TDD scheduled MAC/PHY port whose wire codec is fail-closed encrypted.

    The underlying TDD scheduler and OFDM PHY are the existing reference
    software path. Physical timed RF transport remains a separate backend.
    Use one directional SecureChannel per peer endpoint after mutual
    authentication; the peer must use the opposite directional keys.
    """

    def __init__(self, *args, secure_channel: SecureChannel, **kwargs):
        if not isinstance(secure_channel, SecureChannel):
            raise ValueError("an established directional SecureChannel is required")
        super().__init__(*args, **kwargs)
        self.secure_channel = secure_channel
        self.secure_codec = SecureMacPacketCodec(secure_channel, self.port.codec)
        # AddressedMacPort owns the codec used on both TX serialization and
        # RX parsing. Replacing it binds encryption at the actual MAC/PHY edge.
        self.port.codec = self.secure_codec
