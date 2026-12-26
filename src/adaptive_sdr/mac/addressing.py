"""Phase 9.2: local address admission, no association or ARQ yet."""
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

import numpy as np

from adaptive_sdr.mac.architecture import MacLimits, PhyRxIndication, PhyTxRequest
from adaptive_sdr.mac.packet import MacPacket, MacPacketCodec, MacPacketError, validate_unicast
from adaptive_sdr.mac.phy_adapter import ReferencePhyPort


class AddressDisposition(str, Enum):
    LOCAL = "local"
    BROADCAST = "broadcast"
    FOREIGN = "foreign"
    SELF_SOURCE = "self_source"
    BROADCAST_BLOCKED = "broadcast_blocked"


@dataclass(frozen=True, slots=True)
class AddressFilter:
    local_address: int
    allow_broadcast: bool = True

    def __post_init__(self):
        validate_unicast(self.local_address)
        if type(self.allow_broadcast) is not bool:
            raise ValueError("invalid broadcast setting")

    def classify(self, packet: MacPacket) -> AddressDisposition:
        if not isinstance(packet, MacPacket):
            raise ValueError("expected MAC packet")
        if packet.source == self.local_address:
            return AddressDisposition.SELF_SOURCE
        if packet.destination == self.local_address:
            return AddressDisposition.LOCAL
        if packet.broadcast:
            return AddressDisposition.BROADCAST if self.allow_broadcast else AddressDisposition.BROADCAST_BLOCKED
        return AddressDisposition.FOREIGN


@dataclass(frozen=True, slots=True)
class AddressedRx:
    """CRC-valid, locally addressed PDU; not yet a reassembled application SDU."""
    packet: MacPacket
    phy: PhyRxIndication
    disposition: AddressDisposition


@dataclass(frozen=True, slots=True)
class AddressedRxBatch:
    accepted: tuple[AddressedRx, ...]
    malformed: int
    foreign: int
    self_source: int
    broadcast_blocked: int

    @property
    def decoded_phy_pdus(self) -> int:
        """Counts only PDUs that reached the MAC from the PHY boundary."""
        return (len(self.accepted)+self.malformed+self.foreign+
                self.self_source+self.broadcast_blocked)


class AddressedMacPort:
    """Small stateless adapter for preparing and admitting addressed PDUs.

    Uses Phase 9.1's simulation-only PHY port; no hardware activation.
    Packet IDs are supplied by the caller until sequencing/session logic
    is implemented. Repeated correctly addressed IDs are not deduplicated.
    """

    def __init__(self, local_address: int, limits: MacLimits | None = None,
                 sample_rate_hz: float = 4e6, backend: str = "cpu",
                 allow_broadcast: bool = True):
        self.filter = AddressFilter(local_address, allow_broadcast)
        self.codec = MacPacketCodec(limits)
        self.phy = ReferencePhyPort(self.codec.limits, sample_rate_hz, backend)

    def prepare_tx(self, packet: MacPacket, phy_sequence: int,
                   modulation: str, coding: str) -> PhyTxRequest:
        if not isinstance(packet, MacPacket):
            raise ValueError("expected MAC packet")
        if packet.source != self.filter.local_address:
            raise ValueError("packet source does not match local address")
        return PhyTxRequest(self.codec.encode(packet), phy_sequence,
                            modulation, coding, self.phy.sample_rate_hz)

    def encode(self, packet: MacPacket, phy_sequence: int,
               modulation: str, coding: str) -> np.ndarray:
        return self.phy.encode(self.prepare_tx(packet, phy_sequence, modulation, coding))

    def admit(self, frames: Iterable[PhyRxIndication]) -> AddressedRxBatch:
        accepted = []
        malformed = foreign = self_source = broadcast_blocked = 0
        for frame in frames:
            if not isinstance(frame, PhyRxIndication):
                raise ValueError("expected decoded PHY indication")
            try:
                packet = self.codec.decode(frame.payload)
            except MacPacketError:
                malformed += 1
                continue
            disposition = self.filter.classify(packet)
            if disposition in (AddressDisposition.LOCAL, AddressDisposition.BROADCAST):
                accepted.append(AddressedRx(packet, frame, disposition))
            elif disposition == AddressDisposition.FOREIGN:
                foreign += 1
            elif disposition == AddressDisposition.SELF_SOURCE:
                self_source += 1
            else:
                broadcast_blocked += 1
        return AddressedRxBatch(tuple(accepted), malformed, foreign, self_source, broadcast_blocked)

    def receive(self, iq: np.ndarray, noise_variance: float,
                received_ns: int) -> AddressedRxBatch:
        return self.admit(self.phy.receive(iq, noise_variance, received_ns))
