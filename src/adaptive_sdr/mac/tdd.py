"""Phase 9.12 — deterministic bidirectional half-duplex TDD scheduling.

The caller provides a shared schedule timebase. This module reserves baseband
bursts; it never opens a radio, sleeps, or synchronizes independent clocks.
"""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

import numpy as np

from adaptive_sdr.mac.addressing import AddressedMacPort, AddressedRx, AddressedRxBatch
from adaptive_sdr.mac.architecture import MacLimits, _sample_rate, _timestamp
from adaptive_sdr.mac.connection import ConnectionRole
from adaptive_sdr.mac.packet import MacPacket, validate_unicast


@dataclass(frozen=True, slots=True)
class TddConfig:
    initiator_slot_ns: int = 10_000_000
    responder_slot_ns: int = 10_000_000
    guard_ns: int = 1_000_000
    epoch_ns: int = 0

    def __post_init__(self):
        for value,name in ((self.initiator_slot_ns,"initiator slot"),
                           (self.responder_slot_ns,"responder slot"),(self.guard_ns,"guard")):
            if type(value) is not int or value < 1:
                raise ValueError(f"invalid {name} duration")
        _timestamp(self.epoch_ns,"TDD epoch")

    @property
    def period_ns(self):
        return self.initiator_slot_ns+self.responder_slot_ns+2*self.guard_ns


class TddPhase(str,Enum):
    BEFORE_EPOCH = "before_epoch"
    INITIATOR_TX = "initiator_tx"
    GUARD_TO_RESPONDER = "guard_to_responder"
    RESPONDER_TX = "responder_tx"
    GUARD_TO_INITIATOR = "guard_to_initiator"


class TddDirection(str,Enum):
    IDLE = "idle"
    TX = "tx"
    RX = "rx"
    GUARD = "guard"


@dataclass(frozen=True, slots=True)
class TddSlot:
    frame_index: int
    phase: TddPhase
    start_ns: int
    end_ns: int

    @property
    def owner(self) -> ConnectionRole | None:
        if self.phase == TddPhase.INITIATOR_TX:
            return ConnectionRole.INITIATOR
        if self.phase == TddPhase.RESPONDER_TX:
            return ConnectionRole.RESPONDER
        return None


def _role(role):
    if not isinstance(role,ConnectionRole):
        raise ValueError("invalid TDD role")


def _other(role):
    return (ConnectionRole.RESPONDER if role == ConnectionRole.INITIATOR
            else ConnectionRole.INITIATOR)


def sample_airtime_ns(sample_count: int,sample_rate_hz: float) -> int:
    """Ceiling of sample_count/sample_rate in ns, without under-rounding."""
    if type(sample_count) is not int or sample_count < 1:
        raise ValueError("positive IQ sample count required")
    _sample_rate(sample_rate_hz)
    duration = Fraction(sample_count*1_000_000_000,1)/Fraction(str(sample_rate_hz))
    return (duration.numerator+duration.denominator-1)//duration.denominator


class TddPlan:
    """Pure periodic schedule; all intervals are half-open [start,end)."""

    def __init__(self,config: TddConfig | None = None):
        if config is not None and not isinstance(config,TddConfig):
            raise ValueError("expected TDD config")
        self._config = config if config is not None else TddConfig()

    @property
    def config(self):
        return self._config

    def slot_at(self,now_ns: int) -> TddSlot:
        _timestamp(now_ns,"TDD time")
        c = self.config
        if now_ns < c.epoch_ns:
            return TddSlot(-1,TddPhase.BEFORE_EPOCH,0,c.epoch_ns)
        frame,offset = divmod(now_ns-c.epoch_ns,c.period_ns)
        start = c.epoch_ns+frame*c.period_ns
        a = c.initiator_slot_ns
        b = a+c.guard_ns
        d = b+c.responder_slot_ns
        if offset < a:
            return TddSlot(frame,TddPhase.INITIATOR_TX,start,start+a)
        if offset < b:
            return TddSlot(frame,TddPhase.GUARD_TO_RESPONDER,start+a,start+b)
        if offset < d:
            return TddSlot(frame,TddPhase.RESPONDER_TX,start+b,start+d)
        return TddSlot(frame,TddPhase.GUARD_TO_INITIATOR,start+d,start+c.period_ns)

    def direction_at(self,role: ConnectionRole,now_ns: int) -> TddDirection:
        _role(role)
        slot = self.slot_at(now_ns)
        if slot.phase == TddPhase.BEFORE_EPOCH:
            return TddDirection.IDLE
        if slot.owner is None:
            return TddDirection.GUARD
        return TddDirection.TX if slot.owner == role else TddDirection.RX

    def next_tx_slot(self,role: ConnectionRole,now_ns: int) -> TddSlot:
        """Return the current own TX slot, if open, else the next one."""
        _role(role)
        _timestamp(now_ns,"TDD time")
        c = self.config
        t = max(now_ns,c.epoch_ns)
        frame = (t-c.epoch_ns)//c.period_ns
        offset = 0 if role == ConnectionRole.INITIATOR else c.initiator_slot_ns+c.guard_ns
        duration = c.initiator_slot_ns if role == ConnectionRole.INITIATOR else c.responder_slot_ns
        start = c.epoch_ns+frame*c.period_ns+offset
        if t >= start+duration:
            start += c.period_ns
        return self.slot_at(start)

    def contains_tx(self,role: ConnectionRole,start_ns: int,end_ns: int) -> bool:
        """True only if entire positive interval fits one owned TX slot."""
        _role(role)
        _timestamp(start_ns,"TX start")
        _timestamp(end_ns,"TX end")
        if end_ns <= start_ns:
            raise ValueError("nonpositive TX interval")
        slot = self.slot_at(start_ns)
        return slot.owner == role and end_ns <= slot.end_ns

    def contains_rx(self,role: ConnectionRole,start_ns: int,end_ns: int) -> bool:
        _role(role)
        return self.contains_tx(_other(role),start_ns,end_ns)


@dataclass(frozen=True, slots=True)
class TxReservation:
    role: ConnectionRole
    requested_ns: int
    start_ns: int
    end_ns: int
    slot: TddSlot
    sample_count: int
    sample_rate_hz: float

    @property
    def airtime_ns(self):
        return self.end_ns-self.start_ns

    @property
    def wait_ns(self):
        return self.start_ns-self.requested_ns

    def fits_actual_start(self,actual_start_ns: int) -> bool:
        """Check the whole reserved IQ burst fits its own reserved interval."""
        _timestamp(actual_start_ns,"actual TX start")
        return (self.start_ns <= actual_start_ns
                and actual_start_ns+self.airtime_ns <= self.end_ns)


@dataclass(frozen=True, slots=True)
class TddSchedulerSnapshot:
    observed_ns: int
    direction: TddDirection
    next_available_ns: int
    reservations: int
    deferred_reservations: int
    reserved_airtime_ns: int
    total_wait_ns: int
    oversized_bursts: int


class TddScheduler:
    """Reserve serialized bursts for one role; no owned queue or RF handle.

    Use exactly one scheduler per physical endpoint on a given plan. A
    reservation is a promise of a time interval, not a completed transmission.
    Unused reservations leave idle time; no cancellation reuses that interval.
    """

    def __init__(self,plan: TddPlan,role: ConnectionRole):
        if not isinstance(plan,TddPlan):
            raise ValueError("expected TDD plan")
        _role(role)
        self.plan,self.role = plan,role
        self._last_time = None
        self._reserved_until = plan.config.epoch_ns
        self._reservations = self._deferred = self._airtime = self._wait = self._oversized = 0

    def _time(self,now_ns):
        _timestamp(now_ns,"TDD scheduler clock")
        if self._last_time is not None and now_ns < self._last_time:
            raise ValueError("TDD scheduler clock moved backwards")
        self._last_time = now_ns

    def reserve(self,sample_count: int,sample_rate_hz: float,now_ns: int) -> TxReservation:
        self._time(now_ns)
        airtime = sample_airtime_ns(sample_count,sample_rate_hz)
        c = self.plan.config
        maximum = c.initiator_slot_ns if self.role == ConnectionRole.INITIATOR else c.responder_slot_ns
        if airtime > maximum:
            self._oversized += 1
            raise ValueError("burst airtime exceeds entire TDD TX slot")
        earliest = max(now_ns,self._reserved_until)
        slot = self.plan.next_tx_slot(self.role,earliest)
        start = max(earliest,slot.start_ns)
        if start+airtime > slot.end_ns:
            slot = self.plan.next_tx_slot(self.role,slot.end_ns)
            start = slot.start_ns
        end = start+airtime
        self._reserved_until = end
        self._reservations += 1
        self._deferred += int(start > now_ns)
        self._airtime += airtime
        self._wait += start-now_ns
        return TxReservation(self.role,now_ns,start,end,slot,sample_count,float(sample_rate_hz))

    def snapshot(self,now_ns: int) -> TddSchedulerSnapshot:
        self._time(now_ns)
        slot = self.plan.next_tx_slot(self.role,max(now_ns,self._reserved_until))
        available = max(now_ns,self._reserved_until,slot.start_ns)
        return TddSchedulerSnapshot(now_ns,self.plan.direction_at(self.role,now_ns),
                                    available,self._reservations,self._deferred,
                                    self._airtime,self._wait,self._oversized)


@dataclass(frozen=True, slots=True)
class ScheduledBurst:
    packet: MacPacket
    phy_sequence: int
    modulation: str
    coding: str
    reservation: TxReservation
    iq: np.ndarray


@dataclass(frozen=True, slots=True)
class TddRxResult:
    slot: TddSlot
    start_ns: int
    end_ns: int
    accepted: tuple[AddressedRx,...]
    rejected_peer: int
    decoded: AddressedRxBatch


class TddScheduledPort:
    """Reference OFDM port plus role-aware, sample-count-based TDD scheduling.

    Intended for deterministic simulation; physical timed transmission and
    independent clock alignment require a separate hardware transport.
    """

    def __init__(self,plan: TddPlan,role: ConnectionRole,local_address: int,peer_address: int,
                 limits: MacLimits | None = None,sample_rate_hz: float = 4e6,backend: str = "cpu"):
        validate_unicast(local_address)
        validate_unicast(peer_address)
        if local_address == peer_address:
            raise ValueError("TDD endpoints must differ")
        self.scheduler = TddScheduler(plan,role)
        self.local_address,self.peer_address = local_address,peer_address
        self.port = AddressedMacPort(local_address,limits,sample_rate_hz,backend,allow_broadcast=False)
        self._last_receive = None
        self._last_receive_end = None

    @property
    def sample_rate_hz(self):
        return self.port.phy.sample_rate_hz

    def prepare(self,packet: MacPacket,phy_sequence: int,modulation: str,coding: str,
                now_ns: int) -> ScheduledBurst:
        if (not isinstance(packet,MacPacket) or packet.source != self.local_address
                or packet.destination != self.peer_address):
            raise ValueError("TDD burst must be addressed to the configured peer")
        iq = self.port.encode(packet,phy_sequence,modulation,coding)
        reservation = self.scheduler.reserve(int(iq.size),self.sample_rate_hz,now_ns)
        iq.setflags(write=False)
        return ScheduledBurst(packet,phy_sequence,modulation,coding,reservation,iq)

    def receive(self,iq: np.ndarray,noise_variance: float,start_ns: int,
                received_ns: int) -> TddRxResult:
        _timestamp(start_ns,"RX start")
        _timestamp(received_ns,"RX observation time")
        if self._last_receive is not None and received_ns < self._last_receive:
            raise ValueError("TDD receive clock moved backwards")
        x = np.asarray(iq)
        if x.ndim != 1 or not x.size:
            raise ValueError("expected nonempty one-dimensional IQ burst")
        end = start_ns+sample_airtime_ns(int(x.size),self.sample_rate_hz)
        if received_ns < end:
            raise ValueError("RX observation precedes burst completion")
        if not self.scheduler.plan.contains_rx(self.scheduler.role,start_ns,end):
            raise ValueError("RX burst outside peer TDD slot")
        if self._last_receive_end is not None and start_ns < self._last_receive_end:
            raise ValueError("RX burst overlaps a previously admitted interval")
        decoded = self.port.receive(x,noise_variance,received_ns)
        accepted = tuple(item for item in decoded.accepted if item.packet.source == self.peer_address)
        self._last_receive = received_ns
        self._last_receive_end = end
        return TddRxResult(self.scheduler.plan.slot_at(start_ns),start_ns,end,accepted,
                           len(decoded.accepted)-len(accepted),decoded)
