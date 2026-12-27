"""Phase 9.13: compact receiver-measured quality reports over half-duplex TDD.

One serialized manager per established local session. Both ends use the
shared TDD timebase; independent hardware clock alignment is not implemented.
Reports are best effort and never imply delivery or trigger ARQ.
"""
from dataclasses import dataclass
from enum import Enum
import hashlib
import math
import struct

import numpy as np

from adaptive_sdr.intelligence.evm_quality import measure_evm
from adaptive_sdr.intelligence.link_quality import estimate_aligned
from adaptive_sdr.mac.architecture import DeliveryPolicy, UINT32_MAX, UINT64_MAX, _timestamp, _uint
from adaptive_sdr.mac.connection import ConnectionEndpoint, CONTROL_STREAM
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES, MacPacket, PacketKind
from adaptive_sdr.mac.tdd import TddRxResult, TddScheduledPort, ScheduledBurst, sample_airtime_ns
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.ofdm_sync import correct_cfo

_MAGIC = b"ACQF"
_VERSION = 1
_SNR = 1
_WIRE = struct.Struct("!4sBBH16sQQQIhhhi")
QUALITY_BODY_BYTES = _WIRE.size
QUALITY_PDU_BYTES = MAC_OVERHEAD_BYTES + QUALITY_BODY_BYTES
_DB_LIMIT = 15000


def _db_code(value):
    if (isinstance(value, bool) or not isinstance(value, (int,float))
            or not math.isfinite(value)):
        raise ValueError("invalid quality dB")
    return round(100*max(-150.,min(150.,value)))


def _check_db_code(value):
    if type(value) is not int or not -_DB_LIMIT <= value <= _DB_LIMIT:
        raise ValueError("quality dB outside wire range")


@dataclass(frozen=True, slots=True)
class QualityMeasurement:
    """Centi-dB metrics and integer Hz; EVM is RMS, not percent or power."""
    sinr_cdb: int
    training_evm_cdb: int
    cfo_hz: int
    snr_cdb: int | None = None

    def __post_init__(self):
        _check_db_code(self.sinr_cdb)
        _check_db_code(self.training_evm_cdb)
        if self.snr_cdb is not None:
            _check_db_code(self.snr_cdb)
            if self.snr_cdb < self.sinr_cdb:
                raise ValueError("SNR cannot be less than effective SINR")
        if type(self.cfo_hz) is not int or not -(2**31) <= self.cfo_hz < 2**31:
            raise ValueError("carrier offset outside wire range")

    @property
    def sinr_db(self):
        return self.sinr_cdb/100

    @property
    def snr_db(self):
        return None if self.snr_cdb is None else self.snr_cdb/100

    @property
    def training_evm_db(self):
        return self.training_evm_cdb/100

    @property
    def training_evm_rms(self):
        return 10**(self.training_evm_db/20)


class TrainingQualityEstimator:
    """Reuse decoded timing/CFO and the public two-symbol OFDM training.

    Fit a flat complex channel to 128 CP-free time samples. Effective SINR
    includes channel mismatch and interference; EVM is training sample EVM
    after that flat fit, not payload constellation EVM. No simulator noise
    variance, payload bits or second synchronization search is used.
    """

    def __init__(self):
        self._reference = AdvancedOFDMTransmitter().training()[:,16:].ravel()
        self._reference.setflags(write=False)
        self._energy = np.vdot(self._reference,self._reference).real

    def estimate(self,iq,start_sample,cfo_hz,sample_rate_hz,noise_only=None):
        _timestamp(start_sample,"training start sample")
        x = np.asarray(iq)
        if x.ndim != 1 or len(x) < start_sample+160:
            raise ValueError("incomplete two-symbol OFDM training")
        # Validate and correct only the 160-sample training segment.
        segment = correct_cfo(x[start_sample:start_sample+160],cfo_hz,sample_rate_hz)
        observed = segment.reshape(2,80)[:,16:].ravel()
        q = estimate_aligned(observed,self._reference,noise_only)
        gain = np.vdot(self._reference,observed)/self._energy
        if not q.detected or q.signal_power <= 0 or abs(gain) == 0:
            return None
        evm = measure_evm(observed/gain,self._reference)
        return QualityMeasurement(_db_code(q.sinr_db),_db_code(evm.db),round(cfo_hz),
                                  None if q.snr_db is None else _db_code(q.snr_db))


@dataclass(frozen=True, slots=True)
class ChannelQualityReport:
    session_id: bytes
    sequence: int
    measured_ns: int
    data_packet_id: int
    phy_sequence: int
    quality: QualityMeasurement

    def __post_init__(self):
        if not isinstance(self.session_id,bytes) or len(self.session_id) != 16:
            raise ValueError("expected 16-byte session ID")
        _uint(self.sequence,UINT64_MAX,"quality report sequence")
        if not self.sequence:
            raise ValueError("quality sequence zero is reserved")
        _uint(self.measured_ns,UINT64_MAX,"measurement time")
        _uint(self.data_packet_id,UINT64_MAX,"observed DATA packet ID")
        _uint(self.phy_sequence,UINT32_MAX,"observed PHY sequence")
        if not isinstance(self.quality,QualityMeasurement):
            raise ValueError("expected quality measurement")

    def encode(self):
        q = self.quality
        flags = _SNR if q.snr_cdb is not None else 0
        return _WIRE.pack(_MAGIC,_VERSION,flags,0,self.session_id,self.sequence,
                          self.measured_ns,self.data_packet_id,self.phy_sequence,
                          q.snr_cdb if flags else 0,q.sinr_cdb,q.training_evm_cdb,q.cfo_hz)

    @classmethod
    def decode(cls,body):
        if not isinstance(body,bytes) or len(body) != QUALITY_BODY_BYTES:
            raise ValueError("invalid quality report length")
        magic,version,flags,reserved,sid,seq,ts,pid,phy,snr,sinr,evm,cfo = _WIRE.unpack(body)
        if magic != _MAGIC or version != _VERSION or flags & ~_SNR or reserved:
            raise ValueError("unsupported quality report format")
        if not flags and snr:
            raise ValueError("noncanonical absent SNR")
        return cls(sid,seq,ts,pid,phy,QualityMeasurement(sinr,evm,cfo,snr if flags else None))

    @staticmethod
    def _packet_id(source,destination,body):
        return int.from_bytes(hashlib.sha256(b"ASDR-channel-quality-v1"+
                              struct.pack("!II",source,destination)+body).digest()[:8],"big")

    def to_packet(self,source,destination):
        body = self.encode()
        p = MacPacket(source,destination,0,CONTROL_STREAM,PacketKind.CONTROL,
                      DeliveryPolicy.BEST_EFFORT,body)
        if p.broadcast:
            raise ValueError("quality feedback must be unicast")
        return MacPacket(source,destination,self._packet_id(source,destination,body),
                         CONTROL_STREAM,PacketKind.CONTROL,DeliveryPolicy.BEST_EFFORT,body)

    @classmethod
    def from_packet(cls,packet):
        if (not isinstance(packet,MacPacket) or packet.kind != PacketKind.CONTROL
                or packet.policy != DeliveryPolicy.BEST_EFFORT
                or packet.stream_id != CONTROL_STREAM or packet.broadcast):
            raise ValueError("not a quality feedback control packet")
        report = cls.decode(packet.payload)
        if packet.packet_id != cls._packet_id(packet.source,packet.destination,packet.payload):
            raise ValueError("quality report packet ID mismatch")
        return report


def is_quality_feedback(packet):
    """Dispatch by protocol magic before ACK/NACK/control handlers."""
    return (isinstance(packet,MacPacket) and packet.kind == PacketKind.CONTROL
            and packet.payload.startswith(_MAGIC))


@dataclass(frozen=True, slots=True)
class ChannelFeedbackConfig:
    min_interval_ns: int = 2_000_000
    max_age_ns: int = 66_000_000

    def __post_init__(self):
        if (type(self.min_interval_ns) is not int or type(self.max_age_ns) is not int
                or not 1 <= self.min_interval_ns < self.max_age_ns <= UINT64_MAX):
            raise ValueError("invalid quality feedback intervals")


class QualityDisposition(str,Enum):
    ACCEPTED = "accepted"
    INVALID = "invalid"
    STALE = "stale"
    REPLAY = "replay"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class ReceivedQuality:
    report: ChannelQualityReport
    received_ns: int

    def age_ns(self,now_ns):
        _timestamp(now_ns,"quality observation time")
        if now_ns < self.received_ns:
            raise ValueError("quality observation precedes reception")
        return now_ns-self.report.measured_ns


@dataclass(frozen=True, slots=True)
class ChannelFeedbackSnapshot:
    active: bool
    pending: bool
    latest: ReceivedQuality | None
    measurements: int
    coalesced: int
    generated: int
    accepted: int
    stale: int
    invalid: int
    replay: int
    expired_pending: int
    missed_deadline: int


class ChannelFeedbackEndpoint:
    """One latest-only pending report and one fresh peer report, O(1) state.

    Call observe_rx with the exact IQ buffer used to produce the TDD receive
    result. Only admitted peer DATA is measured; CONTROL is never answered.
    Call prepare_feedback before reserving bulk data when a report is due.
    Existing reservations are not preempted. No retries or queue growth.
    """

    def __init__(self,endpoint,config=None):
        if not isinstance(endpoint,ConnectionEndpoint) or endpoint.session is None:
            raise ValueError("quality feedback requires an established connection")
        if config is not None and not isinstance(config,ChannelFeedbackConfig):
            raise ValueError("expected quality feedback config")
        if endpoint.session.agreed_pdu_bytes < QUALITY_PDU_BYTES:
            raise ValueError("negotiated PDU limit cannot carry quality feedback")
        self.config = config if config is not None else ChannelFeedbackConfig()
        self._connection = endpoint
        self._session = endpoint.session
        self._sid = bytes.fromhex(self._session.session_id)
        self._estimator = TrainingQualityEstimator()
        self._last_time = self._last_emit = None
        self._last_measured = None
        self._pending = self._latest = None
        self._sequence = self._peer_sequence = 0
        self._peer_measured = None
        self._measurements = self._coalesced = self._generated = self._accepted = 0
        self._stale = self._invalid = self._replay = self._expired = self._missed = 0

    def _advance(self,now_ns):
        _uint(now_ns,UINT64_MAX,"quality clock")
        if self._last_time is not None and now_ns < self._last_time:
            raise ValueError("quality clock moved backwards")
        self._last_time = now_ns
        if self._connection.session is not self._session:
            self._pending = self._latest = None
            return False
        if self._pending is not None and now_ns-self._pending[0] > self.config.max_age_ns:
            self._pending = None
            self._expired += 1
        if self._latest is not None and self._latest.age_ns(now_ns) > self.config.max_age_ns:
            self._latest = None
        return True

    def _check_port(self,port):
        c = self._connection
        if (not isinstance(port,TddScheduledPort) or port.local_address != c.local_address
                or port.peer_address != c.peer_address or port.scheduler.role != c.role):
            raise ValueError("quality feedback TDD port does not match connection")

    def observe_rx(self,port,result,iq,now_ns,noise_only=None):
        """Coalesce newest admitted DATA training observation; no CONTROL loop."""
        self._check_port(port)
        if not self._advance(now_ns):
            return False
        if not isinstance(result,TddRxResult):
            raise ValueError("expected TDD receive result")
        x = np.asarray(iq)
        if (x.ndim != 1 or not x.size or result.end_ns-result.start_ns !=
                sample_airtime_ns(int(x.size),port.sample_rate_hz)
                or not port.scheduler.plan.contains_rx(port.scheduler.role,result.start_ns,result.end_ns)
                or now_ns < result.end_ns):
            raise ValueError("IQ/timing does not match TDD receive result")
        observed = [r for r in result.accepted if r.packet.kind == PacketKind.DATA
                    and r.packet.source == self._connection.peer_address
                    and r.packet.destination == self._connection.local_address
                    and r.packet.wire_size <= self._session.agreed_pdu_bytes]
        if not observed:
            return False
        r = max(observed,key=lambda item:item.phy.start_sample)
        # Timestamp the actual RX burst completion, not delayed processing.
        measured = result.end_ns
        if now_ns-measured > self.config.max_age_ns or (self._last_measured is not None
                                                      and measured <= self._last_measured):
            return False
        if not measured <= r.phy.received_ns <= now_ns:
            raise ValueError("invalid PHY observation timestamp")
        q = self._estimator.estimate(x,r.phy.start_sample,r.phy.cfo_hz,
                                    port.sample_rate_hz,noise_only)
        if q is None:
            return False
        self._coalesced += int(self._pending is not None)
        self._measurements += 1
        self._last_measured = measured
        self._pending = (measured,r.packet.packet_id,r.phy.header.sequence,q)
        return True

    def poll(self,now_ns):
        """Release latest report once due; caller owns transmission."""
        if not self._advance(now_ns) or self._pending is None:
            return None
        if self._last_emit is not None and now_ns-self._last_emit < self.config.min_interval_ns:
            return None
        if self._sequence == UINT64_MAX:
            raise OverflowError("quality sequence space exhausted")
        self._sequence += 1
        report = ChannelQualityReport(self._sid,self._sequence,*self._pending)
        self._pending = None
        self._last_emit = now_ns
        self._generated += 1
        return report.to_packet(self._connection.local_address,self._connection.peer_address)

    def prepare_feedback(self,port,phy_sequence,now_ns) -> ScheduledBurst | None:
        """Reserve robust BPSK/repetition feedback via the existing TDD port.

        If congestion pushes completion beyond expiry, do not transmit. The
        unused reservation remains idle, as specified by the TDD scheduler.
        """
        self._check_port(port)
        _uint(phy_sequence,UINT32_MAX,"quality PHY sequence")
        packet = self.poll(now_ns)
        if packet is None:
            return None
        burst = port.prepare(packet,phy_sequence,"BPSK","repetition",now_ns)
        measured = ChannelQualityReport.from_packet(packet).measured_ns
        if burst.reservation.end_ns-measured > self.config.max_age_ns:
            self._missed += 1
            return None
        return burst

    def on_feedback(self,packet,now_ns):
        if not self._advance(now_ns):
            return QualityDisposition.CLOSED
        try:
            if (not isinstance(packet,MacPacket) or packet.source != self._connection.peer_address
                    or packet.destination != self._connection.local_address
                    or packet.wire_size > self._session.agreed_pdu_bytes):
                raise ValueError("wrong quality report address/size")
            msg = ChannelQualityReport.from_packet(packet)
            if msg.session_id != self._sid or msg.measured_ns > now_ns:
                raise ValueError("wrong quality session or future measurement")
        except ValueError:
            self._invalid += 1
            return QualityDisposition.INVALID
        if msg.sequence <= self._peer_sequence or (self._peer_measured is not None
                                                   and msg.measured_ns <= self._peer_measured):
            self._replay += 1
            return QualityDisposition.REPLAY
        if now_ns-msg.measured_ns > self.config.max_age_ns:
            self._stale += 1
            return QualityDisposition.STALE
        self._peer_sequence,self._peer_measured = msg.sequence,msg.measured_ns
        self._latest = ReceivedQuality(msg,now_ns)
        self._accepted += 1
        return QualityDisposition.ACCEPTED

    def latest(self,now_ns):
        return self._latest if self._advance(now_ns) else None

    def snapshot(self,now_ns):
        active = self._advance(now_ns)
        return ChannelFeedbackSnapshot(active,self._pending is not None,self._latest,
                    self._measurements,self._coalesced,self._generated,self._accepted,
                    self._stale,self._invalid,self._replay,self._expired,self._missed)
