"""Phase 9.15: bounded post-release MAC PDU queue for adaptive TDD TX.

One serialized owner per session. Queue admission and local transport
completion are not peer acknowledgments. The existing ARQ engine retains
ownership of retries, timers, message outcomes and sequence numbers.
"""
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from enum import Enum

from adaptive_sdr.intelligence.compact_acm import ROBUST, profile_samples
from adaptive_sdr.mac.adaptive_profile import AdaptiveBurst, AdaptiveProfileTransmitter
from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.architecture import DeliveryPolicy, PhyTxResult, UINT32_MAX, UINT64_MAX, _uint
from adaptive_sdr.mac.bitmap_ack import BitmapUpdate
from adaptive_sdr.mac.channel_feedback import ChannelQualityReport, is_quality_feedback
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.sequencing import SequencedFragment
from adaptive_sdr.mac.sliding_window import WindowUpdate


@dataclass(frozen=True, slots=True)
class TxQueueConfig:
    max_packets: int = 256
    max_bytes: int = 512 * 1024

    def __post_init__(self):
        if type(self.max_packets) is not int or not 1 <= self.max_packets <= 65536:
            raise ValueError('invalid TX queue packet limit')
        if type(self.max_bytes) is not int or self.max_bytes < 1:
            raise ValueError('invalid TX queue byte limit')


@dataclass(frozen=True, slots=True)
class TxItem:
    packet: MacPacket
    expires_ns: int | None = None

    def __post_init__(self):
        if not isinstance(self.packet,MacPacket):
            raise ValueError('expected MAC packet')
        if self.expires_ns is not None:
            _uint(self.expires_ns,UINT64_MAX,'TX item expiry')
            if self.packet.policy == DeliveryPolicy.RELIABLE:
                raise ValueError('reliable expiry belongs to ARQ, not TX queue')


class QueueAdmission(str,Enum):
    ACCEPTED = 'accepted'
    BACKPRESSURE = 'backpressure'
    CLOSED = 'closed'


@dataclass(frozen=True, slots=True)
class AdmissionResult:
    disposition: QueueAdmission
    added: int = 0
    coalesced: int = 0
    suppressed: int = 0
    rejected: int = 0

    @property
    def accepted(self):
        return self.disposition == QueueAdmission.ACCEPTED


@dataclass(frozen=True, slots=True)
class QueuedPacket:
    item: TxItem
    admitted_ns: int
    attempt: int | None
    # Internal memo of the canonical sequence validated at admission.
    # Excluded from value comparison/repr for compatibility.
    _sequence: int | None = field(default=None, compare=False, repr=False)

    @property
    def packet(self):
        return self.item.packet

    @property
    def retry(self):
        return self.attempt is not None and self.attempt > 1


@dataclass(frozen=True, slots=True)
class TxLease:
    lease_id: int
    record: QueuedPacket
    adaptive: AdaptiveBurst


@dataclass(frozen=True, slots=True)
class ActiveTx:
    lease_id: int
    record: QueuedPacket
    phy_sequence: int
    start_ns: int
    end_ns: int


@dataclass(frozen=True, slots=True)
class TxQueueSnapshot:
    active_session: bool
    observed_ns: int
    queued_packets: int
    queued_bytes: int
    active: ActiveTx | None
    occupied_packets: int
    occupied_bytes: int
    free_packets: int
    free_bytes: int
    high_water_packets: int
    high_water_bytes: int
    admitted: int
    coalesced: int
    suppressed: int
    backpressure_batches: int
    backpressure_items: int
    expired: int
    pruned: int
    discarded: int
    prepared: int
    transport_successes: int
    transport_failures: int
    total_queue_wait_ns: int
    max_queue_wait_ns: int


class TransmissionQueue:
    """Bounded FIFO after sliding-window release, before adaptive PHY encoding.

    Callers must retain/retry an entire rejected batch, and continue to drive
    the existing ARQ endpoint. A single active lease counts against both
    limits. No IQ arrays are stored in the queue; the caller owns leased IQ.
    Only successful commit of an entire batch changes FIFO admission state.
    """
    def __init__(self,transmitter,arq,config=None):
        if not isinstance(transmitter,AdaptiveProfileTransmitter) or not isinstance(arq,AdaptiveTimeoutEndpoint):
            raise ValueError('expected adaptive transmitter and timeout ARQ endpoint')
        if (arq._endpoint is not transmitter.feedback._connection
                or arq._feedback._session is not transmitter.feedback._session):
            raise ValueError('TX queue components must share one session')
        if config is not None and not isinstance(config,TxQueueConfig):
            raise ValueError('expected TX queue config')
        self.transmitter,self.arq=transmitter,arq
        self.config=config if config is not None else TxQueueConfig()
        self._session=transmitter.feedback._session
        self._sid=bytes.fromhex(self._session.session_id)
        self._fifo: OrderedDict[int,QueuedPacket]=OrderedDict()
        self._bytes=0
        self._active=None
        self._last_time=None
        self._next_lease=1
        # At most one record per live ARQ sequence, pruned by reconciliation.
        self._issued: dict[int,tuple[int,int]]={}
        self._high_packets=self._high_bytes=0
        self._admitted=self._coalesced=self._suppressed=0
        self._blocked=self._blocked_items=0
        self._expired=self._pruned=self._discarded=self._prepared=0
        self._sent=self._failed=self._wait=self._max_wait=0

    @staticmethod
    def _reliable(packet):
        return packet.kind==PacketKind.DATA and packet.policy==DeliveryPolicy.RELIABLE

    def _size(self):
        return len(self._fifo)+int(self._active is not None), self._bytes+(self._active.record.packet.wire_size if self._active else 0)

    def _high_water(self):
        n,b=self._size()
        self._high_packets=max(self._high_packets,n)
        self._high_bytes=max(self._high_bytes,b)

    def _remove(self,pid):
        old=self._fifo.pop(pid)
        self._bytes-=old.packet.wire_size
        return old

    def _live(self,packet):
        """Canonical sequence lookup in the bound ARQ, not a second retry owner."""
        sequence=SequencedFragment.from_packet(packet)
        if sequence.fragment.session_id!=self._sid:
            raise ValueError('reliable DATA belongs to another session')
        record=self.arq._pending.get(sequence.sequence)
        if record is not None and record.packet!=packet:
            raise ValueError('reliable DATA does not match registered ARQ packet')
        return sequence.sequence,record

    def _live_queued(self,item):
        # Each queued/leased record was fully validated at admission. Its
        # packet is immutable, but the live pending record may have changed.
        seq=item._sequence
        if seq is None:
            return self._live(item.packet)
        record=self.arq._pending.get(seq)
        if record is not None and record.packet!=item.packet:
            raise ValueError('reliable DATA does not match registered ARQ packet')
        return seq,record

    def _advance(self,now_ns):
        _uint(now_ns,UINT64_MAX,'TX queue clock')
        if self._last_time is not None and now_ns<self._last_time:
            raise ValueError('TX queue clock moved backwards')
        # Existing snapshot paths retire state after connection closure.
        feedback=self.transmitter.feedback.snapshot(now_ns)
        arq=self.arq.snapshot(now_ns)
        self._last_time=now_ns
        active=feedback.active and arq.active
        for seq,(pid,_) in tuple(self._issued.items()):
            p=self.arq._pending.get(seq)
            if not active or p is None or p.packet.packet_id!=pid:
                del self._issued[seq]
        for pid,item in tuple(self._fifo.items()):
            if not active or (self._reliable(item.packet) and self._live_queued(item)[1] is None):
                self._remove(pid); self._pruned+=1
            elif item.item.expires_ns is not None and now_ns>item.item.expires_ns:
                self._remove(pid); self._expired+=1
        return active

    def _normalized(self,item,now_ns):
        self.transmitter._check_packet(item.packet)
        p=item.packet
        if p.kind==PacketKind.CONTROL and p.policy!=DeliveryPolicy.BEST_EFFORT:
            raise ValueError('control must be best effort')
        expiry=item.expires_ns
        if is_quality_feedback(p):
            report=ChannelQualityReport.from_packet(p)
            if report.session_id!=self._sid or report.measured_ns>now_ns:
                raise ValueError('invalid quality report session/time')
            deadline=report.measured_ns+self.transmitter.feedback.config.max_age_ns
            expiry=min(deadline,expiry) if expiry is not None else deadline
            expiry=min(expiry,UINT64_MAX)
        return TxItem(p,expiry)

    def _admission_allowed(self,staged):
        """Optional policy check of the complete staged queue (default FIFO)."""
        return True

    def _select_next(self):
        """Policy hook; default remains strict FIFO."""
        return next(iter(self._fifo.items()))

    def enqueue(self,items,now_ns):
        """Atomic FIFO admission; exact duplicates use no additional capacity.

        Reliable DATA must exist in the session's ARQ pending table. If a
        newer retry generation arrives while the packet is queued, retain its
        original FIFO position and use the latest attempt. Already-prepared
        generations cannot be enqueued again. No priority reordering yet.
        """
        if not isinstance(items,(tuple,list)) or len(items)>65536 or not all(isinstance(i,TxItem) for i in items):
            raise ValueError('expected bounded sequence of TX items')
        active=self._advance(now_ns)
        if not active:
            return AdmissionResult(QueueAdmission.CLOSED,rejected=len(items))
        staged=OrderedDict(self._fifo)
        added=coalesced=suppressed=0
        n,b=self._size()
        for raw in items:
            item=self._normalized(raw,now_ns)
            p=item.packet; pid=p.packet_id
            attempt=None; sequence=None
            if item.expires_ns is not None and now_ns>item.expires_ns:
                suppressed+=1; continue
            if self._reliable(p):
                sequence,record=self._live(p)
                if record is None:
                    suppressed+=1; continue
                attempt=record.attempts
                issued=self._issued.get(sequence)
                if issued is not None and issued==(pid,attempt):
                    suppressed+=1; continue
            old=staged.get(pid)
            if old is not None:
                if old.packet!=p:
                    raise ValueError('conflicting queued MAC packet ID')
                # Do not extend the lifetime of a duplicate best-effort item.
                old_exp,new_exp=old.item.expires_ns,item.expires_ns
                expiry=min(v for v in (old_exp,new_exp) if v is not None) if old_exp is not None or new_exp is not None else None
                staged[pid]=QueuedPacket(TxItem(p,expiry),old.admitted_ns,attempt,sequence)
                coalesced+=1; continue
            if self._active is not None and self._active.record.packet.packet_id==pid:
                if self._active.record.packet!=p:
                    raise ValueError('conflicting active MAC packet ID')
                if attempt is None or attempt<=self._active.record.attempt:
                    coalesced+=1; continue
            staged[pid]=QueuedPacket(item,now_ns,attempt,sequence)
            n+=1; b+=p.wire_size; added+=1
            if n>self.config.max_packets or b>self.config.max_bytes:
                self._blocked+=1; self._blocked_items+=len(items)
                return AdmissionResult(QueueAdmission.BACKPRESSURE,rejected=len(items))
        if not self._admission_allowed(staged):
            self._blocked+=1; self._blocked_items+=len(items)
            return AdmissionResult(QueueAdmission.BACKPRESSURE,rejected=len(items))
        self._fifo=staged
        # b includes an active lease, whereas _bytes tracks queued bytes only.
        self._bytes=b-(self._active.record.packet.wire_size if self._active else 0)
        self._admitted+=added; self._coalesced+=coalesced; self._suppressed+=suppressed
        self._high_water()
        return AdmissionResult(QueueAdmission.ACCEPTED,added,coalesced,suppressed)

    def enqueue_update(self,update,now_ns):
        """Admit a prior bitmap/window/timeout update, without regenerating it."""
        if not isinstance(update,(BitmapUpdate,WindowUpdate)):
            raise ValueError('expected ARQ bitmap or window update')
        feedback=update.feedback if isinstance(update,BitmapUpdate) else ()
        if any(p.kind!=PacketKind.CONTROL for p in feedback) or any(not self._reliable(p) for p in update.retransmissions) or any(p.kind!=PacketKind.DATA for p in update.new_packets):
            raise ValueError('invalid ARQ outbound categories')
        return self.enqueue(tuple(TxItem(p) for p in update.outbound),now_ns)

    def prepare_next(self,phy_sequence,now_ns):
        """Lease at most one actual adaptive TDD burst; no ownership of its IQ.

        Expiring best-effort packets use conservative robust-airtime forecast;
        they are discarded before reservation if they cannot meet the bound.
        An encoding/config error propagates with the FIFO head retained.
        """
        _uint(phy_sequence,UINT32_MAX,'TX PHY sequence')
        if not self._advance(now_ns) or self._active is not None:
            return None
        while self._fifo:
            pid,record=self._select_next()
            p=record.packet
            seq=None
            if self._reliable(p):
                seq,pending=self._live_queued(record)
                if pending is None:
                    self._remove(pid); self._pruned+=1; continue
                record=replace(record,attempt=pending.attempts)
            expiry=record.item.expires_ns
            if expiry is not None:
                tx=self.transmitter
                earliest=tx.port.scheduler.snapshot(now_ns).next_available_ns
                end=tx._forecast(profile_samples(ROBUST,p.wire_size),earliest)
                if end is None or end>expiry:
                    self._remove(pid); self._expired+=1; continue
            out=self.transmitter.prepare(p,phy_sequence,now_ns,retry=record.retry)
            r=out.burst.reservation
            self._remove(pid)
            lease_id=self._next_lease; self._next_lease+=1
            self._active=ActiveTx(lease_id,record,phy_sequence,r.start_ns,r.end_ns)
            if seq is not None:
                self._issued[seq]=(pid,record.attempt)
            self._prepared+=1
            wait=r.start_ns-record.admitted_ns
            self._wait+=wait; self._max_wait=max(self._max_wait,wait)
            return TxLease(lease_id,record,out)
        return None

    def _lease(self,lease_id):
        if type(lease_id) is not int or self._active is None or self._active.lease_id!=lease_id:
            raise ValueError('unknown or completed TX lease')
        return self._active

    def eligible(self,lease_id,actual_start_ns):
        """Caller checks immediately before actual timed TX; does not send IQ."""
        item=self._lease(lease_id)
        active=self._advance(actual_start_ns)
        if not active or actual_start_ns!=item.start_ns:
            return False
        if self._reliable(item.record.packet) and self._live_queued(item.record)[1] is None:
            return False
        expiry=item.record.item.expires_ns
        return expiry is None or item.end_ns<=expiry

    def complete(self,lease_id,result):
        """Release local lease only; success is not peer delivery or an ACK."""
        item=self._lease(lease_id)
        if not isinstance(result,PhyTxResult) or result.phy_sequence!=item.phy_sequence:
            raise ValueError('transport result does not match TX lease')
        if result.transmitted and result.observed_ns<item.end_ns:
            raise ValueError('successful transport precedes reserved end')
        self._advance(result.observed_ns)
        self._active=None
        self._sent+=int(result.transmitted); self._failed+=int(not result.transmitted)

    def discard_best_effort(self,packet_id,now_ns):
        """Explicit application discard, only for queued best-effort packets."""
        _uint(packet_id,UINT64_MAX,'discard packet ID')
        self._advance(now_ns)
        record=self._fifo.get(packet_id)
        if record is None: return False
        if record.packet.policy!=DeliveryPolicy.BEST_EFFORT:
            raise ValueError('use ARQ cancellation for reliable DATA')
        self._remove(packet_id); self._discarded+=1
        return True

    def snapshot(self,now_ns):
        active=self._advance(now_ns)
        n,b=self._size()
        return TxQueueSnapshot(active,now_ns,len(self._fifo),self._bytes,self._active,n,b,
                               self.config.max_packets-n,self.config.max_bytes-b,
                               self._high_packets,self._high_bytes,self._admitted,self._coalesced,self._suppressed,
                               self._blocked,self._blocked_items,self._expired,self._pruned,self._discarded,
                               self._prepared,self._sent,self._failed,self._wait,self._max_wait)
