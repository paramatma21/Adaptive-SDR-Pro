"""Phase 9.17: conservative sender admission and receiver-capacity feedback.

Opt-in, session-bound software control. Capacity reports are advisory snapshots,
not receiver reservations; the existing receiver enforces its hard limits.
No change to ARQ release/timeout semantics, QoS policy or PHY wire format.
"""
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
import hashlib
import struct

from adaptive_sdr.mac.architecture import DeliveryPolicy,ServiceRequest,UINT32_MAX,UINT64_MAX,_uint
from adaptive_sdr.mac.connection import CONTROL_STREAM
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES,MacPacket,PacketKind
from adaptive_sdr.mac.qos import PrioritizedTransmissionQueue,TrafficClass,REALTIME
from adaptive_sdr.mac.sequencing import SEQUENCED_OVERHEAD_BYTES
from adaptive_sdr.mac.sliding_window import WindowSubmission
from adaptive_sdr.mac.transmission_queue import TransmissionQueue,TxItem

_MAGIC=b'ACRD'
_VERSION=1
_WIRE=struct.Struct('!4sBBH16sQQIQQ')
CREDIT_BODY_BYTES=_WIRE.size
CREDIT_PDU_BYTES=MAC_OVERHEAD_BYTES+CREDIT_BODY_BYTES


@dataclass(frozen=True,slots=True)
class CreditReport:
    session_id: bytes
    sequence: int
    measured_ns: int
    free_messages: int
    free_bytes: int
    capacity_rejections: int

    def __post_init__(self):
        if not isinstance(self.session_id,bytes) or len(self.session_id)!=16:
            raise ValueError('expected 16-byte session ID')
        for v,m,n in ((self.sequence,UINT64_MAX,'credit sequence'),(self.measured_ns,UINT64_MAX,'credit time'),
                      (self.free_messages,UINT32_MAX,'free messages'),(self.free_bytes,UINT64_MAX,'free bytes'),
                      (self.capacity_rejections,UINT64_MAX,'capacity rejections')):
            _uint(v,m,n)
        if not self.sequence: raise ValueError('credit sequence zero reserved')

    def encode(self):
        return _WIRE.pack(_MAGIC,_VERSION,0,0,self.session_id,self.sequence,self.measured_ns,
                          self.free_messages,self.free_bytes,self.capacity_rejections)

    @classmethod
    def decode(cls,body):
        if not isinstance(body,bytes) or len(body)!=_WIRE.size: raise ValueError('invalid credit body size')
        magic,version,flags,reserved,*fields=_WIRE.unpack(body)
        if magic!=_MAGIC or version!=_VERSION or flags or reserved: raise ValueError('invalid credit format')
        return cls(*fields)

    @staticmethod
    def _id(src,dst,body):
        return int.from_bytes(hashlib.sha256(b'ASDR-credit-v1'+struct.pack('!II',src,dst)+body).digest()[:8],'big')

    def to_packet(self,source,destination):
        body=self.encode()
        p=MacPacket(source,destination,0,CONTROL_STREAM,PacketKind.CONTROL,DeliveryPolicy.BEST_EFFORT,body)
        if p.broadcast: raise ValueError('credit must be unicast')
        return replace(p,packet_id=self._id(source,destination,body))

    @classmethod
    def from_packet(cls,p):
        if (not isinstance(p,MacPacket) or p.kind!=PacketKind.CONTROL or p.stream_id!=CONTROL_STREAM
                or p.policy!=DeliveryPolicy.BEST_EFFORT or p.broadcast): raise ValueError('not a credit control packet')
        r=cls.decode(p.payload)
        if p.packet_id!=cls._id(p.source,p.destination,p.payload): raise ValueError('credit packet ID mismatch')
        return r


def is_credit_feedback(p):
    return isinstance(p,MacPacket) and p.kind==PacketKind.CONTROL and p.payload.startswith(_MAGIC)


@dataclass(frozen=True,slots=True)
class FlowConfig:
    min_window: int=1
    initial_window: int=8
    max_window: int=64
    report_interval_ns: int=22_000_000
    max_report_age_ns: int=110_000_000
    credit_settle_ns: int=22_000_000
    max_ledger_messages: int=256

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.min_window,self.initial_window,self.max_window))
                or not 1<=self.min_window<=self.initial_window<=self.max_window<=65536):
            raise ValueError('invalid congestion admission window')
        if (any(type(x) is not int for x in (self.report_interval_ns,self.max_report_age_ns,self.credit_settle_ns))
                or not 1<=self.report_interval_ns<self.max_report_age_ns<=UINT64_MAX
                or not 1<=self.credit_settle_ns<=UINT64_MAX): raise ValueError('invalid credit timing')
        if type(self.max_ledger_messages) is not int or not 1<=self.max_ledger_messages<=65536:
            raise ValueError('invalid credit ledger bound')


class AdmissionWindow:
    """Integer AIMD packet-admission budget, not TCP or the ARQ send window."""
    def __init__(self,minimum,initial,maximum):
        if any(type(v) is not int for v in (minimum,initial,maximum)) or not 1<=minimum<=initial<=maximum<=65536:
            raise ValueError('invalid AIMD bounds')
        self.minimum,self.maximum,self.value=minimum,maximum,initial
        self.ack_credit=self.increases=self.decreases=self.congestion_events=0

    def observe(self,acked,congested):
        _uint(acked,UINT64_MAX,'new acknowledged packets')
        if type(congested) is not bool: raise ValueError('invalid congestion observation')
        if congested:
            self.congestion_events+=1
            new=max(self.minimum,self.value//2)
            self.decreases+=int(new<self.value); self.value=new; self.ack_credit=0
            return
        if self.value==self.maximum:
            self.ack_credit=0; return
        self.ack_credit+=acked
        while self.value<self.maximum and self.ack_credit>=self.value:
            self.ack_credit-=self.value; self.value+=1; self.increases+=1
        if self.value==self.maximum: self.ack_credit=0


class CreditDisposition(str,Enum):
    ACCEPTED='accepted'
    INVALID='invalid'
    STALE='stale'
    REPLAY='replay'
    CLOSED='closed'


class FlowDisposition(str,Enum):
    ACCEPTED='accepted'
    STAGED='staged_after_generation'
    NO_CREDIT='no_fresh_credit'
    PEER_LIMIT='peer_capacity'
    WINDOW_LIMIT='congestion_window'
    LOCAL_LIMIT='local_capacity'
    TOO_LARGE='request_exceeds_max_window'
    CLOSED='closed'


@dataclass(frozen=True,slots=True)
class FlowSubmission:
    disposition: FlowDisposition
    fragments: int=0
    submission: WindowSubmission|None=None

    @property
    def accepted(self):
        return self.disposition in (FlowDisposition.ACCEPTED,FlowDisposition.STAGED)


@dataclass(frozen=True,slots=True)
class _Debt:
    message_id: int
    policy: DeliveryPolicy
    bytes: int
    packet_ids: tuple[int,...]
    retired_ns: int|None=None


@dataclass(frozen=True,slots=True)
class FlowSnapshot:
    active: bool
    observed_ns: int
    congestion_window: int
    live_fragments: int
    credit_sequence: int|None
    credit_age_ns: int|None
    credit_fresh: bool
    peer_free_messages: int
    peer_free_bytes: int
    usable_messages: int
    usable_bytes: int
    ledger_messages: int
    ledger_bytes: int
    staged_packets: int
    increases: int
    decreases: int
    congestion_events: int
    reports_generated: int
    reports_accepted: int
    invalid_reports: int
    stale_reports: int
    replayed_reports: int
    admissions: tuple[tuple[FlowDisposition,int],...]


class FlowController:
    """One serialized application producer for a bound ARQ/TX queue pair.

    Gate entire SDUs before generation. Only admit a batch that can be released
    immediately; larger objects must be split into smaller application SDUs.
    Existing ARQ recovery/control updates still travel through the queue.
    """
    def __init__(self,queue,config=None):
        if not isinstance(queue,TransmissionQueue): raise ValueError('expected session TX queue')
        if config is not None and not isinstance(config,FlowConfig): raise ValueError('expected flow config')
        self.queue,self.arq=queue,queue.arq
        self.config=config if config is not None else FlowConfig()
        self._session=queue._session
        if self._session.agreed_pdu_bytes<CREDIT_PDU_BYTES: raise ValueError('negotiated MTU too small for credit report')
        self._connection=self.arq._endpoint
        self._sid=bytes.fromhex(self._session.session_id)
        maximum=min(self.config.max_window,self.arq.window_config.window_packets)
        if self.config.min_window>maximum: raise ValueError('minimum admission window exceeds ARQ width')
        self._window=AdmissionWindow(self.config.min_window,min(self.config.initial_window,maximum),maximum)
        self._last_time=self._last_report=None
        self._report_sequence=0
        self._latest=None
        self._debt={}
        self._staged=None
        self._baseline=None
        self._accepted=self._invalid=self._stale=self._replay=0
        self._admissions=Counter()

    def _advance(self,now_ns):
        _uint(now_ns,UINT64_MAX,'flow clock')
        if self._last_time is not None and now_ns<self._last_time: raise ValueError('flow clock moved backwards')
        q=self.queue.snapshot(now_ns); a=self.arq.snapshot(now_ns)
        self._last_time=now_ns
        active=q.active_session and a.active
        w=a.bitmap.window; ar=w.arq
        totals=(ar.acknowledged_packets,ar.retransmissions_generated,q.backpressure_batches,q.transport_failures)
        if self._baseline is not None and active:
            ack,retry,blocked,failed=(v-old for v,old in zip(totals,self._baseline))
            self._window.observe(ack,retry>0 or blocked>0 or failed>0)
        self._baseline=totals
        if not active:
            self._debt.clear(); self._staged=None; self._latest=None
            return False,q,w
        queued=set(self.queue._fifo)
        if q.active is not None: queued.add(q.active.record.packet.packet_id)
        if self._staged is not None: queued.update(p.packet_id for p in self._staged.outbound)
        for mid,d in tuple(self._debt.items()):
            if d.retired_ns is None and mid not in self.arq._messages and not any(pid in queued for pid in d.packet_ids):
                d=replace(d,retired_ns=now_ns); self._debt[mid]=d
            # A fresh report strictly after the retirement + settle allowance
            # may already account for the peer's partial reservation. Never
            # replenish merely because the same report was received again.
            if (d.retired_ns is not None and self._latest is not None
                    and self._latest.measured_ns>d.retired_ns+self.config.credit_settle_ns):
                del self._debt[mid]
        return True,q,w

    def _credit(self,now_ns):
        r=self._latest
        if r is None or now_ns-r.measured_ns>self.config.max_report_age_ns: return 0,0
        return max(0,r.free_messages-len(self._debt)),max(0,r.free_bytes-sum(d.bytes for d in self._debt.values()))

    def _live_fragments(self):
        return sum(len(d.packet_ids) for d in self._debt.values() if d.retired_ns is None)

    def poll_credit(self,now_ns):
        """Periodic report independent of DATA, so zero/stale credits can reopen."""
        active,_,w=self._advance(now_ns)
        if not active or (self._last_report is not None and now_ns-self._last_report<self.config.report_interval_ns): return None
        s=w.arq.feedback.sequencing.reassembly
        c=self.arq._feedback._data._fragments.config
        if self._report_sequence==UINT64_MAX: raise OverflowError('credit sequence exhausted')
        self._report_sequence+=1; self._last_report=now_ns
        r=CreditReport(self._sid,self._report_sequence,now_ns,
                       min(UINT32_MAX,max(0,c.max_inflight_messages-s.inflight_messages)),
                       min(UINT64_MAX,max(0,c.max_reserved_bytes-s.reserved_bytes)),
                       s.capacity_rejections)
        return TxItem(r.to_packet(self._connection.local_address,self._connection.peer_address),
                      min(UINT64_MAX,now_ns+self.config.max_report_age_ns))

    def on_credit(self,p,now_ns):
        active,_,_=self._advance(now_ns)
        if not active: return CreditDisposition.CLOSED
        try:
            r=CreditReport.from_packet(p)
            if (p.source!=self._connection.peer_address or p.destination!=self._connection.local_address
                    or p.wire_size>self._session.agreed_pdu_bytes or r.session_id!=self._sid or r.measured_ns>now_ns):
                raise ValueError('invalid credit address/session/time')
            previous=self._latest
            if previous is not None and (r.sequence<=previous.sequence or r.measured_ns<=previous.measured_ns):
                self._replay+=1; return CreditDisposition.REPLAY
            if previous is not None and r.capacity_rejections<previous.capacity_rejections:
                raise ValueError('credit rejection counter reverted')
        except ValueError:
            self._invalid+=1; return CreditDisposition.INVALID
        if now_ns-r.measured_ns>self.config.max_report_age_ns:
            self._stale+=1; return CreditDisposition.STALE
        if r.capacity_rejections>(previous.capacity_rejections if previous is not None else 0):
            # A newly observed receiver-capacity rejection is a congestion
            # signal and multiplicatively reduces the sender admission budget.
            self._window.observe(0,True)
        elif r.free_messages > 0 and r.free_bytes > 0:
            # Best-effort media has no per-packet ACK stream. A fresh receiver
            # report with unchanged rejection count and available capacity is
            # therefore the positive signal that lets its admission window
            # recover. Feed one additive credit per report (not one per packet)
            # to keep growth conservative and bounded by the configured maximum.
            self._window.observe(1,False)
        self._latest=r; self._accepted+=1
        self._advance(now_ns)
        return CreditDisposition.ACCEPTED

    def _result(self,kind,count=0,submission=None):
        self._admissions[kind]+=1
        return FlowSubmission(kind,count,submission)

    def _queue_fits(self,request,count,wire,q,now_ns):
        if count>q.free_packets or wire>q.free_bytes: return False
        if isinstance(self.queue,PrioritizedTransmissionQueue):
            policy=self.queue.qos; c=self.queue.config
            cls=self.queue._classes.get(request.stream_id,TrafficClass.BULK if request.policy==DeliveryPolicy.RELIABLE else TrafficClass.BEST_EFFORT)
            s=self.queue.qos_snapshot(now_ns).classes
            noncontrol=[v for v in s if v.traffic_class!=TrafficClass.CONTROL]
            ordinary=[v for v in noncontrol if v.traffic_class not in REALTIME]
            if (sum(v.occupied_packets for v in noncontrol)+count>c.max_packets-policy.control_reserved_packets
                    or sum(v.occupied_bytes for v in noncontrol)+wire>c.max_bytes-policy.control_reserved_bytes): return False
            if cls not in REALTIME and (sum(v.occupied_packets for v in ordinary)+count>c.max_packets-policy.control_reserved_packets-policy.realtime_reserved_packets
                    or sum(v.occupied_bytes for v in ordinary)+wire>c.max_bytes-policy.control_reserved_bytes-policy.realtime_reserved_bytes): return False
        return True

    def submit(self,request,now_ns):
        _uint(now_ns,UINT64_MAX,'flow clock')
        if not isinstance(request,ServiceRequest) or request.submitted_ns>now_ns: raise ValueError('invalid flow request')
        self._connection.limits.check_request(request)
        active,q,w=self._advance(now_ns)
        if not active: return self._result(FlowDisposition.CLOSED)
        cap=self.arq.fragment_payload_bytes; size=len(request.payload)
        count=(size+cap-1)//cap; wire=size+count*SEQUENCED_OVERHEAD_BYTES
        if count>self._window.maximum or count>self.arq._feedback._data._fragments.config.max_fragments_per_message:
            return self._result(FlowDisposition.TOO_LARGE,count)
        r=self._latest
        if r is None or now_ns-r.measured_ns>self.config.max_report_age_ns: return self._result(FlowDisposition.NO_CREDIT,count)
        messages,bytes_available=self._credit(now_ns)
        if messages<1 or size>bytes_available or len(self._debt)>=self.config.max_ledger_messages:
            return self._result(FlowDisposition.PEER_LIMIT,count)
        if self._live_fragments()+count>self._window.value: return self._result(FlowDisposition.WINDOW_LIMIT,count)
        first=w.arq.feedback.sequencing.last_generated_sequence+1
        if (self._staged is not None or w.queued_packets or
                (w.arq.pending_packets and first+count-1-w.send_base>=w.window_packets)
                or (request.policy==DeliveryPolicy.RELIABLE and w.arq.pending_bytes+wire>self.arq.config.max_pending_bytes)
                or not self._queue_fits(request,count,wire,q,now_ns)):
            return self._result(FlowDisposition.LOCAL_LIMIT,count)
        try: sub=self.arq.submit(request,now_ns)
        except BufferError: return self._result(FlowDisposition.LOCAL_LIMIT,count)
        if len(sub.update.new_packets)!=count: raise RuntimeError('exclusive producer release preflight violated')
        self._debt[sub.message_id]=_Debt(sub.message_id,request.policy,size,tuple(p.packet_id for p in sub.update.new_packets))
        # Under serialized exclusive use the preflight ensures admission. Keep
        # the exact generated batch if a custom queue nevertheless rejects it.
        result=self.queue.enqueue_update(sub.update,now_ns)
        if not result.accepted:
            self._staged=sub.update
            return self._result(FlowDisposition.STAGED,count,sub)
        return self._result(FlowDisposition.ACCEPTED,count,sub)

    def flush_staged(self,now_ns):
        active,_,_=self._advance(now_ns)
        if not active or self._staged is None: return self._staged is None
        if self.queue.enqueue_update(self._staged,now_ns).accepted:
            self._staged=None; return True
        return False

    def snapshot(self,now_ns):
        active,_,_=self._advance(now_ns); r=self._latest
        messages,bytes_available=self._credit(now_ns)
        return FlowSnapshot(active,now_ns,self._window.value,self._live_fragments(),
            r.sequence if r else None,now_ns-r.measured_ns if r else None,
            bool(r and now_ns-r.measured_ns<=self.config.max_report_age_ns),
            r.free_messages if r else 0,r.free_bytes if r else 0,messages,bytes_available,
            len(self._debt),sum(d.bytes for d in self._debt.values()),len(self._staged.outbound) if self._staged else 0,
            self._window.increases,self._window.decreases,self._window.congestion_events,self._report_sequence,self._accepted,
            self._invalid,self._stale,self._replay,tuple((d,self._admissions[d]) for d in FlowDisposition))
