"""Phase 9.16 — opt-in local QoS for the bounded adaptive TDD TX queue.

Weighted packet service, reserved admission headroom and best-effort queue
age limits; not a negotiated traffic class, guaranteed RF bitrate, or an
end-to-end latency contract. ARQ and existing TDD reservations are unchanged.
"""
from dataclasses import dataclass
from enum import Enum

from adaptive_sdr.mac.architecture import DeliveryPolicy, UINT32_MAX, UINT64_MAX, _uint
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.transmission_queue import TransmissionQueue, TxQueueConfig, TxItem, TxQueueSnapshot


class TrafficClass(str,Enum):
    CONTROL='control'
    VOICE='voice'
    VIDEO='video'
    INTERACTIVE='interactive'
    BULK='bulk'
    BEST_EFFORT='best_effort'


CLASSES=tuple(TrafficClass)
REALTIME=(TrafficClass.VOICE,TrafficClass.VIDEO,TrafficClass.INTERACTIVE)


@dataclass(frozen=True,slots=True)
class QoSConfig:
    """Stream IDs are local application assignments; no new MAC wire bits."""
    stream_classes: tuple[tuple[int,TrafficClass],...]=()
    weights: tuple[int,...]=(8,6,4,2,1,1)
    control_reserved_packets: int=8
    control_reserved_bytes: int=8*1024
    realtime_reserved_packets: int=24
    realtime_reserved_bytes: int=24*1024
    voice_age_ns: int=100_000_000
    video_age_ns: int=250_000_000
    interactive_age_ns: int=500_000_000

    def __post_init__(self):
        if not isinstance(self.stream_classes,tuple) or len(self.stream_classes)>65536:
            raise ValueError('expected bounded immutable stream mapping')
        seen=set()
        for entry in self.stream_classes:
            if not isinstance(entry,tuple) or len(entry)!=2:
                raise ValueError('invalid stream classification entry')
            stream,cls=entry
            _uint(stream,UINT32_MAX,'QoS stream ID')
            if stream==0 or stream in seen or not isinstance(cls,TrafficClass) or cls==TrafficClass.CONTROL:
                raise ValueError('invalid or duplicate DATA stream classification')
            seen.add(stream)
        if (not isinstance(self.weights,tuple) or len(self.weights)!=len(CLASSES)
                or any(type(v) is not int or not 1<=v<=64 for v in self.weights)):
            raise ValueError('one positive bounded packet weight per class required')
        for v in (self.control_reserved_packets,self.control_reserved_bytes,self.realtime_reserved_packets,self.realtime_reserved_bytes):
            if type(v) is not int or v<0:
                raise ValueError('invalid QoS reserved capacity')
        for v in (self.voice_age_ns,self.video_age_ns,self.interactive_age_ns):
            if type(v) is not int or not 1<=v<=UINT64_MAX:
                raise ValueError('invalid QoS best-effort queue age')

    @property
    def cycle(self):
        """Interleaved weighted round robin, in descending class order."""
        return tuple(cls for i in range(max(self.weights))
                     for cls,w in zip(CLASSES,self.weights) if i<w)


@dataclass(frozen=True,slots=True)
class ClassQueueStats:
    traffic_class: TrafficClass
    queued_packets: int
    queued_bytes: int
    occupied_packets: int
    occupied_bytes: int
    prepared: int
    transport_successes: int
    transport_failures: int
    total_wait_ns: int
    max_wait_ns: int

    @property
    def mean_wait_ns(self):
        return self.total_wait_ns/self.prepared if self.prepared else 0.0


@dataclass(frozen=True,slots=True)
class QoSSnapshot:
    queue: TxQueueSnapshot
    classes: tuple[ClassQueueStats,...]
    reserved_capacity_rejections: int
    next_cycle_index: int


class PrioritizedTransmissionQueue(TransmissionQueue):
    """Drop-in opt-in queue with FIFO within each traffic class.

    All CONTROL is classified independently of stream ID. DATA classes are
    explicit immutable stream assignments; unknown reliable DATA is BULK,
    unknown best-effort DATA is BEST_EFFORT. Reliable deadlines remain ARQ's
    responsibility. Unused service opportunities are skipped, not banked.
    """
    def __init__(self,transmitter,arq,config=None,qos=None):
        super().__init__(transmitter,arq,config)
        if qos is not None and not isinstance(qos,QoSConfig):
            raise ValueError('expected QoS configuration')
        self.qos=qos if qos is not None else QoSConfig()
        q=self.qos
        if (q.control_reserved_packets+q.realtime_reserved_packets>=self.config.max_packets
                or q.control_reserved_bytes+q.realtime_reserved_bytes>=self.config.max_bytes):
            raise ValueError('QoS reserves must leave capacity for ordinary DATA')
        self._classes=dict(q.stream_classes)
        self._cycle=q.cycle
        self._cursor=0
        self._selected=None
        self._reserved_rejections=0
        # Counters only, no additional ownership of packets or IQ.
        self._stats={cls:[0,0,0,0,0] for cls in CLASSES}

    def classify(self,packet):
        if not isinstance(packet,MacPacket):
            raise ValueError('expected MAC packet')
        if packet.kind==PacketKind.CONTROL:
            return TrafficClass.CONTROL
        return self._classes.get(packet.stream_id,TrafficClass.BULK if packet.policy==DeliveryPolicy.RELIABLE else TrafficClass.BEST_EFFORT)

    def _normalized(self,item,now_ns):
        item=super()._normalized(item,now_ns)
        if item.packet.policy==DeliveryPolicy.BEST_EFFORT:
            age={TrafficClass.VOICE:self.qos.voice_age_ns,TrafficClass.VIDEO:self.qos.video_age_ns,
                 TrafficClass.INTERACTIVE:self.qos.interactive_age_ns}.get(self.classify(item.packet))
            if age is not None:
                deadline=min(UINT64_MAX,now_ns+age)
                if item.expires_ns is not None:
                    deadline=min(deadline,item.expires_ns)
                item=TxItem(item.packet,deadline)
        return item

    def _admission_allowed(self,staged):
        """Nested reserve limits, including the active lease, no eviction.

        Non-control cannot consume the control reserve. Ordinary DATA cannot
        consume either reserve. High classes may use unreserved capacity too.
        Aggregate limits do not depend on a mixed batch's arrival order.
        """
        q,c=self.qos,self.config
        noncontrol_n=noncontrol_b=ordinary_n=ordinary_b=0
        records=list(staged.values())
        if self._active is not None:
            records.append(self._active.record)
        for item in records:
            cls=self.classify(item.packet)
            if cls!=TrafficClass.CONTROL:
                noncontrol_n+=1; noncontrol_b+=item.packet.wire_size
                if cls not in REALTIME:
                    ordinary_n+=1; ordinary_b+=item.packet.wire_size
        allowed=(noncontrol_n<=c.max_packets-q.control_reserved_packets
                 and noncontrol_b<=c.max_bytes-q.control_reserved_bytes
                 and ordinary_n<=c.max_packets-q.control_reserved_packets-q.realtime_reserved_packets
                 and ordinary_b<=c.max_bytes-q.control_reserved_bytes-q.realtime_reserved_bytes)
        if not allowed:
            self._reserved_rejections+=1
        return allowed

    def _select_next(self):
        """Find first queued entry per class, then the next service opportunity."""
        heads={}
        for pid,record in self._fifo.items():
            cls=self.classify(record.packet)
            if cls not in heads:
                heads[cls]=(pid,record)
        for offset in range(len(self._cycle)):
            idx=(self._cursor+offset)%len(self._cycle)
            head=heads.get(self._cycle[idx])
            if head is not None:
                self._selected=idx
                return head
        raise RuntimeError('nonempty QoS queue lacks a classified head')

    def prepare_next(self,phy_sequence,now_ns):
        self._selected=None
        lease=super().prepare_next(phy_sequence,now_ns)
        if lease is not None:
            # Consume an opportunity only for an actual successful reservation.
            # Expired/pruned records and encoder errors do not consume credit.
            self._cursor=(self._selected+1)%len(self._cycle)
            st=self._stats[self.classify(lease.record.packet)]
            wait=lease.adaptive.burst.reservation.start_ns-lease.record.admitted_ns
            st[0]+=1; st[3]+=wait; st[4]=max(st[4],wait)
        return lease

    def complete(self,lease_id,result):
        cls=self.classify(self._lease(lease_id).record.packet)
        super().complete(lease_id,result)
        self._stats[cls][1 if result.transmitted else 2]+=1

    def qos_snapshot(self,now_ns):
        base=super().snapshot(now_ns)
        counts={cls:[0,0,0,0] for cls in CLASSES}
        for record in self._fifo.values():
            st=counts[self.classify(record.packet)]; sz=record.packet.wire_size
            st[0]+=1; st[1]+=sz; st[2]+=1; st[3]+=sz
        if self._active is not None:
            record=self._active.record
            st=counts[self.classify(record.packet)]; st[2]+=1; st[3]+=record.packet.wire_size
        return QoSSnapshot(base,tuple(ClassQueueStats(cls,*counts[cls],*self._stats[cls]) for cls in CLASSES),
                           self._reserved_rejections,self._cursor)
