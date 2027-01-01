"""Phase 9.19 — full-stack, two-node adaptive MAC simulation (no USRP).

Single-threaded virtual shared TDD time. All inter-node packets, including
connection establishment and feedback, pass through the real OFDM PHY.
"""
from collections import Counter
from dataclasses import dataclass
import argparse
import hashlib
import json
import math
from pathlib import Path

from adaptive_sdr.intelligence.compact_acm import CompactModel, ROBUST, profile_samples
from adaptive_sdr.mac.adaptive_profile import AdaptiveProfileTransmitter
from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, PhyTxResult, ServiceRequest, UINT64_MAX, _uint
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig
from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint, is_quality_feedback
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.flow_control import FlowController, FlowDisposition, is_credit_feedback
from adaptive_sdr.mac.health import ConnectionHealthMonitor, HealthConfig, HealthState
from adaptive_sdr.mac.packet import PacketKind
from adaptive_sdr.mac.qos import QoSConfig, PrioritizedTransmissionQueue, TrafficClass
from adaptive_sdr.mac.sequencing import SEQUENCED_OVERHEAD_BYTES
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig
from adaptive_sdr.mac.tdd import TddConfig, TddPlan, TddScheduledPort, sample_airtime_ns
from adaptive_sdr.mac.transmission_queue import TxItem
from adaptive_sdr.phy.advanced_channel import WirelessChannel

NODES=(11,22)
MTU=512
WINDOW=8
STREAM_CLASSES=((1,TrafficClass.VOICE),(2,TrafficClass.VIDEO),
                (3,TrafficClass.INTERACTIVE),(4,TrafficClass.BULK))


@dataclass(frozen=True,slots=True)
class SimulationMessage:
    source: int
    request_id: int
    stream_id: int
    payload: bytes
    policy: DeliveryPolicy
    release_after_ns: int=0

    def __post_init__(self):
        if type(self.source) is not int or self.source not in NODES:
            raise ValueError('unknown simulation source')
        _uint(self.request_id,UINT64_MAX,'simulation request ID')
        if type(self.stream_id) is not int or self.stream_id not in (1,2,3,4):
            raise ValueError('simulation stream must be 1..4')
        if not isinstance(self.payload,bytes) or not 1<=len(self.payload)<=WINDOW*(MTU-SEQUENCED_OVERHEAD_BYTES):
            raise ValueError('SDU must fit simulation maximum packet window')
        if not isinstance(self.policy,DeliveryPolicy): raise ValueError('invalid delivery policy')
        if type(self.release_after_ns) is not int or not 0<=self.release_after_ns<=30_000_000_000:
            raise ValueError('invalid message release offset')


@dataclass(frozen=True,slots=True)
class SimulationConfig:
    seed: int=919
    snr_db: float=28.
    cfo_hz: float=800.
    max_duration_ns: int=3_000_000_000
    max_bursts: int=512
    erase_first_reliable: tuple[int,...]=(11,22)
    erase_first_bitmap: tuple[int,...]=(22,)
    erase_first_reliable_attempts: int=1
    tdd_slot_ns: int=10_000_000
    tdd_guard_ns: int=500_000

    def __post_init__(self):
        _uint(self.seed,UINT64_MAX,'simulation seed')
        if (isinstance(self.snr_db,bool) or not isinstance(self.snr_db,(int,float))
                or not math.isfinite(self.snr_db) or not 0<=self.snr_db<=60):
            raise ValueError('invalid simulation SNR')
        if (isinstance(self.cfo_hz,bool) or not isinstance(self.cfo_hz,(int,float))
                or not math.isfinite(self.cfo_hz) or abs(self.cfo_hz)>10000):
            raise ValueError('invalid simulation CFO')
        if type(self.max_duration_ns) is not int or not 1_000_000<=self.max_duration_ns<=30_000_000_000:
            raise ValueError('invalid simulation deadline')
        if type(self.max_bursts) is not int or not 4<=self.max_bursts<=10000:
            raise ValueError('invalid burst limit')
        for values in (self.erase_first_reliable,self.erase_first_bitmap):
            if not isinstance(values,tuple) or any(type(v) is not int or v not in NODES for v in values) or len(set(values))!=len(values):
                raise ValueError('invalid erasure list')
        if (type(self.erase_first_reliable_attempts) is not int
                or not 1 <= self.erase_first_reliable_attempts <= 4):
            raise ValueError('reliable erasure attempts must be in 1..4')
        if type(self.tdd_slot_ns) is not int or not 2_000_000 <= self.tdd_slot_ns <= 20_000_000:
            raise ValueError('TDD slot duration must be in 2..20 ms')
        if type(self.tdd_guard_ns) is not int or not 100_000 <= self.tdd_guard_ns <= 1_000_000:
            raise ValueError('TDD guard duration must be in 0.1..1 ms')


def default_messages():
    """Deterministic synthetic application bytes, not captured audio/video."""
    messages=[]
    for addr in NODES:
        for rid,stream,size,policy in (
            (1,4,700,DeliveryPolicy.RELIABLE),
            (2,1,72,DeliveryPolicy.BEST_EFFORT),
            (3,2,350,DeliveryPolicy.BEST_EFFORT),
            (4,3,100,DeliveryPolicy.RELIABLE),
            (5,4,360,DeliveryPolicy.RELIABLE),
            (6,1,64,DeliveryPolicy.BEST_EFFORT),
            (7,4,350,DeliveryPolicy.RELIABLE),
        ):
            messages.append(SimulationMessage(addr,rid,stream,bytes((addr+rid+i)%251 for i in range(size)),policy,
                                              {5:80_000_000,6:110_000_000,7:140_000_000}.get(rid,0)))
    return tuple(messages)


def _kind(p):
    if p.kind==PacketKind.DATA: return 'data'
    if is_credit_feedback(p): return 'credit'
    if is_quality_feedback(p): return 'quality'
    if p.payload.startswith(b'AHLT'): return 'heartbeat'
    if p.payload.startswith(b'ABAK'): return 'bitmap'
    if p.payload.startswith(b'ACON'): return 'handshake'
    return 'arq_feedback'


class _Node:
    def __init__(self,connection,port,model):
        self.connection,self.port=connection,port
        self.arq=AdaptiveTimeoutEndpoint(connection,bitmap_config=BitmapAckConfig(64,4,5_000_000),
                                         window_config=SlidingWindowConfig(WINDOW))
        self.quality=ChannelFeedbackEndpoint(connection)
        self.tx=AdaptiveProfileTransmitter(self.quality,port,model)
        self.queue=PrioritizedTransmissionQueue(self.tx,self.arq,qos=QoSConfig(stream_classes=STREAM_CLASSES))
        self.flow=FlowController(self.queue)
        self.health=ConnectionHealthMonitor(connection,HealthConfig(100_000_000,80_000_000,3))
        self.sent={}; self.received={}

    @staticmethod
    def _require(result):
        # This is a bounded simulation, not a production outbox. Fail
        # explicitly if an internally generated control/retry batch cannot
        # enter the queue. Never silently discard reliable updates.
        if not result.accepted:
            raise RuntimeError('simulation outbound recovery/control batch backpressured')

    def _items(self,items,t):
        items=tuple(items)
        if items: self._require(self.queue.enqueue(items,t))

    def poll(self,t):
        if not self.flow.flush_staged(t):
            raise RuntimeError('simulation staged SDU backpressured')
        self._require(self.queue.enqueue_update(self.arq.poll(t),t))
        packet=self.health.poll(t)
        if packet is not None: self._items((TxItem(packet,t+self.health.config.reply_timeout_ns),),t)
        credit=self.flow.poll_credit(t)
        if credit is not None: self._items((credit,),t)
        report=self.quality.poll(t)
        if report is not None: self._items((TxItem(report),),t)

    def submit(self,msg,t,ready_ns):
        sub=self.flow.submit(ServiceRequest(msg.request_id,msg.stream_id,msg.payload,msg.policy,ready_ns),t)
        if sub.accepted: self.sent[msg.request_id]=sub.submission.message_id
        elif sub.disposition in (FlowDisposition.CLOSED,FlowDisposition.TOO_LARGE):
            raise RuntimeError('permanent simulation admission failure: '+sub.disposition.value)
        return sub.accepted

    def receive(self,got,iq,t):
        self.quality.observe_rx(self.port,got,iq,t)
        for item in got.accepted:
            p=item.packet; k=_kind(p)
            if k=='data':
                result=self.arq.on_data(p,t)
                self._items((TxItem(v) for v in result.data.feedback),t)
                m=result.data.received.message
                if m is not None:
                    if m.message_id in self.received: raise RuntimeError('duplicate application delivery')
                    self.received[m.message_id]=(m.indication,m.policy)
            elif k=='credit': self.flow.on_credit(p,t)
            elif k=='quality': self.quality.on_feedback(p,t)
            elif k=='heartbeat':
                reply=self.health.on_packet(p,t)
                if reply is not None: self._items((TxItem(reply,t+self.health.config.reply_timeout_ns),),t)
            elif k=='handshake':
                reply=self.connection.on_packet(p,t)
                if reply is not None: self._items((TxItem(reply),),t)
            else: self._require(self.queue.enqueue_update(self.arq.on_feedback(p,t).update,t))

    def telemetry(self,t):
        a=self.arq.snapshot(t); b=a.bitmap; w=b.window.arq
        q=self.queue.qos_snapshot(t); f=self.flow.snapshot(t)
        h=self.health.snapshot(t); c=self.quality.snapshot(t); x=self.tx.snapshot()
        return {
            'health':h.state.value,'heartbeat_replies':h.replies_received,
            'heartbeat_timeouts':h.probes_timed_out,
            'acknowledged_messages':w.acknowledged_messages,'pending_packets':len(w.pending_packets),
            'failed_messages':w.failed_messages,'retransmissions':w.retransmissions_generated,
            'bitmap_applied':b.bitmap_packets_applied,'bitmap_entries_acked':b.bitmap_entries_acknowledged,
            'rto_ns':a.timing.rto_ns,'rtt_samples':a.timing.samples,
            'quality_measurements':c.measurements,'quality_accepted':c.accepted,
            'credit_accepted':f.reports_accepted,'congestion_window':f.congestion_window,
            'congestion_events':f.congestion_events,
            'admission_counts':{d.value:n for d,n in f.admissions},
            'model_prepared':x.model_prepared,'robust_data_prepared':x.robust_prepared,
            'profile_switches':x.switches,
            'queue_high_packets':q.queue.high_water_packets,'queue_high_bytes':q.queue.high_water_bytes,
            'queue_backpressure':q.queue.backpressure_batches,'queue_expired':q.queue.expired,
            'traffic_prepared':{s.traffic_class.value:s.prepared for s in q.classes},
        }


class _Link:
    def __init__(self,config,model):
        self.config=config; self.model=model
        self.plan=TddPlan(TddConfig(config.tdd_slot_ns,config.tdd_slot_ns,config.tdd_guard_ns))
        self.connections={addr:ConnectionEndpoint(addr,other,role,MacLimits(max_pdu_bytes=MTU),
                                                    nonce_factory=lambda addr=addr:100+addr)
                          for addr,other,role in ((11,22,ConnectionRole.INITIATOR),(22,11,ConnectionRole.RESPONDER))}
        self.ports={addr:TddScheduledPort(self.plan,c.role,addr,c.peer_address,c.limits)
                    for addr,c in self.connections.items()}
        self.now=0; self.seq=0; self.trace=[]; self.erased=set()
        self._first_reliable_packet={}; self._reliable_attempts={}
        self.nodes={}
        self.noise_variance=10**(-config.snr_db/10)

    def _send(self,burst,reason,transmit=True,decision=None):
        p=burst.packet; rr=burst.reservation
        if self.trace and rr.start_ns<self.trace[-1]['end_ns']:
            raise RuntimeError('overlapping virtual TDD bursts')
        if rr.end_ns>self.config.max_duration_ns:
            raise RuntimeError('burst exceeds simulation deadline')
        k=_kind(p)
        key=(p.source,k)
        reliable_target=False
        reliable_attempt=None
        if transmit and k=='data' and p.policy==DeliveryPolicy.RELIABLE and p.source in self.config.erase_first_reliable:
            target=self._first_reliable_packet.setdefault(p.source,p.packet_id)
            if p.packet_id==target:
                reliable_attempt=self._reliable_attempts.get((p.source,p.packet_id),0)+1
                self._reliable_attempts[(p.source,p.packet_id)]=reliable_attempt
                reliable_target=True
        erase=(transmit and (
            (reliable_target and reliable_attempt<=self.config.erase_first_reliable_attempts)
            or (k=='bitmap' and key not in self.erased and p.source in self.config.erase_first_bitmap)))
        got=iq=None
        if erase: self.erased.add(key)
        if transmit and not erase:
            iq=WirelessChannel(snr_db=self.config.snr_db,cfo_hz=self.config.cfo_hz,
                              sample_rate=self.ports[p.source].sample_rate_hz,
                              seed=self.config.seed+self.seq).apply(burst.iq)
            got=self.ports[p.destination].receive(iq,self.noise_variance,rr.start_ns,rr.end_ns)
            if len(got.accepted)>1 or (got.accepted and got.accepted[0].packet!=p):
                raise RuntimeError('unexpected decoded packet identity')
        self.now=rr.end_ns
        status='aborted' if not transmit else 'erased' if erase else 'decoded' if got.accepted else 'phy_miss'
        self.trace.append({'source':p.source,'destination':p.destination,'packet_id':p.packet_id,
                           'kind':k,'stream_id':p.stream_id,'policy':p.policy.value,
                           'phy_sequence':self.seq,'start_ns':rr.start_ns,'end_ns':rr.end_ns,
                           'modulation':burst.modulation,'coding':burst.coding,
                           'reason':reason,'status':status,'reliable_attempt':reliable_attempt,
                           'feedback_sequence':decision.report_sequence if decision else None,
                           'feedback_age_at_finish_ns':decision.feedback_age_at_finish_ns if decision else None})
        self.seq+=1
        return got,iq

    def establish(self):
        p=self.connections[11].start(self.now)
        for _ in range(4):
            if p is None: raise RuntimeError('handshake ended before four messages')
            burst=self.ports[p.source].prepare(p,self.seq,*ROBUST,self.now)
            got,_=self._send(burst,'handshake')
            if not got.accepted: raise RuntimeError('simulation handshake PHY decode failed')
            p=self.connections[p.destination].on_packet(got.accepted[0].packet,self.now)
        a,b=self.connections[11],self.connections[22]
        if p is not None or a.session is None or b.session is None or a.session.session_id!=b.session.session_id:
            raise RuntimeError('simulation handshake failed to establish matching sessions')
        self.nodes={addr:_Node(c,self.ports[addr],self.model) for addr,c in self.connections.items()}

    def step(self):
        ready=[]
        for addr,n in self.nodes.items():
            if n.queue.snapshot(self.now).queued_packets:
                # Reserve only when even a full-sized robust PDU fits.
                # Otherwise select the peer's upcoming slot before this
                # endpoint's following slot; never jump over it merely
                # because a late-in-slot packet would have been deferred.
                earliest=n.port.scheduler.snapshot(self.now).next_available_ns
                slot=self.plan.next_tx_slot(n.connection.role,earliest)
                bound=sample_airtime_ns(profile_samples(ROBUST,MTU),n.port.sample_rate_hz)
                if earliest+bound>slot.end_ns:
                    earliest=self.plan.next_tx_slot(n.connection.role,slot.end_ns).start_ns
                ready.append((earliest,addr))
        if not ready:
            self.now=min(self.config.max_duration_ns,self.now+1_000_000)
            return
        start,addr=min(ready)
        self.now=min(start,self.config.max_duration_ns)
        if self.now>=self.config.max_duration_ns: return
        n=self.nodes[addr]
        lease=n.queue.prepare_next(self.seq,self.now)
        if lease is None:
            self.now=min(self.config.max_duration_ns,self.now+1_000_000)
            return
        b=lease.adaptive.burst; rr=b.reservation
        if rr.end_ns>self.config.max_duration_ns:
            n.queue.complete(lease.lease_id,PhyTxResult(self.seq,False,self.now,'simulation deadline'))
            self.now=self.config.max_duration_ns
            return
        eligible=n.queue.eligible(lease.lease_id,rr.start_ns)
        n.queue.complete(lease.lease_id,PhyTxResult(self.seq,eligible,rr.end_ns,'' if eligible else 'lease no longer eligible'))
        got,iq=self._send(b,lease.adaptive.decision.reason,eligible,lease.adaptive.decision)
        if got is not None: self.nodes[b.packet.destination].receive(got,iq,self.now)


def _all_delivered_exact(messages, nodes):
    """Check delivery state without constructing report rows or hashing payloads."""
    for message in messages:
        node = nodes[message.source]
        message_id = node.sent.get(message.request_id)
        if message_id is None:
            return False
        remote = nodes[node.connection.peer_address]
        received = remote.received.get(message_id)
        if received is None:
            return False
        indication, policy = received
        if (indication.payload != message.payload
                or indication.stream_id != message.stream_id
                or policy != message.policy):
            return False
    return True


def run_simulation(model,messages=None,config=None):
    """Return a deterministic bounded JSON-compatible report; no RF or file IO."""
    if not isinstance(model,CompactModel): raise ValueError('expected compact ACM model')
    c=config if config is not None else SimulationConfig()
    if not isinstance(c,SimulationConfig): raise ValueError('expected simulation config')
    msgs=default_messages() if messages is None else messages
    if (not isinstance(msgs,tuple) or not 1<=len(msgs)<=64 or any(not isinstance(m,SimulationMessage) for m in msgs)
            or len({(m.source,m.request_id) for m in msgs})!=len(msgs)):
        raise ValueError('expected 1..64 distinct simulation messages')
    link=_Link(c,model); link.establish()
    ready_ns=link.now
    pending=list(msgs)
    expected_acks=Counter(m.source for m in msgs if m.policy==DeliveryPolicy.RELIABLE)

    def deliveries():
        rows=[]
        for m in msgs:
            node=link.nodes[m.source]; remote=link.nodes[node.connection.peer_address]
            mid=node.sent.get(m.request_id)
            got=remote.received.get(mid)
            ind,policy=got if got is not None else (None,None)
            valid=(ind is not None and ind.payload==m.payload and ind.stream_id==m.stream_id and policy==m.policy)
            rows.append({'source':m.source,'request_id':m.request_id,'stream_id':m.stream_id,
                         'policy':m.policy.value,'bytes':len(m.payload),'message_id':mid,
                         'expected_sha256':hashlib.sha256(m.payload).hexdigest(),
                         'received_sha256':hashlib.sha256(ind.payload).hexdigest() if ind else None,
                         'released_ns':ready_ns+m.release_after_ns,
                         'delivered_ns':ind.received_ns if ind else None,
                         'latency_ns':ind.received_ns-ready_ns-m.release_after_ns if ind else None,'exact':valid})
        return rows

    while link.now<c.max_duration_ns and link.seq<c.max_bursts:
        for n in link.nodes.values(): n.poll(link.now)
        for msg in tuple(pending):
            released=ready_ns+msg.release_after_ns
            if link.now>=released and link.nodes[msg.source].submit(msg,link.now,released): pending.remove(msg)
        link.step()
        stats={addr:n.telemetry(link.now) for addr,n in link.nodes.items()}
        # Keep the hot simulation loop allocation-light: report dictionaries,
        # SHA-256 digests and sorted presentation data are built only once,
        # after the simulation ends.
        if (not pending and _all_delivered_exact(msgs, link.nodes)
                and all(s['acknowledged_messages']==expected_acks[addr] and s['pending_packets']==0
                        and s['health']==HealthState.HEALTHY.value and s['credit_accepted']>0
                        for addr,s in stats.items())
                and all(stats[other]['quality_accepted']>0 for other in {m.source for m in msgs})):
            break

    rows=deliveries()
    stats={addr:n.telemetry(link.now) for addr,n in link.nodes.items()}
    # Report actual decoded deliveries and independent reliable ACK evidence.
    matched=all(row['exact'] for row in rows)
    acks=all(s['acknowledged_messages']==expected_acks[addr] and s['pending_packets']==0
             and s['failed_messages']==0 for addr,s in stats.items())
    healthy=all(s['health']==HealthState.HEALTHY.value for s in stats.values())
    credits=all(s['credit_accepted']>0 for s in stats.values())
    quality=all(stats[addr]['quality_accepted']>0 for addr in {m.source for m in msgs})
    exact_count=sum(row['exact'] for row in rows)
    # Prevent success with unexpected or duplicate deliveries.
    total_rx=sum(len(n.received) for n in link.nodes.values())
    model_exercised=all(stats[addr]['model_prepared']>0 for addr in {m.source for m in msgs})
    expected_erasures={(addr,'data') for addr in c.erase_first_reliable}|{(addr,'bitmap') for addr in c.erase_first_bitmap}
    # The default workload deliberately exercises both adaptation and loss
    # recovery. Custom workloads (e.g. a single SDU) may not need them.
    default_checks=(messages is not None or (model_exercised and expected_erasures<=link.erased
                    and all(s['bitmap_applied']>0 and s['rtt_samples']>0 for s in stats.values())))
    passed=matched and acks and healthy and credits and quality and total_rx==len(msgs) and default_checks
    return {'schema_version':1,'passed':passed,'seed':c.seed,'snr_db':c.snr_db,'cfo_hz':c.cfo_hz,
            'scope':'shared-clock software OFDM/TDD simulation only',
            'session_id':link.connections[11].session.session_id,'elapsed_ns':link.now,
            'messages_requested':len(msgs),'messages_exact':exact_count,'reliable_acknowledgement':acks,
            'heartbeat_healthy':healthy,'credit_feedback_received':credits,'quality_feedback_received':quality,
            'model_exercised':model_exercised,'default_workload_checks':default_checks,
            'erasures':sorted([list(x) for x in link.erased]),
            'reliable_erasure_attempts':c.erase_first_reliable_attempts,
            'tdd_slot_ns':c.tdd_slot_ns,'tdd_guard_ns':c.tdd_guard_ns,
            'burst_counts':dict(Counter(row['status'] for row in link.trace)),
            'traffic_counts':dict(Counter(row['kind'] for row in link.trace)),
            'nodes':stats,'deliveries':rows,'trace':link.trace}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=Path('configs/phase9_compact_acm_model.json'))
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    result=run_simulation(CompactModel.load(args.model))
    if args.output is not None:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('trace','deliveries')},indent=2))
    if not result['passed']: raise SystemExit(1)


if __name__=='__main__': main()
