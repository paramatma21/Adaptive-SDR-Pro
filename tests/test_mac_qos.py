import unittest
from dataclasses import replace
from pathlib import Path
from collections import Counter

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.adaptive_profile import AdaptiveProfileTransmitter
from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.architecture import DeliveryPolicy as D, MacLimits, PhyTxResult, ServiceRequest
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig
from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint, QualityDisposition, is_quality_feedback
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole as Role
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.qos import CLASSES, TrafficClass as C, QoSConfig, PrioritizedTransmissionQueue
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig
from adaptive_sdr.mac.tdd import TddConfig,TddPlan,TddScheduledPort
from adaptive_sdr.mac.transmission_queue import TransmissionQueue, TxQueueConfig, TxItem, QueueAdmission as A
from adaptive_sdr.phy.advanced_channel import WirelessChannel

MODEL=CompactModel.load(Path(__file__).resolve().parents[1]/'configs'/'phase9_compact_acm_model.json')
MAPPING=((1,C.VOICE),(2,C.VIDEO),(3,C.INTERACTIVE),(4,C.BULK))
CONFIG=QoSConfig(stream_classes=MAPPING)


def best(pid,stream=5,payload=b'x',control=False,src=11,dst=22):
    return MacPacket(src,dst,pid,stream,PacketKind.CONTROL if control else PacketKind.DATA,D.BEST_EFFORT,payload)


def pair(config=None,qos=None,plan=None):
    a=ConnectionEndpoint(11,22,Role.INITIATOR,MacLimits(max_pdu_bytes=512),nonce_factory=lambda:101)
    b=ConnectionEndpoint(22,11,Role.RESPONDER,a.limits,nonce_factory=lambda:202)
    a.on_packet(b.on_packet(a.on_packet(b.on_packet(a.start(0),1),2),3),4)
    plan=plan if plan is not None else TddPlan()
    ap=TddScheduledPort(plan,Role.INITIATOR,11,22,a.limits)
    bp=TddScheduledPort(plan,Role.RESPONDER,22,11,b.limits)
    x,y=ChannelFeedbackEndpoint(a),ChannelFeedbackEndpoint(b)
    aa=AdaptiveTimeoutEndpoint(a,bitmap_config=BitmapAckConfig(64,1,5_000_000),window_config=SlidingWindowConfig(8))
    bb=AdaptiveTimeoutEndpoint(b,bitmap_config=BitmapAckConfig(64,1,5_000_000),window_config=SlidingWindowConfig(8))
    qa=PrioritizedTransmissionQueue(AdaptiveProfileTransmitter(x,ap,MODEL),aa,config,qos or CONFIG)
    qb=PrioritizedTransmissionQueue(AdaptiveProfileTransmitter(y,bp,MODEL),bb,config,qos or CONFIG)
    return a,b,ap,bp,x,y,aa,bb,qa,qb


def complete(q,lease,success=True):
    burst=lease.adaptive.burst; rr=burst.reservation
    q.complete(lease.lease_id,PhyTxResult(burst.phy_sequence,success,rr.end_ns,'' if success else 'local dropped burst'))
    return rr.end_ns


def packet_for(cls,pid):
    if cls==C.CONTROL: return best(pid,0,control=True)
    stream={C.VOICE:1,C.VIDEO:2,C.INTERACTIVE:3,C.BULK:4,C.BEST_EFFORT:5}[cls]
    return best(pid,stream)


def stats(q,now): return {s.traffic_class:s for s in q.qos_snapshot(now).classes}


class TestQoS(unittest.TestCase):
    def test_config_classification_and_fifo_opt_in(self):
        for kwargs in (dict(weights=(1,2)),dict(weights=(1,1,1,1,1,0)),dict(stream_classes=((1,C.CONTROL),)),dict(stream_classes=((1,C.VOICE),(1,C.VIDEO))),dict(stream_classes=((0,C.VOICE),)),dict(voice_age_ns=0)):
            with self.assertRaises(ValueError): QoSConfig(**kwargs)
        with self.assertRaises(ValueError): pair(TxQueueConfig(32,100000))
        a,b,ap,bp,x,y,aa,bb,q,_=pair()
        for cls in CLASSES: self.assertEqual(q.classify(packet_for(cls,3)),cls)
        self.assertEqual(q.classify(replace(best(3),policy=D.RELIABLE)),C.BULK)
        self.assertEqual(q.classify(best(3,1,control=True)),C.CONTROL)
        fifo=TransmissionQueue(q.transmitter,aa)
        fifo.enqueue([TxItem(best(1,5)),TxItem(best(2,0,control=True))],4)
        self.assertEqual(fifo.prepare_next(1,4).record.packet.packet_id,1)

    def test_interleaved_weighted_cycle_fairness_fifo_and_metrics(self):
        config=replace(CONFIG,voice_age_ns=10**12,video_age_ns=10**12,interactive_age_ns=10**12)
        a,b,ap,bp,x,y,aa,bb,q,_=pair(qos=config)
        packets=[]; byclass={cls:[] for cls in CLASSES}; pid=10
        # Enough backlog for two exact cycles, enqueue reverse class order.
        for cls,w in reversed(tuple(zip(CLASSES,config.weights))):
            for _ in range(2*w):
                p=packet_for(cls,pid); pid+=1; packets.append(TxItem(p)); byclass[cls].append(p.packet_id)
        self.assertTrue(q.enqueue(packets,4).accepted)
        seen=[]; t=4
        for i in range(len(packets)):
            lease=q.prepare_next(i,t)
            self.assertIsNotNone(lease)
            cls=q.classify(lease.record.packet); seen.append(cls)
            self.assertEqual(lease.record.packet.packet_id,byclass[cls].pop(0))
            self.assertIsNone(q.prepare_next(i,t))
            t=complete(q,lease,success=i!=3)
        self.assertEqual(tuple(seen),config.cycle*2)
        self.assertEqual(Counter(seen),dict(zip(CLASSES,(2*w for w in config.weights))))
        s=q.qos_snapshot(t)
        self.assertEqual(s.queue.occupied_packets,0)
        self.assertEqual(sum(c.prepared for c in s.classes),len(packets))
        self.assertEqual(sum(c.transport_successes for c in s.classes),len(packets)-1)
        self.assertEqual(sum(c.transport_failures for c in s.classes),1)
        self.assertEqual(sum(c.total_wait_ns for c in s.classes),s.queue.total_queue_wait_ns)
        self.assertEqual(max(c.max_wait_ns for c in s.classes),s.queue.max_queue_wait_ns)

    def test_reserved_packet_and_byte_capacity_atomic(self):
        p=best(1,4); size=p.wire_size
        qos=replace(CONFIG,control_reserved_packets=1,realtime_reserved_packets=2,
                    control_reserved_bytes=size,realtime_reserved_bytes=size*2)
        a,b,ap,bp,x,y,aa,bb,q,_=pair(TxQueueConfig(6,size*6),qos)
        self.assertTrue(q.enqueue([TxItem(best(i,4)) for i in (1,2,3)],4).accepted)
        self.assertEqual(q.enqueue([TxItem(best(4,1)),TxItem(best(5,4))],4).disposition,A.BACKPRESSURE)
        self.assertEqual(q.snapshot(4).queued_packets,3)
        self.assertTrue(q.enqueue([TxItem(best(4,1)),TxItem(best(5,2))],4).accepted)
        self.assertEqual(q.enqueue([TxItem(best(6,1))],4).disposition,A.BACKPRESSURE)
        self.assertTrue(q.enqueue([TxItem(best(6,0,control=True))],4).accepted)
        self.assertEqual(q.qos_snapshot(4).reserved_capacity_rejections,2)
        lease=q.prepare_next(1,4)
        self.assertEqual(q.classify(lease.record.packet),C.CONTROL)
        s=stats(q,4)[C.CONTROL]
        self.assertEqual((s.queued_packets,s.occupied_packets),(0,1))
        self.assertEqual(q.enqueue([TxItem(best(7,0,control=True))],4).disposition,A.BACKPRESSURE)
        t=complete(q,lease)
        self.assertTrue(q.enqueue([TxItem(best(7,0,control=True))],t).accepted)
        # Byte reserve independent of packet count.
        a,b,ap,bp,x,y,aa,bb,q,_=pair(TxQueueConfig(40,size*6),qos)
        self.assertTrue(q.enqueue([TxItem(best(i,4)) for i in (1,2,3)],4).accepted)
        self.assertEqual(q.enqueue([TxItem(best(4,4))],4).disposition,A.BACKPRESSURE)
        self.assertEqual(q.qos_snapshot(4).reserved_capacity_rejections,1)

    def test_control_headroom_counted_with_ordinary_active(self):
        s=best(1,4).wire_size
        qos=replace(CONFIG,control_reserved_packets=1,realtime_reserved_packets=1,
                    control_reserved_bytes=s,realtime_reserved_bytes=s)
        a,b,ap,bp,x,y,aa,bb,q,_=pair(TxQueueConfig(3,3*s),qos)
        q.enqueue([TxItem(best(1,4))],4); lease=q.prepare_next(1,4)
        self.assertEqual(q.enqueue([TxItem(best(2,4))],4).disposition,A.BACKPRESSURE)
        self.assertTrue(q.enqueue([TxItem(best(3,1)),TxItem(best(4,0,control=True))],4).accepted)
        self.assertEqual(q.snapshot(4).occupied_packets,3)
        t=complete(q,lease)
        self.assertTrue(q.enqueue([TxItem(best(2,4))],t).accepted)

    def test_age_expiry_explicit_tightening_and_reliable_no_expiry(self):
        qos=replace(CONFIG,voice_age_ns=10,video_age_ns=20,interactive_age_ns=30)
        a,b,ap,bp,x,y,aa,bb,q,_=pair(qos=qos)
        p=best(1,1)
        q.enqueue([TxItem(p)],4)
        q.enqueue([TxItem(p)],10) # does not extend first admission's deadline
        q.enqueue([TxItem(best(2,2),12)],10)
        sub=aa.submit(ServiceRequest(3,1,b'reliable voice',D.RELIABLE,10),10)
        self.assertTrue(q.enqueue_update(sub.update,10).accepted)
        self.assertEqual(q.snapshot(15).expired,2)
        lease=q.prepare_next(1,15)
        self.assertEqual(lease.record.packet,sub.update.outbound[0])
        self.assertIsNone(lease.record.item.expires_ns)
        self.assertEqual(q.classify(lease.record.packet),C.VOICE)

    def test_empty_class_skips_and_expired_head_does_not_consume_opportunity(self):
        a,b,ap,bp,x,y,aa,bb,q,_=pair()
        q.enqueue([TxItem(best(1,1),5),TxItem(best(2,1)),TxItem(best(3,2))],4)
        lease=q.prepare_next(1,4)
        self.assertEqual(lease.record.packet.packet_id,2)
        self.assertEqual(q.snapshot(4).expired,1)
        self.assertEqual(q.qos_snapshot(4).next_cycle_index,2)
        t=complete(q,lease)
        lease=q.prepare_next(2,t)
        self.assertEqual(lease.record.packet.packet_id,3)
        t=complete(q,lease)
        q.enqueue([TxItem(best(4,4))],t)
        self.assertEqual(q.prepare_next(3,t).record.packet.packet_id,4)

    def test_encoder_failure_does_not_consume_credit(self):
        a,b,ap,bp,x,y,aa,bb,q,_=pair(plan=TddPlan(TddConfig(1,1,1)))
        q.enqueue([TxItem(best(1,4))],4)
        with self.assertRaisesRegex(ValueError,'cannot fit'): q.prepare_next(1,4)
        s=q.qos_snapshot(4)
        self.assertEqual(s.next_cycle_index,0)
        self.assertEqual(s.queue.queued_packets,1)
        self.assertEqual(sum(v.prepared for v in s.classes),0)

    def test_real_tdd_voice_video_ahead_of_file_and_reliable_recovery(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        t=4; seq=0; first=[]; dropped=False; recovered={}; intervals=[]
        data={4:b'file data'*10,1:b'voice'*5,2:b'video'*8}
        # File enters before voice and video, which must be serviced first.
        for stream in (4,1,2):
            sub=aa.submit(ServiceRequest(stream,stream,data[stream],D.RELIABLE if stream==4 else D.BEST_EFFORT,t),t)
            self.assertTrue(qa.enqueue_update(sub.update,t).accepted)
        qs={11:qa,22:qb}; arqs={11:aa,22:bb}; ports={11:ap,22:bp}; qualities={11:x,22:y}
        for _ in range(200):
            progress=False
            for addr,q in qs.items(): self.assertTrue(q.enqueue_update(arqs[addr].poll(t),t).accepted)
            for addr,q in qs.items():
                lease=q.prepare_next(seq,t)
                if lease is None: continue
                progress=True; seq+=1
                burst=lease.adaptive.burst; rr=burst.reservation
                self.assertTrue(q.eligible(lease.lease_id,rr.start_ns)); t=complete(q,lease)
                intervals.append((rr.start_ns,rr.end_ns)); p=burst.packet; dst=p.destination
                if addr==11 and p.kind==PacketKind.DATA:
                    first.append(p.stream_id)
                    if p.stream_id==4 and not dropped:
                        dropped=True; continue
                iq=WirelessChannel(snr_db=35,seed=916+seq).apply(burst.iq)
                got=ports[dst].receive(iq,.001,rr.start_ns,t)
                self.assertEqual(len(got.accepted),1)
                pkt=got.accepted[0].packet; self.assertEqual(pkt,p)
                if pkt.kind==PacketKind.DATA:
                    qualities[dst].observe_rx(ports[dst],got,iq,t)
                    result=arqs[dst].on_data(pkt,t)
                    if result.data.received.message is not None:
                        ind=result.data.received.message.indication
                        recovered[ind.stream_id]=ind.payload
                    self.assertTrue(qs[dst].enqueue([TxItem(v) for v in result.data.feedback],t).accepted)
                    report=qualities[dst].poll(t)
                    if report is not None: self.assertTrue(qs[dst].enqueue([TxItem(report)],t).accepted)
                elif is_quality_feedback(pkt):
                    self.assertEqual(qualities[dst].on_feedback(pkt,t),QualityDisposition.ACCEPTED)
                else:
                    self.assertTrue(qs[dst].enqueue_update(arqs[dst].on_feedback(pkt,t).update,t).accepted)
            if aa.snapshot(t).bitmap.window.arq.acknowledged_messages==1 and all(q.snapshot(t).occupied_packets==0 for q in qs.values()): break
            if not progress: t+=5_000_000
            self.assertLess(t,3_000_000_000)
        self.assertEqual(first[:3],[1,2,4]); self.assertTrue(dropped)
        self.assertEqual(recovered,data)
        self.assertEqual(aa.snapshot(t).bitmap.window.arq.acknowledged_messages,1)
        self.assertGreaterEqual(aa.snapshot(t).bitmap.window.arq.retransmissions_generated,1)
        self.assertTrue(all(l[1]<=r[0] for l,r in zip(intervals,intervals[1:])))
        self.assertGreater(stats(qb,t)[C.CONTROL].prepared,0)


if __name__=='__main__': unittest.main()
