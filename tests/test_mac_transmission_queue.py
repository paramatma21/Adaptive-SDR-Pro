import unittest
from dataclasses import replace
from pathlib import Path

from adaptive_sdr.intelligence.compact_acm import CompactModel,ROBUST
from adaptive_sdr.mac.adaptive_profile import AdaptiveProfileTransmitter
from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.architecture import DeliveryPolicy,MacLimits,PhyTxResult,ServiceRequest
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig
from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint,ChannelQualityReport,QualityMeasurement,QualityDisposition,is_quality_feedback
from adaptive_sdr.mac.connection import ConnectionEndpoint,ConnectionRole as Role
from adaptive_sdr.mac.packet import MacPacket,PacketKind
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig
from adaptive_sdr.mac.tdd import TddPlan,TddConfig,TddScheduledPort
from adaptive_sdr.mac.transmission_queue import TransmissionQueue,TxQueueConfig,TxItem,QueueAdmission as A
from adaptive_sdr.phy.advanced_channel import WirelessChannel

MODEL=CompactModel.load(Path(__file__).resolve().parents[1]/'configs'/'phase9_compact_acm_model.json')


def best(pid,payload=b'voice',src=11,dst=22,kind=PacketKind.DATA):
    return MacPacket(src,dst,pid,1 if kind==PacketKind.DATA else 0,kind,DeliveryPolicy.BEST_EFFORT,payload)


def pair(config=None,mtu=128,plan=None):
    a=ConnectionEndpoint(11,22,Role.INITIATOR,MacLimits(max_pdu_bytes=mtu),nonce_factory=lambda:101)
    b=ConnectionEndpoint(22,11,Role.RESPONDER,a.limits,nonce_factory=lambda:202)
    a.on_packet(b.on_packet(a.on_packet(b.on_packet(a.start(0),1),2),3),4)
    plan=plan if plan is not None else TddPlan()
    ap=TddScheduledPort(plan,Role.INITIATOR,11,22,a.limits)
    bp=TddScheduledPort(plan,Role.RESPONDER,22,11,b.limits)
    x,y=ChannelFeedbackEndpoint(a),ChannelFeedbackEndpoint(b)
    arq_a=AdaptiveTimeoutEndpoint(a,bitmap_config=BitmapAckConfig(64,1,5_000_000),window_config=SlidingWindowConfig(2))
    arq_b=AdaptiveTimeoutEndpoint(b,bitmap_config=BitmapAckConfig(64,1,5_000_000),window_config=SlidingWindowConfig(2))
    qa=TransmissionQueue(AdaptiveProfileTransmitter(x,ap,MODEL),arq_a,config)
    qb=TransmissionQueue(AdaptiveProfileTransmitter(y,bp,MODEL),arq_b,config)
    return a,b,ap,bp,x,y,arq_a,arq_b,qa,qb


def submit(arq,t=4,payload=b'hello',request_id=1):
    return arq.submit(ServiceRequest(request_id,1,payload,DeliveryPolicy.RELIABLE,t),t)


def complete(q,lease,success=True):
    r=lease.adaptive.burst.reservation
    q.complete(lease.lease_id,PhyTxResult(lease.adaptive.burst.phy_sequence,success,r.end_ns,'' if success else 'simulated local failure'))
    return r.end_ns


class TestTransmissionQueue(unittest.TestCase):
    def test_config_binding_and_empty(self):
        for args in ((0,5),(1,0),(True,2),(65537,1)):
            with self.assertRaises(ValueError): TxQueueConfig(*args)
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        with self.assertRaises(ValueError): TransmissionQueue(qa.transmitter,bb)
        s=qa.snapshot(4)
        self.assertTrue(s.active_session)
        self.assertEqual((s.free_packets,s.free_bytes),(256,512*1024))
        self.assertIsNone(qa.prepare_next(1,4))
        with self.assertRaises(ValueError): qa.snapshot(3)

    def test_atomic_packet_and_byte_backpressure(self):
        p1,p2,p3=best(1),best(2),best(3)
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair(TxQueueConfig(2,p1.wire_size*2))
        self.assertTrue(qa.enqueue([TxItem(p1)],4).accepted)
        # Would fit first new record, but not both: entire batch is rejected.
        r=qa.enqueue([TxItem(p2),TxItem(p3)],4)
        self.assertEqual((r.disposition,r.rejected),(A.BACKPRESSURE,2))
        self.assertEqual(qa.snapshot(4).queued_packets,1)
        self.assertEqual(qa.enqueue([TxItem(p1),TxItem(p2)],4).coalesced,1)
        self.assertEqual(qa.snapshot(4).occupied_bytes,p1.wire_size*2)
        self.assertEqual(qa.snapshot(4).high_water_packets,2)
        lease=qa.prepare_next(1,4)
        self.assertEqual(lease.record.packet,p1)
        self.assertEqual(qa.snapshot(4).free_packets,0) # lease still owns capacity
        self.assertEqual(qa.enqueue([TxItem(p3)],4).disposition,A.BACKPRESSURE)
        t=complete(qa,lease)
        self.assertTrue(qa.enqueue([TxItem(p3)],t).accepted)
        self.assertEqual(qa.prepare_next(2,t).record.packet,p2)
        _,_,_,_,_,_,_,_,q,_=pair(TxQueueConfig(5,p1.wire_size*2-1))
        self.assertEqual(q.enqueue([TxItem(p1),TxItem(p2)],4).disposition,A.BACKPRESSURE)
        self.assertEqual(q.snapshot(4).occupied_bytes,0)

    def test_single_lease_fifo_complete_and_no_false_ack(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        sub=submit(aa)
        pkt,=sub.update.outbound
        self.assertTrue(qa.enqueue_update(sub.update,4).accepted)
        lease=qa.prepare_next(9,4)
        self.assertIsNone(qa.prepare_next(10,4))
        self.assertEqual(qa.snapshot(4).active.record.packet,pkt)
        r=lease.adaptive.burst.reservation
        self.assertTrue(qa.eligible(lease.lease_id,r.start_ns))
        with self.assertRaises(ValueError): qa.complete(999,PhyTxResult(9,True,r.end_ns))
        with self.assertRaises(ValueError): qa.complete(lease.lease_id,PhyTxResult(8,True,r.end_ns))
        with self.assertRaises(ValueError): qa.complete(lease.lease_id,PhyTxResult(9,True,r.end_ns-1))
        t=complete(qa,lease)
        s=qa.snapshot(t)
        self.assertEqual(s.transport_successes,1)
        self.assertEqual(s.occupied_packets,0)
        self.assertEqual(len(aa.snapshot(t).bitmap.window.arq.pending_packets),1)
        self.assertEqual(qa.enqueue_update(sub.update,t).suppressed,1)
        with self.assertRaises(ValueError): qa.complete(lease.lease_id,PhyTxResult(9,True,t))

    def test_retry_coalescing_generation_and_local_failure(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        sub=submit(aa); pkt,=sub.update.outbound
        qa.enqueue_update(sub.update,4)
        deadline=aa.snapshot(4).bitmap.window.arq.pending_packets[0].next_deadline_ns
        retry=aa.poll(deadline)
        self.assertEqual(retry.retransmissions,(pkt,))
        self.assertEqual(qa.enqueue_update(retry,deadline).coalesced,1)
        lease=qa.prepare_next(1,deadline)
        self.assertEqual(lease.record.attempt,2)
        self.assertEqual(lease.record.admitted_ns,4)
        self.assertEqual(lease.adaptive.decision.reason,'retry_robust')
        self.assertEqual(lease.adaptive.burst.packet,pkt)
        self.assertEqual(qa.enqueue_update(retry,deadline).suppressed,1)
        t=complete(qa,lease,False)
        self.assertEqual(qa.snapshot(t).transport_failures,1)
        self.assertEqual(qa.snapshot(t).queued_packets,0)
        self.assertEqual(len(aa.snapshot(t).bitmap.window.arq.pending_packets),1)
        self.assertEqual(qa.enqueue_update(retry,t).suppressed,1)
        deadline=aa.snapshot(t).bitmap.window.arq.pending_packets[0].next_deadline_ns
        newer=aa.poll(deadline)
        self.assertTrue(qa.enqueue_update(newer,deadline).accepted)
        self.assertEqual(qa.prepare_next(2,deadline).record.attempt,3)

    def test_arq_ack_cancel_and_closed_pruning(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        sub=submit(aa);pkt,=sub.update.outbound
        qa.enqueue_update(sub.update,4)
        ack,=bb.on_data(pkt,5).data.feedback
        aa.on_feedback(ack,6)
        self.assertEqual(qa.snapshot(6).pruned,1)
        self.assertEqual(qa.enqueue_update(sub.update,6).suppressed,1)
        sub=submit(aa,7,request_id=2)
        qa.enqueue_update(sub.update,7)
        lease=qa.prepare_next(2,7)
        start=lease.adaptive.burst.reservation.start_ns
        aa.cancel(sub.message_id,7)
        self.assertFalse(qa.eligible(lease.lease_id,start))
        qa.complete(lease.lease_id,PhyTxResult(2,False,start,'cancelled before TX'))
        self.assertTrue(qa.enqueue([TxItem(best(99))],start).accepted)
        a.reset(start)
        s=qa.snapshot(start)
        self.assertFalse(s.active_session)
        self.assertEqual(s.occupied_packets,0)
        self.assertEqual(qa.enqueue([TxItem(best(98))],start).disposition,A.CLOSED)

    def test_expiry_and_explicit_discard(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        p=best(1)
        self.assertEqual(qa.enqueue([TxItem(p,3)],4).suppressed,1)
        qa.enqueue([TxItem(p,5),TxItem(best(2)),TxItem(best(3))],4)
        self.assertTrue(qa.discard_best_effort(3,4))
        self.assertFalse(qa.discard_best_effort(3,4))
        lease=qa.prepare_next(1,4)
        self.assertEqual(lease.record.packet.packet_id,2)
        self.assertEqual(qa.snapshot(4).expired,1)
        self.assertEqual(qa.snapshot(4).discarded,1)
        self.assertEqual(ap.scheduler.snapshot(4).reservations,1)
        t=complete(qa,lease)
        sub=submit(aa,t,request_id=2)
        qa.enqueue_update(sub.update,t)
        with self.assertRaises(ValueError): qa.discard_best_effort(sub.update.outbound[0].packet_id,t)
        with self.assertRaises(ValueError): TxItem(sub.update.outbound[0],t+1)

    def test_quality_feedback_auto_expiry(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        report=ChannelQualityReport(bytes.fromhex(a.session.session_id),1,4,3,1,QualityMeasurement(1800,-1800,0))
        p=report.to_packet(11,22)
        qa.enqueue([TxItem(p)],4)
        # Long reservations would schedule the report after its measurement TTL.
        for _ in range(4): ap.scheduler.reserve(40000,4e6,4)
        before=ap.scheduler.snapshot(4).reservations
        self.assertIsNone(qa.prepare_next(1,4))
        self.assertEqual(qa.snapshot(4).expired,1)
        self.assertEqual(ap.scheduler.snapshot(4).reservations,before)
        with self.assertRaises(ValueError): qa.enqueue([TxItem(replace(report,session_id=b'z'*16).to_packet(11,22))],4)

    def test_rejected_update_can_be_retried_without_regenerating(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair(TxQueueConfig(1,128))
        qa.enqueue([TxItem(best(1))],4)
        sub=submit(aa)
        self.assertEqual(qa.enqueue_update(sub.update,4).disposition,A.BACKPRESSURE)
        self.assertEqual(len(aa.snapshot(4).bitmap.window.arq.pending_packets),1)
        lease=qa.prepare_next(1,4); t=complete(qa,lease)
        self.assertTrue(qa.enqueue_update(sub.update,t).accepted)
        lease=qa.prepare_next(2,t)
        self.assertEqual(lease.record.packet,sub.update.outbound[0])
        self.assertEqual(lease.record.attempt,1)

    def test_invalid_identity_and_batch_no_partial_admission(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        p=best(1)
        with self.assertRaises(ValueError): qa.enqueue([TxItem(p),TxItem(best(2,dst=33))],4)
        self.assertEqual(qa.snapshot(4).queued_packets,0)
        qa.enqueue([TxItem(p)],4)
        with self.assertRaises(ValueError): qa.enqueue([TxItem(best(1,b'conflict'))],4)
        reliable=replace(p,policy=DeliveryPolicy.RELIABLE)
        with self.assertRaises(ValueError): qa.enqueue([TxItem(reliable)],4)
        self.assertEqual(qa.snapshot(4).queued_packets,1)

    def test_new_retry_while_lease_active_uses_one_new_entry(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair(TxQueueConfig(2,256))
        sub=submit(aa); qa.enqueue_update(sub.update,4)
        lease=qa.prepare_next(1,4)
        r=lease.adaptive.burst.reservation
        self.assertTrue(qa.eligible(lease.lease_id,r.start_ns))
        deadline=aa.snapshot(4).bitmap.window.arq.pending_packets[0].next_deadline_ns
        retry=aa.poll(deadline)
        self.assertEqual(qa.enqueue_update(retry,deadline).added,1)
        self.assertEqual(qa.enqueue_update(retry,deadline).coalesced,1)
        self.assertEqual(qa.snapshot(deadline).occupied_packets,2)
        # Delayed transport completion; the retry is separate and remains queued.
        qa.complete(lease.lease_id,PhyTxResult(1,True,deadline))
        next_lease=qa.prepare_next(2,deadline)
        self.assertEqual(next_lease.record.attempt,2)
        self.assertEqual(next_lease.record.packet,lease.record.packet)

    def test_active_lease_survives_session_close_until_local_result(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        qa.enqueue([TxItem(best(1)),TxItem(best(2))],4)
        lease=qa.prepare_next(1,4)
        a.reset(4)
        s=qa.snapshot(4)
        self.assertFalse(s.active_session)
        self.assertEqual(s.queued_packets,0)
        self.assertEqual(s.occupied_packets,1)
        self.assertFalse(qa.eligible(lease.lease_id,lease.adaptive.burst.reservation.start_ns))
        qa.complete(lease.lease_id,PhyTxResult(1,False,4,'session closed'))
        self.assertEqual(qa.snapshot(4).occupied_packets,0)

    def test_impossible_slot_keeps_head_and_duplicate_deadline_not_extended(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair(plan=TddPlan(TddConfig(1,1,1)))
        qa.enqueue([TxItem(best(1))],4)
        with self.assertRaisesRegex(ValueError,'cannot fit'): qa.prepare_next(1,4)
        self.assertEqual(qa.snapshot(4).queued_packets,1)
        self.assertEqual(ap.scheduler.snapshot(4).reservations,0)
        _,_,_,_,_,_,_,_,q,_=pair()
        p=best(4)
        q.enqueue([TxItem(p,10)],4)
        self.assertEqual(q.enqueue([TxItem(p,20)],4).coalesced,1)
        self.assertEqual(q.snapshot(11).expired,1)

    def test_actual_bidirectional_tdd_arq_queue_and_loss(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair(TxQueueConfig(16,2048))
        qs={11:qa,22:qb}; arqs={11:aa,22:bb}; ports={11:ap,22:bp}; quality={11:x,22:y}
        payloads={11:bytes(range(120)),22:b'live voice'*11}
        t=4; seq=0; dropped=False; delivered={}; intervals=[]
        for addr,m in arqs.items():
            self.assertTrue(qs[addr].enqueue_update(submit(m,t,payloads[addr],addr).update,t).accepted)
        for _ in range(400):
            progress=False
            for addr,q in qs.items():
                self.assertTrue(q.enqueue_update(arqs[addr].poll(t),t).accepted)
            for addr,q in qs.items():
                lease=q.prepare_next(seq,t)
                if lease is None: continue
                progress=True; seq+=1
                burst=lease.adaptive.burst; r=burst.reservation
                self.assertTrue(q.eligible(lease.lease_id,r.start_ns))
                t=complete(q,lease)
                intervals.append((r.start_ns,r.end_ns))
                p=burst.packet; dst=p.destination
                if addr==11 and p.kind==PacketKind.DATA and not dropped:
                    dropped=True; continue # locally sent, peer did not receive
                iq=WirelessChannel(snr_db=35,seed=914+seq).apply(burst.iq)
                got=ports[dst].receive(iq,.001,r.start_ns,t)
                self.assertEqual(len(got.accepted),1)
                pkt=got.accepted[0].packet
                self.assertEqual(pkt,p)
                if pkt.kind==PacketKind.DATA:
                    quality[dst].observe_rx(ports[dst],got,iq,t)
                    result=arqs[dst].on_data(pkt,t)
                    if result.data.received.message is not None:
                        delivered[dst]=result.data.received.message.indication.payload
                    self.assertTrue(qs[dst].enqueue([TxItem(v) for v in result.data.feedback],t).accepted)
                    report=quality[dst].poll(t)
                    if report is not None:
                        self.assertTrue(qs[dst].enqueue([TxItem(report)],t).accepted)
                elif is_quality_feedback(pkt):
                    self.assertEqual(quality[dst].on_feedback(pkt,t),QualityDisposition.ACCEPTED)
                else:
                    update=arqs[dst].on_feedback(pkt,t).update
                    self.assertTrue(qs[dst].enqueue_update(update,t).accepted)
            if (all(m.snapshot(t).bitmap.window.arq.acknowledged_messages==1 for m in arqs.values())
                    and all(q.snapshot(t).occupied_packets==0 for q in qs.values())):
                break
            if not progress: t+=5_000_000
            self.assertLess(t,3_000_000_000)
        self.assertTrue(dropped)
        self.assertEqual(delivered,{22:payloads[11],11:payloads[22]})
        self.assertGreaterEqual(aa.snapshot(t).bitmap.window.arq.retransmissions_generated,1)
        self.assertTrue(all(m.snapshot(t).bitmap.window.arq.acknowledged_messages==1 for m in arqs.values()))
        self.assertTrue(all(q.snapshot(t).occupied_packets==0 for q in qs.values()))
        self.assertTrue(all(l[1]<=r[0] for l,r in zip(intervals,intervals[1:])))
        self.assertGreater(x.snapshot(t).accepted+y.snapshot(t).accepted,0)


if __name__=='__main__': unittest.main()
