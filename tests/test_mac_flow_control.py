import unittest
from dataclasses import replace

from adaptive_sdr.mac.architecture import DeliveryPolicy as D, ServiceRequest
from adaptive_sdr.mac.flow_control import (
    AdmissionWindow, CreditReport, CreditDisposition as CD, FlowConfig,
    FlowController, FlowDisposition as FD, CREDIT_PDU_BYTES, is_credit_feedback,
)
from adaptive_sdr.mac.packet import PacketKind
from adaptive_sdr.mac.transmission_queue import TxItem, TxQueueConfig
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from test_mac_qos import pair, complete, best, CONFIG

FAST = FlowConfig(initial_window=4, report_interval_ns=10,
                  max_report_age_ns=100, credit_settle_ns=5)


def setup(config=FAST, queue_config=None, qos=None):
    a,b,ap,bp,x,y,aa,bb,qa,qb=pair(queue_config,qos)
    return aa,bb,qa,qb,FlowController(qa,config),FlowController(qb,config),ap,bp


def report(flow, seq, time, messages=16, size=4096, rejects=0):
    return CreditReport(flow._sid,seq,time,messages,size,rejects).to_packet(22,11)


def req(i,t,payload=b'hello',policy=D.RELIABLE,stream=4):
    return ServiceRequest(i,stream,payload,policy,t)


class TestFlowControl(unittest.TestCase):
    def test_credit_wire_validation(self):
        r=CreditReport(bytes(range(16)),1,2,3,4,5)
        p=r.to_packet(22,11)
        self.assertEqual(p.wire_size,CREDIT_PDU_BYTES)
        self.assertTrue(is_credit_feedback(p))
        self.assertEqual(CreditReport.from_packet(p),r)
        for bad in (replace(p,packet_id=p.packet_id^1),replace(p,payload=p.payload[:-1]),
                    replace(p,payload=p.payload[:4]+b'\x02'+p.payload[5:]),
                    replace(p,kind=PacketKind.DATA)):
            with self.assertRaises(ValueError): CreditReport.from_packet(bad)

    def test_aimd(self):
        w=AdmissionWindow(1,4,6)
        for ack,loss,value in ((3,False,4),(1,False,5),(5,False,6),
                               (100,False,6),(100,True,3),(0,True,1),(0,True,1)):
            w.observe(ack,loss); self.assertEqual(w.value,value)
        self.assertEqual((w.increases,w.decreases,w.congestion_events),(2,2,3))

    def test_clean_capacity_reports_recover_best_effort_admission_window(self):
        _,_,_,_,x,_,_,_=setup()
        self.assertEqual(x.on_credit(report(x,1,4,rejects=1),4),CD.ACCEPTED)
        self.assertEqual(x.snapshot(4).congestion_window,2)
        for sequence in range(2,10):
            now=4+sequence*10
            self.assertEqual(
                x.on_credit(report(x,sequence,now,rejects=1),now),CD.ACCEPTED
            )
        self.assertGreater(x.snapshot(now).congestion_window,2)

    def test_no_credit_bootstrap_and_report_expiry(self):
        aa,bb,qa,qb,x,y,_,_=setup()
        self.assertEqual(x.submit(req(1,4),4).disposition,FD.NO_CREDIT)
        self.assertEqual(aa.snapshot(4).bitmap.window.arq.initial_packets_generated,0)
        item=y.poll_credit(4)
        self.assertEqual(item.expires_ns,104)
        self.assertEqual(x.on_credit(item.packet,5),CD.ACCEPTED)
        self.assertIsNone(y.poll_credit(13))
        self.assertEqual(x.on_credit(item.packet,13),CD.REPLAY)
        self.assertEqual(x.on_credit(y.poll_credit(14).packet,14),CD.ACCEPTED)
        self.assertTrue(x.snapshot(114).credit_fresh)
        self.assertEqual(x.submit(req(2,115),115).disposition,FD.NO_CREDIT)

    def test_credit_validation(self):
        _,_,_,_,x,_,_,_=setup()
        self.assertEqual(x.on_credit(report(x,1,5),4),CD.INVALID)
        self.assertEqual(x.on_credit(report(x,1,4),105),CD.STALE)
        self.assertEqual(x.on_credit(report(x,2,105,rejects=1),105),CD.ACCEPTED)
        self.assertEqual(x.on_credit(report(x,3,106,rejects=0),106),CD.INVALID)
        self.assertEqual(x.on_credit(report(x,2,107,rejects=1),107),CD.REPLAY)
        wrong=CreditReport(b'a'*16,3,108,4,100,1).to_packet(22,11)
        self.assertEqual(x.on_credit(wrong,108),CD.INVALID)
        wrong=CreditReport(x._sid,3,109,4,100,1).to_packet(33,11)
        self.assertEqual(x.on_credit(wrong,109),CD.INVALID)
        self.assertEqual(x.snapshot(109).congestion_window,2)

    def test_reliable_debt_waits_for_later_credit(self):
        aa,bb,qa,qb,x,y,_,_=setup()
        self.assertEqual(x.on_credit(report(x,1,4,messages=1,size=10),4),CD.ACCEPTED)
        sub=x.submit(req(1,4),4)
        self.assertEqual(sub.disposition,FD.ACCEPTED)
        self.assertEqual(x.snapshot(4).usable_messages,0)
        self.assertEqual(x.submit(req(2,5),5).disposition,FD.PEER_LIMIT)
        self.assertEqual(x.on_credit(report(x,2,6,messages=1,size=10),6),CD.ACCEPTED)
        self.assertEqual(x.submit(req(3,6),6).disposition,FD.PEER_LIMIT)
        result=bb.on_data(sub.submission.update.new_packets[0],7)
        self.assertTrue(result.data.feedback)
        for p in result.data.feedback:
            qa.enqueue_update(aa.on_feedback(p,8).update,8)
        s=x.snapshot(8)
        self.assertEqual(s.live_fragments,0)
        self.assertEqual(s.ledger_messages,1)
        self.assertEqual(x.on_credit(report(x,3,13,messages=1,size=10),13),CD.ACCEPTED)
        self.assertEqual(x.snapshot(13).usable_messages,0)
        self.assertEqual(x.on_credit(report(x,4,14,messages=1,size=10),14),CD.ACCEPTED)
        self.assertEqual(x.snapshot(14).ledger_messages,0)
        self.assertTrue(x.submit(req(4,14),14).accepted)

    def test_receiver_partial_capacity(self):
        aa,bb,qa,qb,x,y,_,_=setup()
        size=aa.fragment_payload_bytes+1
        sub=aa.submit(req(1,4,b'a'*size),4)
        base=CreditReport.from_packet(y.poll_credit(4).packet)
        bb.on_data(sub.update.new_packets[0],5)
        mid=CreditReport.from_packet(y.poll_credit(14).packet)
        self.assertEqual(mid.free_messages,base.free_messages-1)
        self.assertEqual(mid.free_bytes,base.free_bytes-size)
        bb.on_data(sub.update.new_packets[1],15)
        final=CreditReport.from_packet(y.poll_credit(24).packet)
        self.assertEqual((final.free_messages,final.free_bytes),(base.free_messages,base.free_bytes))

    def test_queue_reserves_and_no_generation(self):
        qos=replace(CONFIG,control_reserved_packets=1,realtime_reserved_packets=1,
                    control_reserved_bytes=100,realtime_reserved_bytes=100)
        aa,bb,qa,qb,x,y,_,_=setup(queue_config=TxQueueConfig(4,1024),qos=qos)
        self.assertTrue(qa.enqueue([TxItem(best(i,4)) for i in (1,2)],4).accepted)
        x.on_credit(report(x,1,4),4)
        self.assertEqual(x.submit(req(1,4),4).disposition,FD.LOCAL_LIMIT)
        self.assertEqual(aa.snapshot(4).bitmap.window.arq.initial_packets_generated,0)
        self.assertTrue(x.submit(req(2,4,stream=1),4).accepted)

    def test_retry_reduces_window_once(self):
        aa,bb,qa,qb,x,y,_,_=setup()
        x.on_credit(report(x,1,4),4)
        x.submit(req(1,4),4)
        pending=aa.snapshot(4).bitmap.window.arq.pending_packets[0]
        t=pending.next_deadline_ns
        update=aa.poll(t)
        self.assertTrue(update.retransmissions)
        self.assertTrue(qa.enqueue_update(update,t).accepted)
        self.assertEqual(x.snapshot(t).congestion_window,2)
        self.assertEqual(x.snapshot(t).congestion_window,2)

    def test_batch_limits(self):
        aa,bb,qa,qb,x,y,_,_=setup()
        x.on_credit(report(x,1,4,size=100000),4)
        cap=aa.fragment_payload_bytes
        self.assertEqual(x.submit(req(1,4,b'a'*(9*cap)),4).disposition,FD.TOO_LARGE)
        self.assertEqual(x.submit(req(2,4,b'a'*(5*cap)),4).disposition,FD.WINDOW_LIMIT)
        self.assertEqual(aa.snapshot(4).bitmap.window.arq.initial_packets_generated,0)
        self.assertTrue(x.submit(req(3,4,b'a'*(4*cap)),4).accepted)
        self.assertEqual(x.submit(req(4,4),4).disposition,FD.WINDOW_LIMIT)

    def test_best_effort_active_debt_and_failed_transport(self):
        aa,bb,qa,qb,x,y,_,_=setup(config=FlowConfig(initial_window=4))
        x.on_credit(report(x,1,4,messages=1),4)
        self.assertTrue(x.submit(req(1,4,policy=D.BEST_EFFORT),4).accepted)
        lease=qa.prepare_next(1,4)
        self.assertEqual(x.snapshot(4).live_fragments,1)
        t=complete(qa,lease,success=False)
        s=x.snapshot(t)
        self.assertEqual(s.congestion_window,2)
        self.assertEqual((s.live_fragments,s.ledger_messages),(0,1))
        later=t+x.config.credit_settle_ns+1
        self.assertEqual(x.on_credit(report(x,2,later,messages=1),later),CD.ACCEPTED)
        self.assertEqual(x.snapshot(later).usable_messages,1)

    def test_session_reset_releases_flow_state(self):
        aa,bb,qa,qb,x,y,_,_=setup()
        r=report(x,1,4)
        x.on_credit(r,4)
        self.assertTrue(x.submit(req(1,4),4).accepted)
        x._connection.reset(5)
        self.assertFalse(x.snapshot(5).active)
        self.assertEqual(x.snapshot(5).ledger_messages,0)
        self.assertEqual(x.on_credit(r,5),CD.CLOSED)
        self.assertEqual(x.submit(req(2,5),5).disposition,FD.CLOSED)
        self.assertIsNone(x.poll_credit(5))

    def test_bidirectional_credit_tdd_and_retransmission(self):
        aa,bb,qa,qb,x,y,ap,bp=setup(config=FlowConfig())
        flows={11:x,22:y}; queues={11:qa,22:qb}
        arqs={11:aa,22:bb}; ports={11:ap,22:bp}
        payloads={11:b'left'*100,22:b'right'*100}
        submitted=set(); received={}; intervals=[]; dropped=False; t=4; seq=0
        for step in range(500):
            progress=False
            for addr,flow in flows.items():
                q=queues[addr]
                self.assertTrue(q.enqueue_update(arqs[addr].poll(t),t).accepted)
                item=flow.poll_credit(t)
                if item is not None: self.assertTrue(q.enqueue([item],t).accepted)
                if addr not in submitted:
                    sub=flow.submit(req(addr,t,payloads[addr]),t)
                    if sub.accepted: submitted.add(addr)
            for addr,q in queues.items():
                lease=q.prepare_next(seq,t)
                if lease is None: continue
                seq+=1; progress=True
                burst=lease.adaptive.burst; rr=burst.reservation; p=burst.packet
                self.assertTrue(q.eligible(lease.lease_id,rr.start_ns))
                t=complete(q,lease)
                intervals.append((rr.start_ns,rr.end_ns))
                if addr==11 and p.kind==PacketKind.DATA and not dropped:
                    dropped=True; continue
                dst=p.destination
                got=ports[dst].receive(WirelessChannel(snr_db=35,seed=917+seq).apply(burst.iq),
                                       .001,rr.start_ns,t)
                self.assertEqual(len(got.accepted),1)
                pkt=got.accepted[0].packet; self.assertEqual(pkt,p)
                if is_credit_feedback(pkt):
                    self.assertEqual(flows[dst].on_credit(pkt,t),CD.ACCEPTED)
                elif pkt.kind==PacketKind.DATA:
                    result=arqs[dst].on_data(pkt,t)
                    if result.data.received.message is not None:
                        received[addr]=result.data.received.message.indication.payload
                    self.assertTrue(queues[dst].enqueue([TxItem(v) for v in result.data.feedback],t).accepted)
                else:
                    self.assertTrue(queues[dst].enqueue_update(arqs[dst].on_feedback(pkt,t).update,t).accepted)
            if received==payloads and all(a.snapshot(t).bitmap.window.arq.acknowledged_messages==1 for a in arqs.values()): break
            if not progress: t+=5_000_000
            self.assertLess(t,3_000_000_000)
        self.assertTrue(dropped)
        self.assertEqual(received,payloads)
        self.assertEqual(submitted,{11,22})
        self.assertGreaterEqual(aa.snapshot(t).bitmap.window.arq.retransmissions_generated,1)
        self.assertTrue(all(l[1]<=r[0] for l,r in zip(intervals,intervals[1:])))


if __name__=='__main__': unittest.main()
