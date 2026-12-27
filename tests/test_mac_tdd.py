import heapq
import random
import unittest

from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole as Role, ConnectionState
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.sequencing import SequencedFragment
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig
from adaptive_sdr.mac.tdd import (
    TddConfig, TddPlan, TddPhase as P, TddDirection as D, TddScheduler,
    TddScheduledPort, sample_airtime_ns)
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def packet(src=11,dst=22,pid=1,payload=b"test"):
    return MacPacket(src,dst,pid,1,PacketKind.DATA,DeliveryPolicy.BEST_EFFORT,payload)


class TestTdd(unittest.TestCase):
    def test_exact_phase_boundaries_asymmetric_slots_and_epoch(self):
        plan=TddPlan(TddConfig(10,20,3,100))
        self.assertEqual(plan.config.period_ns,36)
        cases=((99,P.BEFORE_EPOCH,0,100),(100,P.INITIATOR_TX,100,110),
               (109,P.INITIATOR_TX,100,110),(110,P.GUARD_TO_RESPONDER,110,113),
               (112,P.GUARD_TO_RESPONDER,110,113),(113,P.RESPONDER_TX,113,133),
               (132,P.RESPONDER_TX,113,133),(133,P.GUARD_TO_INITIATOR,133,136),
               (135,P.GUARD_TO_INITIATOR,133,136),(136,P.INITIATOR_TX,136,146))
        for now,phase,start,end in cases:
            with self.subTest(now=now):
                slot=plan.slot_at(now)
                self.assertEqual((slot.phase,slot.start_ns,slot.end_ns),(phase,start,end))
        self.assertEqual(plan.slot_at(136).frame_index,1)

    def test_complementary_directions_and_half_open_fit(self):
        plan=TddPlan(TddConfig(10,20,3,100))
        for t in range(95,250):
            a=plan.direction_at(Role.INITIATOR,t)
            b=plan.direction_at(Role.RESPONDER,t)
            self.assertIn((a,b),((D.IDLE,D.IDLE),(D.TX,D.RX),(D.RX,D.TX),(D.GUARD,D.GUARD)))
        self.assertTrue(plan.contains_tx(Role.INITIATOR,100,110))
        self.assertFalse(plan.contains_tx(Role.INITIATOR,100,111))
        self.assertFalse(plan.contains_tx(Role.INITIATOR,110,111))
        self.assertTrue(plan.contains_rx(Role.RESPONDER,100,110))
        self.assertFalse(plan.contains_rx(Role.INITIATOR,100,110))
        self.assertTrue(plan.contains_tx(Role.RESPONDER,113,133))
        self.assertFalse(plan.contains_tx(Role.RESPONDER,112,113))

    def test_next_tx_slot_current_or_future(self):
        p=TddPlan(TddConfig(10,20,3,100))
        for role,t,start in ((Role.INITIATOR,0,100),(Role.INITIATOR,105,100),
                             (Role.INITIATOR,110,136),(Role.INITIATOR,120,136),
                             (Role.RESPONDER,0,113),(Role.RESPONDER,100,113),
                             (Role.RESPONDER,113,113),(Role.RESPONDER,132,113),
                             (Role.RESPONDER,133,149)):
            self.assertEqual(p.next_tx_slot(role,t).start_ns,start)

    def test_sample_airtime_exact_and_ceiling(self):
        self.assertEqual(sample_airtime_ns(40000,4e6),10_000_000)
        self.assertEqual(sample_airtime_ns(1,4e6),250)
        self.assertEqual(sample_airtime_ns(1,3e6),334)
        self.assertEqual(sample_airtime_ns(3,3e6),1000)
        self.assertEqual(sample_airtime_ns(1,2_000_000_000.0),1)
        for count,rate in ((0,4e6),(True,4e6),(1,0),(1,float("nan")),
                           (1,float("inf")),(1,True),(1,-1)):
            with self.assertRaises(ValueError):
                sample_airtime_ns(count,rate)

    def test_serial_reservation_exact_fit_and_defer(self):
        plan=TddPlan(TddConfig(10,20,3,100))
        a=TddScheduler(plan,Role.INITIATOR)
        b=TddScheduler(plan,Role.RESPONDER)
        x=a.reserve(6,1e9,90)
        y=a.reserve(4,1e9,90)
        z=a.reserve(1,1e9,90)
        self.assertEqual((x.start_ns,x.end_ns),(100,106))
        self.assertTrue(x.fits_actual_start(100))
        self.assertFalse(x.fits_actual_start(99))
        self.assertFalse(x.fits_actual_start(101))
        self.assertEqual((y.start_ns,y.end_ns),(106,110))
        self.assertEqual((z.start_ns,z.end_ns),(136,137))
        r=b.reserve(20,1e9,90)
        self.assertEqual((r.start_ns,r.end_ns),(113,133))
        self.assertTrue(all(plan.contains_tx(v.role,v.start_ns,v.end_ns) for v in (x,y,z,r)))
        s=a.snapshot(90)
        self.assertEqual((s.reservations,s.reserved_airtime_ns,s.deferred_reservations),(3,11,3))
        self.assertEqual(s.total_wait_ns,10+16+46)
        self.assertEqual(s.next_available_ns,137)

    def test_late_start_does_not_cross_guard_and_oversize_is_rejected(self):
        p=TddPlan(TddConfig(10,20,3))
        a=TddScheduler(p,Role.INITIATOR)
        self.assertEqual(a.reserve(2,1e9,9).start_ns,36)
        with self.assertRaisesRegex(ValueError,"exceeds"):
            a.reserve(11,1e9,10)
        self.assertEqual(a.snapshot(10).oversized_bursts,1)
        self.assertEqual(a.snapshot(10).reservations,1)
        self.assertEqual(a.reserve(8,1e9,10).start_ns,38)
        with self.assertRaisesRegex(ValueError,"backwards"):
            a.snapshot(9)

    def test_randomized_nonoverlap_and_guard_invariants(self):
        p=TddPlan(TddConfig(17,29,5,7))
        sched={r:TddScheduler(p,r) for r in Role}
        rng=random.Random(732)
        intervals=[]
        now=0
        for _ in range(500):
            now+=rng.randrange(8)
            role=rng.choice(list(Role))
            count=rng.randint(1,17 if role==Role.INITIATOR else 29)
            burst=sched[role].reserve(count,1e9,now)
            self.assertGreaterEqual(burst.start_ns,now)
            self.assertTrue(p.contains_tx(role,burst.start_ns,burst.end_ns))
            self.assertTrue(p.contains_rx(Role.RESPONDER if role==Role.INITIATOR else
                                          Role.INITIATOR,burst.start_ns,burst.end_ns))
            intervals.append((burst.start_ns,burst.end_ns,role))
        intervals.sort(key=lambda v:v[0])
        for left,right in zip(intervals,intervals[1:]):
            self.assertLessEqual(left[1],right[0])

    def test_invalid_config_role_and_interval(self):
        for args in ((0,10,1,0),(10,0,1,0),(10,10,0,0),
                     (10,10,1,-1),(True,10,1,0)):
            with self.assertRaises(ValueError):
                TddConfig(*args)
        p=TddPlan()
        with self.assertRaises(ValueError):
            TddScheduler(p,"initiator")
        with self.assertRaises(ValueError):
            p.slot_at(-1)
        with self.assertRaises(ValueError):
            p.contains_tx(Role.INITIATOR,2,2)

    def test_real_ofdm_frame_airtime_and_bidirectional_scheduled_receive(self):
        p=TddPlan()
        a=TddScheduledPort(p,Role.INITIATOR,11,22)
        b=TddScheduledPort(p,Role.RESPONDER,22,11)
        start=0
        for sender,receiver,pkt in ((a,b,packet()),(b,a,packet(22,11,2,b"return"))):
            tx=sender.prepare(pkt,0,"QPSK","repetition",start)
            r=tx.reservation
            self.assertEqual(r.sample_count,tx.iq.size)
            self.assertEqual(r.airtime_ns,sample_airtime_ns(tx.iq.size,4e6))
            self.assertTrue(p.contains_tx(sender.scheduler.role,r.start_ns,r.end_ns))
            self.assertFalse(tx.iq.flags.writeable)
            iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=555).apply(tx.iq)
            rx=receiver.receive(iq,.001,r.start_ns,r.end_ns)
            self.assertEqual(len(rx.accepted),1)
            self.assertEqual(rx.accepted[0].packet,pkt)
            start=r.end_ns
        self.assertEqual(b.scheduler.snapshot(start).reservations,1)

    def test_receive_direction_guard_crossing_and_wrong_peer(self):
        p=TddPlan()
        a=TddScheduledPort(p,Role.INITIATOR,11,22)
        b=TddScheduledPort(p,Role.RESPONDER,22,11)
        tx=a.prepare(packet(),0,"QPSK","repetition",0)
        r=tx.reservation
        with self.assertRaisesRegex(ValueError,"outside"):
            a.receive(tx.iq,.001,r.start_ns,r.end_ns) # own TX interval
        with self.assertRaisesRegex(ValueError,"outside"):
            b.receive(tx.iq,.001,10_000_000,10_000_000+r.airtime_ns) # guard
        with self.assertRaisesRegex(ValueError,"outside"):
            b.receive(tx.iq,.001,9_999_999,9_999_999+r.airtime_ns) # crossing
        with self.assertRaisesRegex(ValueError,"precedes"):
            b.receive(tx.iq,.001,r.start_ns,r.end_ns-1)
        with self.assertRaisesRegex(ValueError,"configured peer"):
            a.prepare(packet(11,33),1,"QPSK","repetition",0)
        # A correctly encoded but unexpected peer cannot be delivered.
        c=TddScheduledPort(p,Role.INITIATOR,33,22)
        foreign=c.prepare(packet(33,22),0,"QPSK","repetition",0)
        rr=foreign.reservation
        rx=b.receive(foreign.iq,.001,rr.start_ns,rr.end_ns)
        self.assertEqual(rx.accepted,())
        self.assertEqual(rx.rejected_peer,1)
        with self.assertRaisesRegex(ValueError,"overlaps"):
            b.receive(foreign.iq,.001,rr.start_ns,rr.end_ns)
        with self.assertRaisesRegex(ValueError,"backwards"):
            b.receive(tx.iq,.001,0,0) 

    def test_too_large_real_frame_not_reserved(self):
        p=TddPlan(TddConfig(1,1,1))
        a=TddScheduledPort(p,Role.INITIATOR,11,22)
        with self.assertRaisesRegex(ValueError,"exceeds"):
            a.prepare(packet(),0,"QPSK","repetition",0)
        s=a.scheduler.snapshot(0)
        self.assertEqual(s.reservations,0)
        self.assertEqual(s.oversized_bursts,1)

    def test_tdd_handshake_and_bidirectional_arq_with_deliberate_data_loss(self):
        p=TddPlan()
        a=ConnectionEndpoint(11,22,Role.INITIATOR,MacLimits(max_pdu_bytes=128),
                             nonce_factory=lambda:101)
        b=ConnectionEndpoint(22,11,Role.RESPONDER,MacLimits(max_pdu_bytes=128),
                             nonce_factory=lambda:202)
        ports={11:TddScheduledPort(p,Role.INITIATOR,11,22,a.limits),
               22:TddScheduledPort(p,Role.RESPONDER,22,11,b.limits)}
        intervals=[]
        physeq=0
        def prepare(pkt,t):
            nonlocal physeq
            burst=ports[pkt.source].prepare(pkt,physeq,"QPSK","repetition",t)
            physeq+=1
            rr=burst.reservation
            intervals.append((rr.start_ns,rr.end_ns))
            return burst
        def receive(burst):
            rr=burst.reservation
            iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=600+burst.phy_sequence).apply(burst.iq)
            rx=ports[burst.packet.destination].receive(iq,.001,rr.start_ns,rr.end_ns)
            self.assertEqual(len(rx.accepted),1)
            self.assertEqual(rx.accepted[0].packet,burst.packet)
            return rx.accepted[0].packet,rr.end_ns

        pkt,t=receive(prepare(a.start(0),0))
        pkt,t=receive(prepare(b.on_packet(pkt,t),t))
        pkt,t=receive(prepare(a.on_packet(pkt,t),t))
        pkt,t=receive(prepare(b.on_packet(pkt,t),t))
        a.on_packet(pkt,t)
        self.assertEqual(a.state,ConnectionState.ESTABLISHED)
        self.assertEqual(a.session,b.session)
        cfg=SlidingWindowConfig(2)
        x=AdaptiveTimeoutEndpoint(a,window_config=cfg,bitmap_config=BitmapAckConfig(64,2,5_000_000))
        y=AdaptiveTimeoutEndpoint(b,window_config=cfg,bitmap_config=BitmapAckConfig(64,2,5_000_000))
        managers={11:x,22:y}
        payloads={11:bytes(range(90)),22:b"voice"*19}
        queue=[]
        serial=0
        def enqueue(packets,now):
            nonlocal serial
            for pkt in packets:
                burst=prepare(pkt,now)
                serial+=1
                heapq.heappush(queue,(burst.reservation.end_ns,serial,burst))
        for addr,m in managers.items():
            req=ServiceRequest(addr,1,payloads[addr],DeliveryPolicy.RELIABLE,t)
            enqueue(m.submit(req,t).update.outbound,t)
        delivered={}
        dropped=False
        limit=t+2_000_000_000
        while queue or any(m.snapshot(t).bitmap.window.arq.pending_packets
                           or m.snapshot(t).bitmap.window.queued_packets for m in managers.values()):
            t=min(t+1_000_000,queue[0][0] if queue else limit)
            self.assertLess(t,limit)
            while queue and queue[0][0]==t:
                _,_,burst=heapq.heappop(queue)
                wire=burst.packet
                # Drop one entire reserved data burst, but leave its airtime occupied.
                if (wire.source==11 and wire.kind==PacketKind.DATA
                        and SequencedFragment.from_packet(wire).sequence==1 and not dropped):
                    dropped=True
                    continue
                wire,_=receive(burst)
                manager=managers[wire.destination]
                if wire.kind==PacketKind.DATA:
                    result=manager.on_data(wire,t)
                    if result.data.received.message is not None:
                        delivered[wire.destination]=result.data.received.message.indication.payload
                    enqueue(result.data.feedback,t)
                else:
                    enqueue(manager.on_feedback(wire,t).update.outbound,t)
            for manager in managers.values():
                enqueue(manager.poll(t).outbound,t)
        self.assertTrue(dropped)
        self.assertEqual(delivered,{22:payloads[11],11:payloads[22]})
        self.assertGreaterEqual(x.snapshot(t).bitmap.window.arq.retransmissions_generated,1)
        self.assertEqual(x.snapshot(t).bitmap.window.arq.acknowledged_messages,1)
        self.assertEqual(y.snapshot(t).bitmap.window.arq.acknowledged_messages,1)
        intervals.sort()
        self.assertTrue(all(left[1]<=right[0] for left,right in zip(intervals,intervals[1:])))


if __name__=="__main__":
    unittest.main()
