import unittest

from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.adaptive_timeout import AdaptiveRtoConfig, AdaptiveTimeoutEndpoint, RtoEstimator
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest
from adaptive_sdr.mac.arq import ArqConfig, ArqFailureReason, ArqMessageState
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig, BitmapAckMessage, BitmapDisposition
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.feedback import FeedbackKind, FeedbackReason, FeedbackMessage, FeedbackDisposition
from adaptive_sdr.mac.sequencing import SequencedFragment
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def endpoints():
    a=ConnectionEndpoint(11,22,ConnectionRole.INITIATOR,MacLimits(max_pdu_bytes=128),
                         nonce_factory=iter((100,101)).__next__)
    b=ConnectionEndpoint(22,11,ConnectionRole.RESPONDER,MacLimits(max_pdu_bytes=128),
                         nonce_factory=iter((200,201)).__next__)
    return a,b


def establish(a,b,t=0):
    req=a.start(t)
    res=b.on_packet(req,t+1)
    conf=a.on_packet(res,t+2)
    ready=b.on_packet(conf,t+3)
    a.on_packet(ready,t+4)


def pair(window=2,timing=None,arq=None,bitmap=None):
    a,b=endpoints()
    establish(a,b)
    tc=timing if timing is not None else AdaptiveRtoConfig(20,400,1)
    ac=arq if arq is not None else ArqConfig(100,4,10)
    bc=bitmap if bitmap is not None else BitmapAckConfig(64,8,5)
    wc=SlidingWindowConfig(window)
    return (a,b,AdaptiveTimeoutEndpoint(a,tc,bc,wc,ac),
            AdaptiveTimeoutEndpoint(b,tc,bc,wc,ac))


def request(data):
    return ServiceRequest(7,1,data,DeliveryPolicy.RELIABLE,5)


def pending(endpoint,t):
    return endpoint.snapshot(t).bitmap.window.arq.pending_packets


def ack_for(session,p,sequence=1):
    return FeedbackMessage(FeedbackKind.ACK,FeedbackReason.NONE,
                           bytes.fromhex(session.session_id),sequence,p.packet_id).to_packet(22,11)


class TestAdaptiveRto(unittest.TestCase):
    def test_estimator_reference_arithmetic(self):
        e=RtoEstimator()
        self.assertEqual(e.snapshot().rto_ns,250_000_000)
        self.assertIsNone(e.snapshot().srtt_ns)
        self.assertEqual(e.observe(100_000_000),300_000_000)
        s=e.snapshot()
        self.assertEqual((s.srtt_ns,s.rttvar_ns),(100_000_000,50_000_000))
        self.assertEqual(e.observe(120_000_000),272_500_000)
        s=e.snapshot()
        self.assertEqual((s.srtt_ns,s.rttvar_ns),(102_500_000,42_500_000))
        self.assertEqual(s.samples,2)
        self.assertEqual(s.last_rtt_ns,120_000_000)

    def test_estimator_bounds_and_integer_validation(self):
        low=RtoEstimator()
        self.assertEqual(low.observe(1),50_000_000)
        self.assertEqual(low.retry_timeout(50_000_000,True),100_000_000)
        high=RtoEstimator()
        self.assertEqual(high.observe(10**12),2_000_000_000)
        self.assertEqual(high.retry_timeout(2_000_000_000,True),2_000_000_000)
        self.assertEqual(high.retry_timeout(100_000_000,False),2_000_000_000)
        for config in ((0,400,1),(20,10,1),(20,400,21),(True,400,1)):
            with self.assertRaises(ValueError):
                AdaptiveRtoConfig(*config)
        for sample in (0,-1,True,1.1):
            with self.assertRaises(ValueError):
                low.observe(sample)
        with self.assertRaises(ValueError):
            RtoEstimator(10,AdaptiveRtoConfig(20,400,1))

    def test_first_sample_applies_to_newly_released_packets(self):
        _,_,x,y=pair(window=1)
        batch=x.submit(request(bytes(40)),10)
        self.assertEqual(len(batch.update.outbound),1)
        self.assertEqual(pending(x,10)[0].rto_ns,100)
        y.on_data(batch.update.new_packets[0],15)
        bitmap=y.flush_feedback(16).feedback[0]
        result=x.on_feedback(bitmap,20)
        self.assertEqual(result.bitmap.disposition,BitmapDisposition.APPLIED)
        self.assertEqual(len(result.update.new_packets),1)
        p=pending(x,20)[0]
        self.assertEqual((p.sequence,p.rto_ns,p.timeout_deadline_ns),(2,30,50))
        s=x.snapshot(20).timing
        self.assertEqual((s.last_rtt_ns,s.srtt_ns,s.rttvar_ns,s.samples),(10,10,5,1))
        self.assertEqual(x.poll(49).retransmissions,())

    def test_existing_deadlines_not_retroactively_shortened(self):
        a,b,x,y=pair(window=2)
        p=x.submit(request(bytes(70)),10).update.new_packets
        r=x.on_feedback(ack_for(a.session,p[0]),20)
        self.assertEqual(len(r.update.new_packets),1)
        a2,a3=pending(x,20)
        self.assertEqual((a2.sequence,a2.rto_ns,a2.next_deadline_ns),(2,100,110))
        self.assertEqual((a3.sequence,a3.rto_ns,a3.next_deadline_ns),(3,30,50))
        self.assertEqual(x.poll(49).retransmissions,())
        self.assertEqual(x.poll(50).retransmissions,r.update.new_packets)

    def test_bitmap_group_uses_one_sample_shortest_elapsed(self):
        _,_,x,y=pair(window=4)
        p=x.submit(request(b"one"),10).update.new_packets[0]
        q=x.submit(request(b"two"),20).update.new_packets[0]
        y.on_data(p,21)
        y.on_data(q,22)
        ack=y.flush_feedback(23).feedback[0]
        r=x.on_feedback(ack,30)
        self.assertEqual(r.bitmap.acknowledged_sequences,(1,2))
        s=x.snapshot(30)
        self.assertEqual(s.timing.last_rtt_ns,10)
        self.assertEqual(s.timing.samples,1)
        self.assertEqual(s.feedback_groups_observed,1)
        self.assertEqual(s.additional_bitmap_samples_skipped,1)

    def test_timeout_backoff_capped_and_retry_budget_preserved(self):
        _,_,x,y=pair(timing=AdaptiveRtoConfig(20,250,1))
        pkt=x.submit(request(b"lost"),10).update.new_packets
        self.assertEqual(x.poll(109).retransmissions,())
        self.assertEqual(x.poll(110).retransmissions,pkt)
        s=pending(x,110)[0]
        self.assertEqual((s.attempts,s.rto_ns,s.next_deadline_ns),(2,200,310))
        self.assertEqual(x.poll(309).retransmissions,())
        self.assertEqual(x.poll(310).retransmissions,pkt)
        self.assertEqual(pending(x,310)[0].rto_ns,250)
        self.assertEqual(x.poll(560).retransmissions,pkt)
        self.assertEqual(pending(x,560)[0].timeout_deadline_ns,810)
        out=x.poll(810)
        self.assertEqual(out.retransmissions,())
        self.assertEqual(out.outcomes[0].reason,ArqFailureReason.RETRY_EXHAUSTED)
        s=x.snapshot(810)
        self.assertEqual(s.timeout_retransmissions,3)
        self.assertEqual(s.timing.rto_ns,100) # backoff is per-packet
        self.assertEqual(s.timing.samples,0)

    def test_retransmitted_ack_excluded_from_rtt_estimation(self):
        _,_,x,y=pair()
        pkt=x.submit(request(b"lost"),10).update.new_packets[0]
        x.poll(110)
        y.on_data(pkt,115)
        ack=y.flush_feedback(116).feedback[0]
        r=x.on_feedback(ack,120)
        self.assertEqual(r.update.outcomes[0].state,ArqMessageState.PACKETS_ACKNOWLEDGED)
        s=x.snapshot(120)
        self.assertEqual(s.timing.samples,0)
        self.assertEqual(s.ambiguous_acks_skipped,1)
        self.assertEqual(s.timing.rto_ns,100)
        x.submit(request(b"next"),121)
        self.assertEqual(pending(x,121)[0].rto_ns,100)

    def test_nack_accelerated_retry_does_not_back_off_until_true_timeout(self):
        a,b,x,y=pair()
        pkt=x.submit(request(b"lost"),10).update.new_packets
        nack=FeedbackMessage(FeedbackKind.NACK,FeedbackReason.MISSING,
                            bytes.fromhex(a.session.session_id),1,0).to_packet(22,11)
        r=x.on_feedback(nack,11)
        self.assertEqual(r.update.retransmissions,())
        p=pending(x,11)[0]
        self.assertEqual((p.next_deadline_ns,p.timeout_deadline_ns),(20,110))
        self.assertEqual(x.poll(20).retransmissions,pkt)
        p=pending(x,20)[0]
        self.assertEqual((p.rto_ns,p.timeout_deadline_ns),(100,120))
        self.assertEqual(x.snapshot(20).nack_accelerated_retransmissions,1)
        self.assertEqual(x.snapshot(20).timeout_retransmissions,0)
        self.assertEqual(x.poll(120).retransmissions,pkt)
        self.assertEqual(pending(x,120)[0].rto_ns,200)
        self.assertEqual(x.snapshot(120).timeout_retransmissions,1)

    def test_mixed_bitmap_retried_and_first_attempt_sample(self):
        a,b,x,y=pair(window=2)
        p=x.submit(request(b"old"),10).update.new_packets[0]
        q=x.submit(request(b"new"),105).update.new_packets[0]
        self.assertEqual(x.poll(110).retransmissions,(p,))
        y.on_data(p,111)
        y.on_data(q,112)
        ack=y.flush_feedback(113).feedback[0]
        r=x.on_feedback(ack,115)
        self.assertEqual(r.bitmap.acknowledged_sequences,(1,2))
        s=x.snapshot(115)
        self.assertEqual(s.timing.samples,1)
        self.assertEqual(s.timing.last_rtt_ns,10)
        self.assertEqual(s.ambiguous_acks_skipped,1)
        self.assertEqual(s.additional_bitmap_samples_skipped,0)

    def test_single_ack_validation_zero_time_and_duplicate_no_false_samples(self):
        a,b,x,y=pair()
        p=x.submit(request(b"one"),10).update.new_packets[0]
        bad=FeedbackMessage(FeedbackKind.ACK,FeedbackReason.NONE,
                            bytes.fromhex(a.session.session_id),1,p.packet_id^1).to_packet(22,11)
        self.assertEqual(x.on_feedback(bad,10).event.disposition,FeedbackDisposition.INVALID)
        good=ack_for(a.session,p)
        self.assertEqual(x.on_feedback(good,10).event.disposition,FeedbackDisposition.ACKNOWLEDGED)
        self.assertEqual(x.snapshot(10).zero_duration_acks_skipped,1)
        self.assertEqual(x.on_feedback(good,11).event.disposition,FeedbackDisposition.UNMATCHED)
        self.assertEqual(x.snapshot(11).timing.samples,0)
        q=x.submit(request(b"two"),12).update.new_packets[0]
        self.assertEqual(x.on_feedback(ack_for(a.session,q,2),32).event.disposition,
                         FeedbackDisposition.ACKNOWLEDGED)
        self.assertEqual(x.snapshot(32).timing.last_rtt_ns,20)
        self.assertEqual(x.snapshot(32).timing.samples,1)

    def test_invalid_bitmap_does_not_train_estimator(self):
        a,b,x,y=pair()
        p=x.submit(request(b"one"),10).update.new_packets[0]
        invalid=BitmapAckMessage.from_entries(bytes.fromhex(a.session.session_id),
                                              {1:p.packet_id^1}).to_packet(22,11)
        self.assertEqual(x.on_feedback(invalid,20).bitmap.disposition,BitmapDisposition.INVALID)
        self.assertEqual(x.snapshot(20).timing.samples,0)
        self.assertEqual(len(pending(x,20)),1)

    def test_configuration_guard_before_claim_and_session_reset(self):
        a,b=endpoints()
        establish(a,b)
        with self.assertRaisesRegex(ValueError,"minimum adaptive"):
            AdaptiveTimeoutEndpoint(a,AdaptiveRtoConfig(20,400,1),
                                    BitmapAckConfig(64,8,20),SlidingWindowConfig(2),
                                    ArqConfig(100,3,10))
        x=AdaptiveTimeoutEndpoint(a,AdaptiveRtoConfig(20,400,1),
                                  BitmapAckConfig(64,8,5),SlidingWindowConfig(2),
                                  ArqConfig(100,3,10))
        p=x.submit(request(b"one"),10).update.new_packets[0]
        ack=ack_for(a.session,p)
        x.on_feedback(ack,20)
        self.assertEqual(x.snapshot(20).timing.samples,1)
        a.reset(21)
        b.reset(21)
        self.assertFalse(x.snapshot(22).active)
        establish(a,b,30)
        new=AdaptiveTimeoutEndpoint(a,AdaptiveRtoConfig(20,400,1),
                                    BitmapAckConfig(64,8,5),SlidingWindowConfig(2),
                                    ArqConfig(100,3,10))
        new.submit(request(b"new"),35)
        self.assertEqual(new.on_feedback(ack,36).event.disposition,FeedbackDisposition.INVALID)
        self.assertEqual(new.snapshot(36).timing.samples,0)
        self.assertEqual(pending(new,36)[0].rto_ns,100)

    def test_bidirectional_ofdm_adapts_rto_and_recovers_after_ack_loss(self):
        a,b,x,y=pair(window=2,bitmap=BitmapAckConfig(64,2,5))
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}
        i=0
        def transport(packet,t):
            nonlocal i
            tx=ports[packet.source].encode(packet,i,"QPSK","repetition")
            iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=4400+i).apply(tx)
            rx=ports[packet.destination].receive(iq,.001,t)
            i+=1
            self.assertEqual(len(rx.accepted),1)
            return rx.accepted[0].packet
        for start,sender,receiver in ((10,x,y),(500,y,x)):
            batch=sender.submit(request(bytes(40)),start)
            for p in batch.update.new_packets:
                r=receiver.on_data(transport(p,start+1),start+1)
            self.assertEqual(r.data.received.message.indication.payload,bytes(40))
            ack=transport(r.data.feedback[0],start+10)
            sender.on_feedback(ack,start+10)
            self.assertEqual(sender.snapshot(start+10).timing.rto_ns,30)
            nextp=sender.submit(request(b"lost ACK"),start+11).update.new_packets[0]
            receiver.on_data(transport(nextp,start+12),start+12)
            # Deliberately discard the positive feedback; timeout uses learned RTO.
            receiver.flush_feedback(start+13)
            self.assertEqual(sender.poll(start+40).retransmissions,())
            retry=sender.poll(start+41).retransmissions
            self.assertEqual(retry,(nextp,))
            r=receiver.on_data(transport(retry[0],start+42),start+42)
            self.assertIsNone(r.data.received.message)
            result=sender.on_feedback(transport(r.data.feedback[0],start+43),start+43)
            self.assertEqual(result.update.outcomes[0].state,ArqMessageState.PACKETS_ACKNOWLEDGED)
            s=sender.snapshot(start+43)
            self.assertEqual(s.timing.samples,1)
            self.assertEqual(s.ambiguous_acks_skipped,1)
            self.assertEqual(s.timeout_retransmissions,1)


if __name__=="__main__":
    unittest.main()
