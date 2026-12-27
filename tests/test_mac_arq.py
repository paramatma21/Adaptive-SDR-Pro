import unittest

from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest
from adaptive_sdr.mac.arq import (
    ArqConfig, ArqFailureReason as R, ArqMessageState as S, SelectiveRepeatEndpoint)
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.feedback import (
    FeedbackConfig, FeedbackDisposition as F, FeedbackKind, FeedbackMessage, FeedbackReason)
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.sequencing import SequencedFragment, SequencingConfig, SequenceDisposition
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def endpoints():
    a=ConnectionEndpoint(11,22,ConnectionRole.INITIATOR,MacLimits(max_pdu_bytes=160),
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


def pair(config=None,feedback_config=None,seq_config=None,frag_config=None):
    a,b=endpoints()
    establish(a,b)
    cfg=config if config is not None else ArqConfig(100,3,10)
    return (a,b,SelectiveRepeatEndpoint(a,cfg,feedback_config,seq_config,frag_config),
            SelectiveRepeatEndpoint(b,cfg,feedback_config,seq_config,frag_config))


def request(payload,rid=7,policy=DeliveryPolicy.RELIABLE):
    return ServiceRequest(rid,1,payload,policy,5)


def data(n):
    return bytes(i%251 for i in range(n))


def sequences(packets):
    return tuple(SequencedFragment.from_packet(p).sequence for p in packets)


def deliver(sender,receiver,packet,t):
    result=receiver.on_data(packet,t)
    updates=tuple(sender.on_feedback(f,t) for f in result.data.feedback)
    return result,updates


class TestMacArq(unittest.TestCase):
    def test_selective_retry_of_only_missing_packet_and_complete(self):
        _,_,x,y=pair()
        batch=x.submit(request(data(70),rid=19),10)
        self.assertEqual(sequences(batch.packets),(1,2,3))
        s=x.snapshot(10)
        self.assertEqual(s.pending_bytes,sum(p.wire_size for p in batch.packets))
        self.assertEqual(s.active_messages,1)
        r,u=deliver(x,y,batch.packets[0],11)
        self.assertIsNone(r.data.received.message)
        self.assertEqual(u[0].event.disposition,F.ACKNOWLEDGED)
        self.assertEqual(u[0].update.outcomes,())
        r,u=deliver(x,y,batch.packets[2],12)
        self.assertEqual([e.event.disposition for e in u],[F.ACKNOWLEDGED,F.NEGATIVE])
        self.assertEqual(tuple(p.sequence for p in x.snapshot(12).pending_packets),(2,))
        self.assertEqual(x.poll(19).retransmissions,())
        retry=x.poll(20).retransmissions
        self.assertEqual(retry,(batch.packets[1],))
        self.assertEqual(x.snapshot(20).pending_packets[0].attempts,2)
        r,u=deliver(x,y,retry[0],21)
        self.assertEqual(r.data.received.message.indication.payload,data(70))
        outcome=u[0].update.outcomes[0]
        self.assertEqual(outcome.state,S.PACKETS_ACKNOWLEDGED)
        self.assertEqual((outcome.request_id,outcome.acknowledged_packets,outcome.total_packets),(19,3,3))
        s=x.snapshot(21)
        self.assertEqual(s.pending_bytes,0)
        self.assertEqual(s.retransmissions_generated,1)
        self.assertEqual(s.acknowledged_messages,1)
        self.assertEqual(x.poll(10000).retransmissions,())

    def test_lost_ack_timeout_and_duplicate_data_no_double_delivery(self):
        _,_,x,y=pair()
        p=x.submit(request(b"file"),10).packets[0]
        r=y.on_data(p,11)
        self.assertEqual(r.data.received.message.indication.payload,b"file")
        self.assertEqual(x.poll(109).retransmissions,())
        self.assertEqual(x.poll(110).retransmissions,(p,))
        duplicate,u=deliver(x,y,p,111)
        self.assertEqual(duplicate.data.received.disposition,SequenceDisposition.DUPLICATE)
        self.assertIsNone(duplicate.data.received.message)
        self.assertEqual(u[0].update.outcomes[0].state,S.PACKETS_ACKNOWLEDGED)
        late=x.on_feedback(r.data.feedback[0],112)
        self.assertEqual(late.event.disposition,F.UNMATCHED)
        self.assertEqual(late.update.outcomes,())
        self.assertEqual(y.snapshot(112).feedback.sequencing.reassembly.completed_messages,1)

    def test_retry_budget_exhausted_and_all_siblings_released(self):
        _,_,x,y=pair()
        batch=x.submit(request(data(40)),10)
        self.assertEqual(x.poll(110).retransmissions,batch.packets)
        self.assertEqual(x.poll(210).retransmissions,batch.packets)
        result=x.poll(310)
        self.assertEqual(result.retransmissions,())
        outcome=result.outcomes[0]
        self.assertEqual(outcome.state,S.FAILED)
        self.assertEqual(outcome.reason,R.RETRY_EXHAUSTED)
        self.assertEqual(outcome.failed_sequence,1)
        self.assertEqual(outcome.acknowledged_packets,0)
        self.assertEqual(outcome.total_packets,2)
        s=x.snapshot(310)
        self.assertEqual(s.pending_packets,())
        self.assertEqual(s.pending_bytes,0)
        self.assertEqual(s.feedback.pending,())
        self.assertEqual(s.retransmissions_generated,4)
        self.assertEqual(s.failed_messages,1)
        self.assertEqual(x.poll(1000).outcomes,())
        # Late acknowledgements cannot turn a failed message into success.
        r=y.on_data(batch.packets[0],1000)
        self.assertEqual(x.on_feedback(r.data.feedback[0],1001).event.disposition,F.UNMATCHED)
        self.assertEqual(x.snapshot(1001).acknowledged_messages,0)

    def test_failure_one_message_does_not_stop_another(self):
        _,_,x,y=pair()
        lost=x.submit(request(data(40),rid=1),10)
        later=x.submit(request(b"other",rid=2),60)
        # ACK later message before any retries; gap NACKs pace retries only
        # for the first message.
        result,events=deliver(x,y,later.packets[0],61)
        self.assertEqual(result.data.received.message.indication.payload,b"other")
        self.assertEqual(events[0].update.outcomes[0].request_id,2)
        self.assertEqual(events[0].update.outcomes[0].state,S.PACKETS_ACKNOWLEDGED)
        self.assertEqual(sequences(tuple(p for v in events for p in v.update.retransmissions)),(1,2))
        self.assertEqual(x.poll(161).retransmissions,lost.packets)
        failure=x.poll(261).outcomes[0]
        self.assertEqual(failure.request_id,1)
        self.assertEqual(failure.state,S.FAILED)
        self.assertEqual(x.snapshot(261).acknowledged_messages,1)
        self.assertEqual(x.snapshot(261).failed_messages,1)

    def test_repeated_gap_nack_paced_and_final_attempt_not_cut_short(self):
        a,b,x,y=pair(config=ArqConfig(100,2,10))
        p=x.submit(request(b"lost"),10).packets[0]
        nack=FeedbackMessage(FeedbackKind.NACK,FeedbackReason.MISSING,
                            bytes.fromhex(a.session.session_id),1,0).to_packet(22,11)
        for t in (11,12,19):
            result=x.on_feedback(nack,t)
            self.assertEqual(result.update.retransmissions,())
        self.assertEqual(x.on_feedback(nack,20).update.retransmissions,(p,))
        for t in (20,21,30,119):
            self.assertEqual(x.on_feedback(nack,t).update.retransmissions,())
        self.assertEqual(x.poll(119).outcomes,())
        # Final-attempt ACK can still arrive before the final timeout.
        r=y.on_data(p,119)
        ack=x.on_feedback(r.data.feedback[0],119)
        self.assertEqual(ack.update.outcomes[0].state,S.PACKETS_ACKNOWLEDGED)
        self.assertEqual(x.poll(120).outcomes,())
        self.assertEqual(x.snapshot(120).retransmissions_generated,1)

    def test_capacity_nack_waits_normal_timeout(self):
        _,_,x,y=pair(frag_config=FragmentationConfig(max_inflight_messages=1))
        one=x.submit(request(data(40)),10)
        two=x.submit(request(b"second"),11)
        deliver(x,y,one.packets[0],12)
        r,u=deliver(x,y,two.packets[0],13)
        self.assertEqual(r.data.received.disposition,SequenceDisposition.CAPACITY_REJECTED)
        self.assertEqual(u[0].event.message.reason,FeedbackReason.CAPACITY)
        self.assertEqual(u[0].update.retransmissions,())
        deliver(x,y,one.packets[1],14)
        self.assertEqual(x.poll(110).retransmissions,())
        retry=x.poll(111).retransmissions
        self.assertEqual(retry,two.packets)
        r,u=deliver(x,y,retry[0],112)
        self.assertEqual(r.data.received.message.indication.payload,b"second")
        self.assertEqual(u[0].update.outcomes[0].state,S.PACKETS_ACKNOWLEDGED)

    def test_terminal_reassembly_rejection_fails_message_and_cancels_siblings(self):
        _,_,x,y=pair(frag_config=FragmentationConfig(reassembly_timeout_ns=10,recent_id_ttl_ns=100))
        batch=x.submit(request(data(70)),10)
        deliver(x,y,batch.packets[0],11)
        self.assertEqual(y.snapshot(21).feedback.sequencing.reassembly.expired_messages,1)
        r,u=deliver(x,y,batch.packets[1],22)
        self.assertTrue(r.data.received.reassembly_rejected)
        failure=u[0].update.outcomes[0]
        self.assertEqual(failure.state,S.FAILED)
        self.assertEqual(failure.reason,R.REASSEMBLY_REJECTED)
        self.assertEqual((failure.acknowledged_packets,failure.total_packets,failure.failed_sequence),(1,3,2))
        self.assertEqual(x.snapshot(22).pending_packets,())
        self.assertEqual(x.poll(1000).retransmissions,())

    def test_window_span_guard_releases_after_ack_and_best_effort_not_tracked(self):
        _,_,x,y=pair(seq_config=SequencingConfig(3))
        a=x.submit(request(b"first"),10)
        b=x.submit(request(b"voice",policy=DeliveryPolicy.BEST_EFFORT),11)
        c=x.submit(request(b"video",policy=DeliveryPolicy.BEST_EFFORT),12)
        with self.assertRaises(BufferError):
            x.submit(request(b"more",policy=DeliveryPolicy.BEST_EFFORT),13)
        self.assertEqual(tuple(p.sequence for p in x.snapshot(13).pending_packets),(1,))
        deliver(x,y,c.packets[0],14)
        # Missing reports concerning best effort are unmatched.
        deliver(x,y,a.packets[0],15)
        self.assertEqual(x.snapshot(15).pending_packets,())
        new=x.submit(request(b"new"),16)
        self.assertEqual(new.first_sequence,4)
        self.assertEqual(b.first_sequence,2)
        self.assertEqual(c.first_sequence,3)

    def test_pending_byte_and_packet_limits_admission_is_atomic(self):
        _,_,x,y=pair(config=ArqConfig(100,3,10,max_pending_bytes=200),
                     feedback_config=FeedbackConfig(max_pending_packets=2))
        with self.assertRaises(BufferError):
            x.submit(request(data(65)),10)
        p=x.submit(request(b"one"),11)
        q=x.submit(request(b"two"),12)
        self.assertEqual((p.first_sequence,q.first_sequence),(1,2))
        self.assertEqual(x.snapshot(12).pending_bytes,198)
        with self.assertRaises(BufferError):
            x.submit(request(b"three"),13)
        deliver(x,y,p.packets[0],14)
        r=x.submit(request(b"ok"),15)
        self.assertEqual(r.first_sequence,3)
        self.assertLessEqual(x.snapshot(15).pending_bytes,200)

    def test_manual_cancel_and_bounded_outcome_history(self):
        _,_,x,y=pair(config=ArqConfig(100,3,10,recent_outcome_limit=2))
        for t in (10,11,12):
            batch=x.submit(request(b"cancel"),t)
            outcome=x.cancel(batch.message_id,t).outcomes[0]
            self.assertEqual(outcome.state,S.CANCELLED)
            self.assertEqual(outcome.reason,R.APPLICATION_CANCELLED)
            self.assertEqual(x.cancel(batch.message_id,t).outcomes,())
        s=x.snapshot(12)
        self.assertEqual(s.cancelled_messages,3)
        self.assertEqual(len(s.recent_outcomes),2)
        self.assertEqual(s.pending_bytes,0)
        self.assertEqual(x.poll(1000).retransmissions,())

    def test_reset_cancels_pending_old_feedback_isolation(self):
        a,b,x,y=pair()
        batch=x.submit(request(data(40)),10)
        old=y.on_data(batch.packets[0],11).data.feedback[0]
        a.reset(12)
        b.reset(12)
        result=x.on_feedback(old,13)
        self.assertEqual(result.event.disposition,F.CLOSED)
        self.assertEqual(result.update.outcomes[0].reason,R.SESSION_CLOSED)
        self.assertEqual(x.snapshot(13).pending_bytes,0)
        self.assertEqual(x.snapshot(13).cancelled_messages,1)
        self.assertEqual(x.poll(14).outcomes,())
        self.assertEqual(y.on_data(batch.packets[1],14).data.received.disposition,SequenceDisposition.CLOSED)
        establish(a,b,20)
        new=SelectiveRepeatEndpoint(a)
        p=new.submit(request(b"new"),25)
        self.assertEqual(p.first_sequence,1)
        self.assertEqual(new.on_feedback(old,26).event.disposition,F.INVALID)
        self.assertEqual(len(new.snapshot(26).pending_packets),1)

    def test_config_guards_and_scheduled_poll_does_not_burst_catch_up(self):
        for args in ((0,3,1),(100,0,10),(100,3,0),(100,3,101),(100,257,10)):
            with self.assertRaises(ValueError):
                ArqConfig(*args)
        a,b=endpoints()
        with self.assertRaises(ValueError):
            SelectiveRepeatEndpoint(a)
        _,_,x,_=pair()
        p=x.submit(request(b"lost"),10).packets
        self.assertEqual(x.poll(100000).retransmissions,p)
        self.assertEqual(x.snapshot(100000).pending_packets[0].attempts,2)
        self.assertEqual(x.poll(100000).retransmissions,())
        with self.assertRaisesRegex(ValueError,"backwards"):
            x.poll(99999)

    def test_bidirectional_ofdm_selective_recovery_with_data_and_ack_loss(self):
        a,b,x,y=pair(config=ArqConfig(100,3,10))
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}
        i=0
        def link(packet,t):
            nonlocal i
            tx=ports[packet.source].encode(packet,i,"QPSK","repetition")
            iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=1500+i).apply(tx)
            rx=ports[packet.destination].receive(iq,.001,t)
            i+=1
            self.assertEqual(len(rx.accepted),1)
            return rx.accepted[0].packet

        for start,sender,receiver,payload in ((10,x,y,data(70)),(500,y,x,b"voice"*14)):
            batch=sender.submit(request(payload),start)
            # Lose packet 2 and the ACK for packet 1.
            receiver.on_data(link(batch.packets[0],start+1),start+1)
            r=receiver.on_data(link(batch.packets[2],start+2),start+2)
            for ack in r.data.feedback:
                result=sender.on_feedback(link(ack,start+3),start+3)
                self.assertEqual(result.update.retransmissions,())
            retry=sender.poll(start+10).retransmissions
            self.assertEqual(retry,(batch.packets[1],))
            r=receiver.on_data(link(retry[0],start+11),start+11)
            self.assertEqual(r.data.received.message.indication.payload,payload)
            for ack in r.data.feedback:
                sender.on_feedback(link(ack,start+12),start+12)
            retry=sender.poll(start+100).retransmissions
            self.assertEqual(retry,(batch.packets[0],))
            r=receiver.on_data(link(retry[0],start+101),start+101)
            self.assertEqual(r.data.received.disposition,SequenceDisposition.DUPLICATE)
            self.assertIsNone(r.data.received.message)
            last=sender.on_feedback(link(r.data.feedback[0],start+102),start+102)
            self.assertEqual(last.update.outcomes[0].state,S.PACKETS_ACKNOWLEDGED)
            self.assertEqual(sender.snapshot(start+102).pending_packets,())


if __name__=="__main__":
    unittest.main()
