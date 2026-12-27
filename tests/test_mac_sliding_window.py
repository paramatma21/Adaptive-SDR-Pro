import unittest

from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest
from adaptive_sdr.mac.arq import ArqConfig, ArqFailureReason as R, ArqMessageState as S
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.feedback import (
    FeedbackConfig, FeedbackMessage, FeedbackKind, FeedbackReason, FeedbackDisposition as F)
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.sequencing import SequencedFragment, SequencingConfig
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig, SlidingWindowEndpoint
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


def pair(window=3,window_config=None,arq_config=None,feedback_config=None,
         seq_config=None,frag_config=None):
    a,b=endpoints()
    establish(a,b)
    cfg=window_config if window_config is not None else SlidingWindowConfig(window)
    arq=arq_config if arq_config is not None else ArqConfig(100,3,10)
    return (a,b,SlidingWindowEndpoint(a,cfg,arq,feedback_config,seq_config,frag_config),
            SlidingWindowEndpoint(b,cfg,arq,feedback_config,seq_config,frag_config))


def request(payload,rid=7,policy=DeliveryPolicy.RELIABLE):
    return ServiceRequest(rid,1,payload,policy,5)


def data(n):
    return bytes(i%251 for i in range(n))


def sequences(packets):
    return tuple(SequencedFragment.from_packet(p).sequence for p in packets)


def deliver(sender,receiver,packet,t):
    r=receiver.on_data(packet,t)
    updates=[sender.on_feedback(f,t) for f in r.data.feedback]
    return r,updates


class TestSlidingWindow(unittest.TestCase):
    def test_multi_window_reassembly_and_base_advances_only_after_base_ack(self):
        _,_,x,y=pair()
        payload=data(200)
        batch=x.submit(request(payload),10)
        self.assertEqual(batch.total_packets,7)
        self.assertEqual(sequences(batch.update.outbound),(1,2,3))
        p=batch.update.new_packets
        self.assertEqual(x.snapshot(10).queued_packets,4)
        self.assertEqual(x.snapshot(10).send_base,1)
        # ACKs for later positions cannot slide over a missing base.
        for j,t in ((1,11),(2,12)):
            _,updates=deliver(x,y,p[j],t)
            self.assertTrue(all(not v.update.new_packets for v in updates))
        s=x.snapshot(12)
        self.assertEqual(s.send_base,1)
        self.assertEqual(s.next_queued_sequence,4)
        self.assertEqual(tuple(v.sequence for v in s.arq.pending_packets),(1,))
        _,updates=deliver(x,y,p[0],13)
        q=updates[0].update.new_packets
        self.assertEqual(sequences(q),(4,5,6))
        self.assertEqual(x.snapshot(13).send_base,4)
        _,updates=deliver(x,y,q[0],14)
        last=updates[0].update.new_packets
        self.assertEqual(sequences(last),(7,))
        for t,pkt in ((15,q[1]),(16,q[2]),(17,last[0])):
            r,updates=deliver(x,y,pkt,t)
        self.assertEqual(r.data.received.message.indication.payload,payload)
        self.assertEqual(updates[0].update.outcomes[0].state,S.PACKETS_ACKNOWLEDGED)
        s=x.snapshot(17)
        self.assertEqual(s.queued_bytes,0)
        self.assertEqual(s.arq.pending_bytes,0)
        self.assertEqual(s.send_base,8)
        self.assertEqual(s.arq.acknowledged_packets,7)

    def test_queued_packet_not_registered_or_timed_until_release(self):
        a,b,x,y=pair(window=1)
        batch=x.submit(request(data(40)),10)
        self.assertEqual(sequences(batch.update.outbound),(1,))
        future=FeedbackMessage(FeedbackKind.ACK,FeedbackReason.NONE,
                    bytes.fromhex(a.session.session_id),2,0).to_packet(22,11)
        invalid=x.on_feedback(future,50)
        self.assertEqual(invalid.event.disposition,F.UNMATCHED)
        self.assertEqual(invalid.update.new_packets,())
        self.assertEqual(x.poll(110).retransmissions,batch.update.new_packets)
        s=x.snapshot(110)
        self.assertEqual(s.queued_packets,1)
        self.assertEqual(tuple(v.sequence for v in s.arq.feedback.pending),(1,))
        # Release only at ACK processing time, regardless of original submit.
        _,u=deliver(x,y,batch.update.new_packets[0],120)
        p=u[0].update.new_packets[0]
        self.assertEqual(sequences((p,)),(2,))
        status=x.snapshot(120).arq.pending_packets[0]
        self.assertEqual((status.attempts,status.last_generated_ns,status.next_deadline_ns),(1,120,220))
        self.assertEqual(x.poll(219).retransmissions,())
        self.assertEqual(x.poll(220).retransmissions,(p,))

    def test_missing_base_retransmission_then_release(self):
        _,_,x,y=pair(window=2)
        batch=x.submit(request(data(130)),10)
        one,two=batch.update.new_packets
        _,updates=deliver(x,y,two,11)
        self.assertEqual(updates[0].event.disposition,F.ACKNOWLEDGED)
        self.assertEqual(updates[1].event.disposition,F.NEGATIVE)
        self.assertFalse(updates[0].update.new_packets)
        self.assertEqual(x.poll(19).outbound,())
        retry=x.poll(20)
        self.assertEqual(retry.retransmissions,(one,))
        self.assertEqual(retry.new_packets,())
        _,updates=deliver(x,y,one,21)
        self.assertEqual(sequences(updates[0].update.new_packets),(3,4))
        self.assertEqual(x.snapshot(21).send_base,3)

    def test_message_larger_than_receiver_observation_window(self):
        _,_,x,y=pair(window=2,seq_config=SequencingConfig(2),
                     feedback_config=FeedbackConfig(max_pending_packets=2))
        payload=data(500)
        batch=x.submit(request(payload),10)
        self.assertEqual(batch.total_packets,16)
        pending=list(batch.update.new_packets)
        completed=[]
        t=10
        while pending:
            pkt=pending.pop(0)
            t+=1
            r,updates=deliver(x,y,pkt,t)
            if r.data.received.message is not None:
                completed.append(r.data.received.message.indication.payload)
            for u in updates:
                pending.extend(u.update.outbound)
            self.assertLessEqual(len(x.snapshot(t).arq.pending_packets),2)
        self.assertEqual(completed,[payload])
        self.assertEqual(x.snapshot(t).arq.acknowledged_messages,1)
        self.assertEqual(x.snapshot(t).arq.acknowledged_packets,16)

    def test_mixed_best_effort_does_not_bypass_oldest_reliable(self):
        _,_,x,y=pair(window=2)
        first=x.submit(request(b"reliable"),10)
        voice=x.submit(request(data(70),policy=DeliveryPolicy.BEST_EFFORT),11)
        self.assertEqual(sequences(voice.update.new_packets),(2,))
        self.assertEqual(x.snapshot(11).queued_packets,2)
        self.assertEqual(x.poll(12).outbound,())
        gap=y.on_data(voice.update.new_packets[0],13).data.feedback[0]
        self.assertEqual(FeedbackMessage.from_packet(gap).reason,FeedbackReason.MISSING)
        _,updates=deliver(x,y,first.update.new_packets[0],14)
        self.assertEqual(sequences(updates[0].update.new_packets),(3,4))
        self.assertEqual(x.snapshot(14).arq.pending_packets,())
        self.assertEqual(x.snapshot(14).queued_packets,0)
        self.assertEqual(x.snapshot(14).arq.acknowledged_messages,1)

    def test_best_effort_burst_is_bounded_per_operation(self):
        _,_,x,y=pair(window=2)
        batch=x.submit(request(data(160),policy=DeliveryPolicy.BEST_EFFORT),10)
        self.assertEqual(sequences(batch.update.new_packets),(1,2))
        self.assertEqual(x.snapshot(10).queued_packets,3)
        u=x.poll(11)
        self.assertEqual(sequences(u.new_packets),(3,4))
        u=x.poll(12)
        self.assertEqual(sequences(u.new_packets),(5,))
        s=x.snapshot(12)
        self.assertEqual(s.queued_bytes,0)
        self.assertEqual(s.arq.pending_packets,())
        self.assertEqual(s.arq.initial_packets_generated,5)
        self.assertEqual(s.arq.acknowledged_messages,0)

    def test_queue_and_pending_byte_limits(self):
        _,_,x,y=pair(window_config=SlidingWindowConfig(3,3,400),
                     arq_config=ArqConfig(100,3,10,max_pending_bytes=128))
        with self.assertRaises(BufferError):
            x.submit(request(data(97)),10)
        batch=x.submit(request(data(70)),11)
        self.assertEqual(sequences(batch.update.new_packets),(1,))
        self.assertEqual(x.snapshot(11).arq.pending_bytes,128)
        self.assertEqual(x.snapshot(11).queued_packets,2)
        with self.assertRaises(BufferError):
            x.submit(request(data(40)),12)
        _,updates=deliver(x,y,batch.update.new_packets[0],13)
        self.assertEqual(sequences(updates[0].update.new_packets),(2,))
        self.assertEqual(x.snapshot(13).arq.pending_bytes,128)
        _,updates=deliver(x,y,updates[0].update.new_packets[0],14)
        self.assertEqual(sequences(updates[0].update.new_packets),(3,))
        self.assertEqual(x.snapshot(14).queued_bytes,0)
        next_batch=x.submit(request(b"new"),15)
        self.assertEqual(next_batch.first_sequence,4)

    def test_single_packet_larger_than_inflight_budget_rejected(self):
        _,_,x,_=pair(arq_config=ArqConfig(100,3,10,max_pending_bytes=100))
        with self.assertRaises(BufferError):
            x.submit(request(data(5)),10)
        self.assertEqual(x.submit(request(b"1234"),11).first_sequence,1)

    def test_retry_exhaustion_drops_unsent_siblings_then_releases_next_message(self):
        _,_,x,y=pair(window=2,arq_config=ArqConfig(100,1,10))
        first=x.submit(request(data(140),rid=1),10)
        self.assertEqual(first.total_packets,5)
        second=x.submit(request(data(40),rid=2),11)
        self.assertEqual(second.update.outbound,())
        result=x.poll(110)
        self.assertEqual(result.retransmissions,())
        failed=result.outcomes[0]
        self.assertEqual((failed.state,failed.reason,failed.total_packets),
                         (S.FAILED,R.RETRY_EXHAUSTED,5))
        self.assertEqual(sequences(result.new_packets),(6,7))
        s=x.snapshot(110)
        self.assertEqual(s.cancelled_queued_packets,3)
        self.assertEqual(s.arq.active_messages,1)
        self.assertEqual(tuple(p.sequence for p in s.arq.pending_packets),(6,7))
        for p in result.new_packets:
            r,updates=deliver(x,y,p,111)
        self.assertEqual(r.data.received.message.indication.payload,data(40))
        self.assertEqual(x.snapshot(111).arq.acknowledged_messages,1)

    def test_cancel_queued_message_and_preserve_other_message(self):
        _,_,x,y=pair(window=1)
        first=x.submit(request(data(40),rid=1),10)
        second=x.submit(request(data(40),rid=2),11)
        self.assertEqual(second.update.outbound,())
        cancelled=x.cancel(second.message_id,12)
        self.assertEqual(cancelled.outcomes[0].state,S.CANCELLED)
        self.assertEqual(cancelled.outbound,())
        self.assertEqual(x.snapshot(12).queued_packets,1)
        self.assertEqual(x.snapshot(12).cancelled_queued_packets,2)
        _,u=deliver(x,y,first.update.new_packets[0],13)
        self.assertEqual(sequences(u[0].update.new_packets),(2,))
        r,u=deliver(x,y,u[0].update.new_packets[0],14)
        self.assertEqual(r.data.received.message.indication.payload,data(40))
        self.assertEqual(u[0].update.outcomes[0].state,S.PACKETS_ACKNOWLEDGED)
        self.assertEqual(x.submit(request(b"new"),15).first_sequence,5)

    def test_terminal_nack_discards_unsent_siblings_and_slides(self):
        _,_,x,y=pair(window=2,frag_config=FragmentationConfig(
            reassembly_timeout_ns=10,recent_id_ttl_ns=100))
        first=x.submit(request(data(140),rid=1),10)
        second=x.submit(request(b"next",rid=2),11)
        _,updates=deliver(x,y,first.update.new_packets[0],12)
        self.assertEqual(sequences(updates[0].update.new_packets),(3,))
        self.assertEqual(y.snapshot(22).arq.feedback.sequencing.reassembly.expired_messages,1)
        r,updates=deliver(x,y,first.update.new_packets[1],23)
        self.assertTrue(r.data.received.reassembly_rejected)
        outcome=updates[0].update.outcomes[0]
        self.assertEqual((outcome.state,outcome.reason,outcome.acknowledged_packets),
                         (S.FAILED,R.REASSEMBLY_REJECTED,1))
        self.assertEqual(sequences(updates[0].update.new_packets),(6,))
        self.assertEqual(second.first_sequence,6)
        self.assertEqual(x.snapshot(23).cancelled_queued_packets,2)

    def test_queued_byte_budget_checked_before_sequence_allocation(self):
        _,_,x,y=pair(window_config=SlidingWindowConfig(1,20,230))
        with self.assertRaises(BufferError):
            x.submit(request(data(40)),10)
        first=x.submit(request(data(32)),11)
        second=x.submit(request(data(32)),12)
        self.assertEqual(first.first_sequence,1)
        self.assertEqual(second.first_sequence,2)
        self.assertEqual(x.snapshot(12).queued_bytes,128)
        with self.assertRaises(BufferError):
            x.submit(request(data(8)),13)
        _,u=deliver(x,y,first.update.new_packets[0],14)
        self.assertEqual(sequences(u[0].update.new_packets),(2,))
        self.assertEqual(x.submit(request(b"ok"),15).first_sequence,3)

    def test_reset_releases_all_queued_and_inflight_state(self):
        a,b,x,y=pair(window=1)
        batch=x.submit(request(data(130)),10)
        extra=x.submit(request(data(40),policy=DeliveryPolicy.BEST_EFFORT),11)
        self.assertEqual(extra.update.outbound,())
        old=y.on_data(batch.update.new_packets[0],12).data.feedback[0]
        a.reset(13)
        b.reset(13)
        result=x.on_feedback(old,14)
        self.assertEqual(result.event.disposition,F.CLOSED)
        self.assertEqual(result.update.outcomes[0].reason,R.SESSION_CLOSED)
        self.assertEqual(result.update.outbound,())
        s=x.snapshot(14)
        self.assertEqual(s.queued_bytes,0)
        self.assertEqual(s.arq.pending_bytes,0)
        self.assertEqual(s.cancelled_queued_packets,6)
        self.assertEqual(x.poll(15).outbound,())
        establish(a,b,20)
        new=SlidingWindowEndpoint(a,SlidingWindowConfig(1))
        self.assertEqual(new.submit(request(b"new"),25).first_sequence,1)
        self.assertEqual(new.on_feedback(old,26).event.disposition,F.INVALID)

    def test_invalid_config_does_not_consume_session_ownership(self):
        for kwargs in (dict(window_packets=0),dict(window_packets=65537),
                       dict(max_queued_packets=0),dict(max_queued_bytes=0),
                       dict(window_packets=True)):
            with self.assertRaises(ValueError):
                SlidingWindowConfig(**kwargs)
        a,b=endpoints()
        establish(a,b)
        with self.assertRaisesRegex(ValueError,"exceeds"):
            SlidingWindowEndpoint(a,SlidingWindowConfig(4),
                                  sequencing_config=SequencingConfig(3))
        with self.assertRaisesRegex(ValueError,"exceeds"):
            SlidingWindowEndpoint(a,SlidingWindowConfig(4),
                                  feedback_config=FeedbackConfig(max_pending_packets=3))
        x=SlidingWindowEndpoint(a,SlidingWindowConfig(1))
        self.assertEqual(x.submit(request(b"valid"),10).first_sequence,1)

    def test_bidirectional_ofdm_sliding_window_recovery(self):
        a,b,x,y=pair(window=2,seq_config=SequencingConfig(2))
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}
        i=0
        def transport(packet,t):
            nonlocal i
            tx=ports[packet.source].encode(packet,i,"QPSK","repetition")
            iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=2200+i).apply(tx)
            batch=ports[packet.destination].receive(iq,.001,t)
            i+=1
            self.assertEqual(len(batch.accepted),1)
            return batch.accepted[0].packet

        for start,sender,receiver,payload in ((10,x,y,data(150)),(500,y,x,b"voice"*30)):
            batch=sender.submit(request(payload),start)
            self.assertEqual(sequences(batch.update.new_packets),(1,2))
            queue=list(batch.update.new_packets)
            dropped=False
            received=[]
            t=start
            while queue or sender.snapshot(t).arq.pending_packets or sender.snapshot(t).queued_packets:
                t+=1
                self.assertLess(t,start+200)
                if not queue:
                    queue.extend(sender.poll(t).outbound)
                    continue
                p=queue.pop(0)
                if sequences((p,))==(1,) and not dropped:
                    dropped=True
                    continue
                r=receiver.on_data(transport(p,t),t)
                if r.data.received.message is not None:
                    received.append(r.data.received.message.indication.payload)
                for feedback in r.data.feedback:
                    result=sender.on_feedback(transport(feedback,t),t)
                    queue.extend(result.update.outbound)
                self.assertLessEqual(len(sender.snapshot(t).arq.pending_packets),2)
            self.assertTrue(dropped)
            self.assertEqual(received,[payload])
            self.assertEqual(sender.snapshot(t).arq.retransmissions_generated,1)
            self.assertEqual(sender.snapshot(t).arq.acknowledged_messages,1)


if __name__=="__main__":
    unittest.main()
