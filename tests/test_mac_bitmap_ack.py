from dataclasses import replace
import unittest

from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest, UINT64_MAX
from adaptive_sdr.mac.arq import ArqConfig, ArqMessageState, ArqFailureReason
from adaptive_sdr.mac.bitmap_ack import (
    BitmapAckMessage, BitmapAckConfig, BitmapAckEndpoint, BitmapDisposition as B,
    BITMAP_FIXED_PDU_BYTES, MAX_BITMAP_BITS)
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.feedback import (
    FeedbackConfig, FeedbackKind, FeedbackReason, FeedbackDisposition, FeedbackMessage, FEEDBACK_PDU_BYTES)
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.packet import MacPacketCodec, MacPacketError
from adaptive_sdr.mac.sequencing import SequencedFragment, SequencingConfig, SequenceDisposition
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def endpoints(mtu=128):
    a=ConnectionEndpoint(11,22,ConnectionRole.INITIATOR,MacLimits(max_pdu_bytes=mtu),
                         nonce_factory=iter((100,101)).__next__)
    b=ConnectionEndpoint(22,11,ConnectionRole.RESPONDER,MacLimits(max_pdu_bytes=mtu),
                         nonce_factory=iter((200,201)).__next__)
    return a,b


def establish(a,b,t=0):
    req=a.start(t)
    res=b.on_packet(req,t+1)
    conf=a.on_packet(res,t+2)
    ready=b.on_packet(conf,t+3)
    a.on_packet(ready,t+4)


def pair(config=None,window=8,frag_config=None,feedback_config=None,seq_config=None):
    a,b=endpoints()
    establish(a,b)
    bc=config if config is not None else BitmapAckConfig(64,8,20)
    wc=SlidingWindowConfig(window)
    ac=ArqConfig(100,3,10)
    return (a,b,BitmapAckEndpoint(a,bc,wc,ac,feedback_config,seq_config,frag_config),
            BitmapAckEndpoint(b,bc,wc,ac,feedback_config,seq_config,frag_config))


def request(payload,policy=DeliveryPolicy.RELIABLE):
    return ServiceRequest(7,1,payload,policy,5)


def data(n):
    return bytes(i%251 for i in range(n))


def seqs(packets):
    return tuple(SequencedFragment.from_packet(p).sequence for p in packets)


def make_bitmap(session,entries,src=22,dst=11):
    return BitmapAckMessage.from_entries(bytes.fromhex(session.session_id),entries).to_packet(src,dst)


class TestMacBitmapAck(unittest.TestCase):
    def test_golden_wire_format_sparse_bits_and_fingerprint(self):
        entries={7:11,9:13,15:22}
        m=BitmapAckMessage.from_entries(bytes(range(16)),entries)
        golden=bytes.fromhex("4142414b01000009000102030405060708090a0b0c0d0e0f"
                             "00000000000000070501a9646c221dd7f264")
        self.assertEqual(m.encode(),golden)
        self.assertEqual(m.sequences,(7,9,15))
        self.assertTrue(m.matches(entries))
        self.assertFalse(m.matches({7:11,9:14,15:22}))
        self.assertFalse(m.matches({7:11,9:13}))
        self.assertEqual(BitmapAckMessage.decode(golden),m)
        p=m.to_packet(22,11)
        codec=MacPacketCodec()
        wire=codec.encode(p)
        self.assertEqual(len(wire),BITMAP_FIXED_PDU_BYTES+2)
        self.assertEqual(BitmapAckMessage.from_packet(codec.decode(wire)),m)
        for body in (golden[:-1],golden+b"x",b"BAD!"+golden[4:],
                     golden[:4]+b"\x02"+golden[5:],golden[:5]+b"\x01"+golden[6:],
                     golden[:6]+bytes(2)+golden[8:]):
            with self.assertRaises(ValueError):
                BitmapAckMessage.decode(body)
        for bitmap in (b"\x04\x01",b"\x05\x00",b"\x05\x03",b"\x00\x00"):
            with self.assertRaises(ValueError):
                replace(m,bitmap=bitmap)
        with self.assertRaises(ValueError):
            BitmapAckMessage.from_packet(replace(p,packet_id=0))
        with self.assertRaises(MacPacketError):
            codec.decode(wire[:-1]+bytes([wire[-1]^1]))

    def test_bitmap_boundaries_and_sequence_overflow(self):
        m=BitmapAckMessage.from_entries(bytes(16),{1:9,256:7})
        self.assertEqual(m.span,MAX_BITMAP_BITS)
        self.assertEqual(len(m.bitmap),32)
        self.assertEqual(m.sequences,(1,256))
        self.assertEqual(BitmapAckMessage.decode(m.encode()),m)
        edge=BitmapAckMessage.from_entries(bytes(16),{UINT64_MAX:0})
        self.assertEqual(edge.sequences,(UINT64_MAX,))
        for entries in ({},{0:1},{1:1,257:2},{UINT64_MAX+1:0},{True:2},{1:-1}):
            with self.assertRaises(ValueError):
                BitmapAckMessage.from_entries(bytes(16),entries)
        with self.assertRaises(ValueError):
            replace(edge,span=2,bitmap=b"\x03")

    def test_eight_acks_coalesced_into_one_and_message_completed(self):
        _,_,x,y=pair()
        batch=x.submit(request(data(250)),10)
        self.assertEqual(len(batch.update.new_packets),8)
        for i,p in enumerate(batch.update.new_packets):
            r=y.on_data(p,11+i)
            if i<7:
                self.assertEqual(r.data.feedback,())
        self.assertEqual(r.data.received.message.indication.payload,data(250))
        self.assertEqual(len(r.data.feedback),1)
        ack=r.data.feedback[0]
        self.assertEqual(BitmapAckMessage.from_packet(ack).sequences,tuple(range(1,9)))
        self.assertEqual(ack.wire_size,77)
        self.assertLess(ack.wire_size,8*FEEDBACK_PDU_BYTES)
        before=x.snapshot(18)
        self.assertEqual(len(before.window.arq.pending_packets),8)
        result=x.on_feedback(ack,19)
        self.assertEqual(result.bitmap.disposition,B.APPLIED)
        self.assertEqual(result.bitmap.acknowledged_sequences,tuple(range(1,9)))
        self.assertEqual(result.update.outcomes[0].state,ArqMessageState.PACKETS_ACKNOWLEDGED)
        self.assertEqual(x.snapshot(19).window.arq.pending_packets,())
        self.assertEqual(y.snapshot(19).logical_acks_coalesced,8)
        self.assertEqual(y.snapshot(19).bitmap_packets_generated,1)
        self.assertEqual(x.snapshot(19).bitmap_entries_acknowledged,8)
        self.assertEqual(x.on_feedback(ack,20).bitmap.disposition,B.UNMATCHED)

    def test_timer_and_explicit_flush_do_not_extend_first_deadline(self):
        _,_,x,y=pair(config=BitmapAckConfig(64,8,20))
        b=x.submit(request(data(70)),10)
        y.on_data(b.update.new_packets[0],11)
        self.assertEqual(y.snapshot(11).flush_deadline_ns,31)
        y.on_data(b.update.new_packets[1],25)
        self.assertEqual(y.snapshot(25).flush_deadline_ns,31)
        self.assertEqual(y.poll(30).feedback,())
        u=y.poll(31)
        self.assertEqual(BitmapAckMessage.from_packet(u.feedback[0]).sequences,(1,2))
        self.assertEqual(x.on_feedback(u.feedback[0],32).bitmap.acknowledged_sequences,(1,2))
        self.assertEqual(y.poll(32).feedback,())
        y.on_data(b.update.new_packets[2],33)
        u=y.flush_feedback(34)
        self.assertEqual(BitmapAckMessage.from_packet(u.feedback[0]).sequences,(3,))
        self.assertEqual(x.on_feedback(u.feedback[0],35).update.outcomes[0].state,
                         ArqMessageState.PACKETS_ACKNOWLEDGED)
        self.assertEqual(y.flush_feedback(35).feedback,())

    def test_sparse_bitmap_zero_bits_not_acknowledged_and_gap_nack_preserved(self):
        _,_,x,y=pair(config=BitmapAckConfig(64,2,20))
        b=x.submit(request(data(70)),10)
        self.assertEqual(y.on_data(b.update.new_packets[0],11).data.feedback,())
        r=y.on_data(b.update.new_packets[2],12)
        self.assertEqual(len(r.data.feedback),2)
        nack,ack=r.data.feedback
        self.assertEqual(FeedbackMessage.from_packet(nack).reason,FeedbackReason.MISSING)
        self.assertEqual(FeedbackMessage.from_packet(nack).sequence,2)
        result=x.on_feedback(ack,13)
        self.assertEqual(result.bitmap.acknowledged_sequences,(1,3))
        self.assertEqual(tuple(p.sequence for p in x.snapshot(13).window.arq.pending_packets),(2,))
        self.assertEqual(x.on_feedback(nack,13).event.disposition,FeedbackDisposition.NEGATIVE)
        retry=x.poll(20)
        self.assertEqual(seqs(retry.retransmissions),(2,))
        r=y.on_data(retry.retransmissions[0],21)
        self.assertEqual(r.data.received.message.indication.payload,data(70))
        u=y.flush_feedback(22)
        self.assertEqual(x.on_feedback(u.feedback[0],23).bitmap.acknowledged_sequences,(2,))

    def test_lost_bitmap_ack_recovered_by_duplicate_immediate_flush(self):
        _,_,x,y=pair(config=BitmapAckConfig(64,2,20))
        b=x.submit(request(data(50)),10)
        for p in b.update.new_packets:
            r=y.on_data(p,11)
        self.assertEqual(r.data.received.message.indication.payload,data(50))
        self.assertEqual(len(r.data.feedback),1) # drop bitmap
        self.assertEqual(x.poll(110).retransmissions,b.update.new_packets)
        for p in b.update.new_packets:
            r=y.on_data(p,111)
            self.assertEqual(r.data.received.disposition,SequenceDisposition.DUPLICATE)
            self.assertIsNone(r.data.received.message)
            self.assertEqual(len(r.data.feedback),1)
            self.assertEqual(x.on_feedback(r.data.feedback[0],112).bitmap.disposition,B.APPLIED)
        self.assertEqual(x.snapshot(112).window.arq.acknowledged_messages,1)
        self.assertEqual(y.snapshot(112).window.arq.feedback.sequencing.reassembly.completed_messages,1)

    def test_bitmap_validation_is_atomic_and_no_ack_for_unreleased_sequence(self):
        a,b,x,y=pair(window=2)
        b=x.submit(request(data(100)),10)
        p,q=b.update.new_packets
        good=make_bitmap(a.session,{1:p.packet_id,2:q.packet_id})
        m=BitmapAckMessage.from_packet(good)
        wrong=make_bitmap(a.session,{1:p.packet_id,2:q.packet_id^1})
        mixed_unsent=make_bitmap(a.session,{1:p.packet_id,3:0})
        for bad in (wrong,mixed_unsent,replace(m,session_id=bytes(16)).to_packet(22,11),
                    m.to_packet(33,11),m.to_packet(22,33),replace(good,packet_id=0)):
            result=x.on_feedback(bad,11)
            self.assertEqual(result.bitmap.disposition,B.INVALID)
            self.assertEqual(result.update.outbound,())
            self.assertEqual(tuple(v.sequence for v in x.snapshot(11).window.arq.pending_packets),(1,2))
        result=x.on_feedback(good,12)
        self.assertEqual(result.bitmap.acknowledged_sequences,(1,2))
        self.assertEqual(seqs(result.update.new_packets),(3,4))
        self.assertEqual(x.snapshot(12).invalid_bitmaps,6)

    def test_mixed_retired_and_pending_entries_validate_and_individual_ack_compatible(self):
        a,b,x,y=pair(window=2)
        batch=x.submit(request(data(100)),10)
        p,q=batch.update.new_packets
        # Receive a legacy single ACK; the bitmap must later accept its bit
        # along with a still-pending packet without double counting.
        individual=FeedbackMessage(FeedbackKind.ACK,FeedbackReason.NONE,
                        bytes.fromhex(a.session.session_id),1,p.packet_id).to_packet(22,11)
        r=x.on_feedback(individual,11)
        self.assertEqual(r.event.disposition,FeedbackDisposition.ACKNOWLEDGED)
        self.assertEqual(seqs(r.update.new_packets),(3,))
        bitmap=make_bitmap(a.session,{1:p.packet_id,2:q.packet_id})
        r=x.on_feedback(bitmap,12)
        self.assertEqual(r.bitmap.acknowledged_sequences,(2,))
        self.assertEqual(seqs(r.update.new_packets),(4,))
        self.assertEqual(x.snapshot(12).window.arq.acknowledged_packets,2)

    def test_sparse_ack_groups_split_by_configured_span(self):
        _,_,x,y=pair(config=BitmapAckConfig(8,3,20),window=20,
                     feedback_config=FeedbackConfig(max_gap_nacks=0))
        b=x.submit(request(data(600)),10)
        for i,j in enumerate((0,8,16)):
            r=y.on_data(b.update.new_packets[j],11+i)
        self.assertEqual(len(r.data.feedback),3)
        self.assertEqual(tuple(BitmapAckMessage.from_packet(p).sequences for p in r.data.feedback),
                         ((1,),(9,),(17,)))
        self.assertTrue(all(p.wire_size<=128 for p in r.data.feedback))

    def test_terminal_nack_not_coalesced_and_best_effort_no_positive_ack(self):
        _,_,x,y=pair(config=BitmapAckConfig(64,8,20),
                     frag_config=FragmentationConfig(reassembly_timeout_ns=10,recent_id_ttl_ns=100))
        b=x.submit(request(data(40)),10)
        y.on_data(b.update.new_packets[0],11)
        ack=y.flush_feedback(11).feedback[0]
        x.on_feedback(ack,11)
        r=y.on_data(b.update.new_packets[1],21)
        self.assertEqual(len(r.data.feedback),1)
        self.assertEqual(FeedbackMessage.from_packet(r.data.feedback[0]).reason,FeedbackReason.REASSEMBLY)
        result=x.on_feedback(r.data.feedback[0],22)
        self.assertEqual(result.update.outcomes[0].reason,ArqFailureReason.REASSEMBLY_REJECTED)
        p=x.submit(request(b"voice",DeliveryPolicy.BEST_EFFORT),23).update.new_packets[0]
        r=y.on_data(p,24)
        self.assertEqual(r.data.feedback,())
        self.assertEqual(y.flush_feedback(25).feedback,())

    def test_reset_clears_pending_ack_and_old_session_rejected(self):
        a,b,x,y=pair()
        p=x.submit(request(data(40)),10).update.new_packets
        y.on_data(p[0],11)
        old=y.flush_feedback(12).feedback[0]
        y.on_data(p[1],13)
        self.assertEqual(y.snapshot(13).pending_ack_entries,1)
        a.reset(14)
        b.reset(14)
        self.assertEqual(x.on_feedback(old,15).bitmap.disposition,B.CLOSED)
        self.assertEqual(y.poll(15).feedback,())
        self.assertEqual(y.snapshot(15).pending_ack_entries,0)
        establish(a,b,20)
        new=BitmapAckEndpoint(a,BitmapAckConfig(64,8,20),SlidingWindowConfig(8),ArqConfig(100,3,10))
        new.submit(request(b"new"),25)
        self.assertEqual(new.on_feedback(old,26).bitmap.disposition,B.INVALID)
        self.assertEqual(len(new.snapshot(26).window.arq.pending_packets),1)

    def test_config_mtu_and_timeout_guard_before_session_claim(self):
        for args in ((0,1,1),(257,1,1),(64,0,1),(8,9,1),(8,1,0)):
            with self.assertRaises(ValueError):
                BitmapAckConfig(*args)
        a,b=endpoints(mtu=97)
        establish(a,b)
        with self.assertRaisesRegex(ValueError,"PDU"):
            BitmapAckEndpoint(a,BitmapAckConfig(256,8,20),SlidingWindowConfig(2),ArqConfig(100,3,10))
        with self.assertRaisesRegex(ValueError,"timeout"):
            BitmapAckEndpoint(a,BitmapAckConfig(64,8,100),SlidingWindowConfig(2),ArqConfig(100,3,10))
        x=BitmapAckEndpoint(a,BitmapAckConfig(64,8,20),SlidingWindowConfig(2),ArqConfig(100,3,10))
        self.assertEqual(x.submit(request(b"a"),10).first_sequence,1)

    def test_bidirectional_ofdm_bitmap_ack_releases_multiple_windows(self):
        a,b,x,y=pair(config=BitmapAckConfig(64,2,10),window=4)
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}
        i=0
        def transport(packet,t):
            nonlocal i
            tx=ports[packet.source].encode(packet,i,"QPSK","repetition")
            iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=3200+i).apply(tx)
            batch=ports[packet.destination].receive(iq,.001,t)
            i+=1
            self.assertEqual(len(batch.accepted),1)
            return batch.accepted[0].packet

        for start,sender,receiver,payload in ((10,x,y,data(180)),(500,y,x,b"voice"*36)):
            batch=sender.submit(request(payload),start)
            queue=list(batch.update.new_packets)
            recovered=[]
            dropped=False
            t=start
            while queue or sender.snapshot(t).window.arq.pending_packets or sender.snapshot(t).window.queued_packets:
                t+=1
                self.assertLess(t,start+200)
                feedback=[]
                if queue:
                    p=queue.pop(0)
                    if seqs((p,))==(2,) and not dropped:
                        dropped=True
                    else:
                        r=receiver.on_data(transport(p,t),t)
                        if r.data.received.message is not None:
                            recovered.append(r.data.received.message.indication.payload)
                        feedback.extend(r.data.feedback)
                feedback.extend(receiver.poll(t).feedback)
                for ack in feedback:
                    result=sender.on_feedback(transport(ack,t),t)
                    queue.extend(result.update.outbound)
                queue.extend(sender.poll(t).outbound)
            self.assertTrue(dropped)
            self.assertEqual(recovered,[payload])
            self.assertEqual(sender.snapshot(t).window.arq.acknowledged_messages,1)
            self.assertEqual(sender.snapshot(t).window.arq.retransmissions_generated,1)
            self.assertLess(receiver.snapshot(t).bitmap_packets_generated,batch.total_packets)


if __name__=="__main__":
    unittest.main()
