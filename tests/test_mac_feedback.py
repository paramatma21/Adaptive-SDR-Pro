from dataclasses import replace
import unittest
import zlib

from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest, UINT64_MAX
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.feedback import (
    FeedbackEndpoint, FeedbackConfig, FeedbackMessage, FeedbackKind as K,
    FeedbackReason as R, FeedbackDisposition as F, FEEDBACK_BODY_BYTES, FEEDBACK_PDU_BYTES)
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.packet import MacPacketCodec, MacPacketError
from adaptive_sdr.mac.sequencing import (
    SequencedFragment, SequencingConfig, SequenceDisposition as D)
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


def pair(config=None,seq_config=None,frag_config=None):
    a,b=endpoints()
    establish(a,b)
    return (a,b,FeedbackEndpoint(a,config,seq_config,frag_config),
            FeedbackEndpoint(b,config,seq_config,frag_config))


def request(data,rid=7,stream=1,policy=DeliveryPolicy.RELIABLE):
    return ServiceRequest(rid,stream,data,policy,5)


def bytes_of(n):
    return bytes(i%251 for i in range(n))


def feedbacks(result):
    return [FeedbackMessage.from_packet(p) for p in result.feedback]


class TestMacFeedback(unittest.TestCase):
    def test_wire_format_and_validation(self):
        m=FeedbackMessage(K.ACK,R.NONE,bytes(range(16)),7,8)
        golden=bytes.fromhex("4146424b01010000000102030405060708090a0b0c0d0e0f"
                             "00000000000000070000000000000008")
        self.assertEqual(len(golden),FEEDBACK_BODY_BYTES)
        self.assertEqual(m.encode(),golden)
        self.assertEqual(FeedbackMessage.decode(golden),m)
        p=m.to_packet(22,11)
        codec=MacPacketCodec()
        wire=codec.encode(p)
        self.assertEqual(len(wire),FEEDBACK_PDU_BYTES)
        self.assertEqual(FeedbackMessage.from_packet(codec.decode(wire)),m)
        for body in (golden[:-1],golden+b"x",b"BAD!"+golden[4:],
                     golden[:4]+b"\x02"+golden[5:],golden[:5]+b"\xff"+golden[6:],
                     golden[:6]+b"\x01"+golden[7:],golden[:7]+b"\x01"+golden[8:]):
            with self.assertRaises(ValueError):
                FeedbackMessage.decode(body)
        for changes in (dict(sequence=0),dict(sequence=UINT64_MAX+1),
                        dict(kind=K.NACK),dict(reason=R.CAPACITY),dict(session_id=b"x"),
                        dict(kind=K.NACK,reason=R.MISSING)):
            with self.assertRaises(ValueError):
                replace(m,**changes)
        for invalid in (replace(p,packet_id=0),replace(p,stream_id=1),
                        replace(p,policy=DeliveryPolicy.RELIABLE)):
            with self.assertRaises(ValueError):
                FeedbackMessage.from_packet(invalid)
        with self.assertRaises(MacPacketError):
            codec.decode(wire[:-1]+bytes([wire[-1]^1]))

    def test_reliable_ack_tracks_packet_not_whole_sdu(self):
        _,_,x,y=pair()
        data=bytes_of(70)
        batch=x.fragment(request(data,rid=55),10)
        self.assertEqual(len(batch.packets),3)
        self.assertEqual(len(x.snapshot(10).pending),3)
        for i,packet in enumerate(batch.packets,1):
            result=y.on_data(packet,10+i)
            self.assertEqual(len(result.feedback),1)
            m=feedbacks(result)[0]
            self.assertEqual((m.kind,m.reason,m.sequence,m.data_packet_id),
                             (K.ACK,R.NONE,i,packet.packet_id))
            event=x.on_feedback(result.feedback[0],10+i)
            self.assertEqual(event.disposition,F.ACKNOWLEDGED)
            self.assertEqual(event.pending.request_id,55)
            self.assertEqual(event.pending.message_id,batch.message_id)
            self.assertEqual(len(x.snapshot(10+i).pending),3-i)
            if i<3:
                self.assertIsNone(result.received.message)
        self.assertEqual(result.received.message.indication.payload,data)
        self.assertEqual(x.snapshot(13).received_acks,3)

    def test_lost_ack_repeated_on_duplicate_no_double_delivery(self):
        _,_,x,y=pair()
        p=x.fragment(request(b"one"),10).packets[0]
        first=y.on_data(p,11)
        self.assertEqual(first.received.message.indication.payload,b"one")
        # Drop the first feedback and manually deliver identical data again.
        retry=y.on_data(p,12)
        self.assertEqual(retry.received.disposition,D.DUPLICATE)
        self.assertIsNone(retry.received.message)
        self.assertEqual(first.feedback,retry.feedback)
        self.assertEqual(x.on_feedback(retry.feedback[0],13).disposition,F.ACKNOWLEDGED)
        self.assertEqual(x.on_feedback(first.feedback[0],14).disposition,F.UNMATCHED)
        self.assertEqual(y.snapshot(14).sequencing.reassembly.completed_messages,1)

    def test_missing_nack_and_manual_recovery(self):
        _,_,x,y=pair()
        data=bytes_of(70)
        p=x.fragment(request(data),10).packets
        r=y.on_data(p[2],11)
        self.assertEqual(r.received.disposition,D.GAP)
        self.assertEqual([(m.kind,m.reason,m.sequence) for m in feedbacks(r)],
                         [(K.ACK,R.NONE,3),(K.NACK,R.MISSING,1),(K.NACK,R.MISSING,2)])
        for packet,status in zip(r.feedback,(F.ACKNOWLEDGED,F.NEGATIVE,F.NEGATIVE)):
            self.assertEqual(x.on_feedback(packet,12).disposition,status)
        self.assertEqual(tuple(v.sequence for v in x.snapshot(12).pending),(1,2))
        for i in (1,0):
            r=y.on_data(p[i],13)
            self.assertEqual(x.on_feedback(r.feedback[0],14).disposition,F.ACKNOWLEDGED)
        self.assertEqual(r.received.message.indication.payload,data)
        self.assertEqual(x.snapshot(14).pending,())
        self.assertEqual(x.snapshot(14).received_nacks,2)

    def test_best_effort_has_no_ack_and_missing_best_effort_not_tracked(self):
        _,_,x,y=pair()
        lost=x.fragment(request(b"voice",policy=DeliveryPolicy.BEST_EFFORT),10)
        later=x.fragment(request(b"video",policy=DeliveryPolicy.BEST_EFFORT),11)
        result=y.on_data(later.packets[0],12)
        self.assertEqual(result.received.message.indication.payload,b"video")
        self.assertEqual(len(result.feedback),1)
        self.assertEqual(feedbacks(result)[0].reason,R.MISSING)
        self.assertEqual(x.on_feedback(result.feedback[0],13).disposition,F.UNMATCHED)
        self.assertEqual(x.snapshot(13).pending,())
        r=y.on_data(lost.packets[0],14)
        self.assertEqual(r.feedback,())
        self.assertEqual(r.received.message.indication.payload,b"voice")

    def test_capacity_nack_can_be_retried(self):
        _,_,x,y=pair(frag_config=FragmentationConfig(max_inflight_messages=1))
        one=x.fragment(request(bytes_of(40)),10)
        two=x.fragment(request(b"second"),11)
        r=y.on_data(one.packets[0],12)
        x.on_feedback(r.feedback[0],12)
        r=y.on_data(two.packets[0],13)
        self.assertEqual(r.received.disposition,D.CAPACITY_REJECTED)
        self.assertEqual(feedbacks(r)[0].reason,R.CAPACITY)
        self.assertEqual(x.on_feedback(r.feedback[0],13).disposition,F.NEGATIVE)
        self.assertEqual(tuple(v.sequence for v in x.snapshot(13).pending),(2,3))
        r=y.on_data(one.packets[1],14)
        x.on_feedback(r.feedback[0],14)
        r=y.on_data(two.packets[0],15)
        self.assertEqual(r.received.message.indication.payload,b"second")
        self.assertEqual(feedbacks(r)[0].kind,K.ACK)
        x.on_feedback(r.feedback[0],15)
        self.assertEqual(x.snapshot(15).pending,())

    def test_terminal_reassembly_nack_repeated_not_false_ack(self):
        a,b,x,y=pair()
        p=x.fragment(request(b"abc"),10).packets[0]
        env=SequencedFragment.from_packet(p)
        # Valid re-encoded MAC packet with wrong whole-SDU CRC.
        altered=replace(env,fragment=replace(env.fragment,sdu_crc32=0)).to_packet(
            11,22,p.stream_id,p.policy)
        r=y.on_data(altered,11)
        self.assertTrue(r.received.reassembly_rejected)
        self.assertIsNone(r.received.message)
        self.assertEqual(feedbacks(r)[0].reason,R.REASSEMBLY)
        # It is not correlated with the sender's real registered fingerprint.
        self.assertEqual(x.on_feedback(r.feedback[0],12).disposition,F.INVALID)
        dup=y.on_data(altered,13)
        self.assertEqual(dup.received.disposition,D.DUPLICATE)
        self.assertEqual(dup.feedback,r.feedback)
        self.assertEqual(feedbacks(dup)[0].kind,K.NACK)
        self.assertEqual(y.snapshot(13).sequencing.reassembly.checksum_failures,1)
        self.assertEqual(len(x.snapshot(13).pending),1)

    def test_valid_late_fragment_of_expired_message_not_acknowledged(self):
        frag_config=FragmentationConfig(reassembly_timeout_ns=10,recent_id_ttl_ns=100)
        _,_,x,y=pair(frag_config=frag_config)
        p=x.fragment(request(bytes_of(40)),10).packets
        first=y.on_data(p[0],11)
        x.on_feedback(first.feedback[0],11)
        self.assertEqual(y.snapshot(21).sequencing.reassembly.expired_messages,1)
        r=y.on_data(p[1],22)
        self.assertTrue(r.received.reassembly_rejected)
        self.assertIsNone(r.received.message)
        self.assertEqual(feedbacks(r)[0].reason,R.REASSEMBLY)
        self.assertEqual(x.on_feedback(r.feedback[0],23).disposition,F.NEGATIVE)
        dup=y.on_data(p[1],24)
        self.assertEqual(feedbacks(dup)[0].reason,R.REASSEMBLY)
        self.assertEqual(len(x.snapshot(24).pending),1)

    def test_bad_feedback_and_wrong_session_does_not_clear_pending(self):
        _,_,x,y=pair()
        p=x.fragment(request(b"hello"),10).packets[0]
        good=y.on_data(p,11).feedback[0]
        msg=FeedbackMessage.from_packet(good)
        for bad in (replace(msg,session_id=bytes(16)).to_packet(22,11),
                    msg.to_packet(33,11),msg.to_packet(22,33),
                    replace(msg,data_packet_id=msg.data_packet_id^1).to_packet(22,11),
                    replace(good,packet_id=0),p):
            self.assertEqual(x.on_feedback(bad,12).disposition,F.INVALID)
        unmatched=replace(msg,sequence=100).to_packet(22,11)
        self.assertEqual(x.on_feedback(unmatched,13).disposition,F.UNMATCHED)
        self.assertEqual(len(x.snapshot(13).pending),1)
        self.assertEqual(x.on_feedback(good,14).disposition,F.ACKNOWLEDGED)
        self.assertEqual(x.snapshot(14).invalid_feedback,6)
        self.assertEqual(x.snapshot(14).pending,())

    def test_pending_limit_and_explicit_abandon_without_sequence_skip(self):
        _,_,x,_=pair(config=FeedbackConfig(max_pending_packets=2))
        with self.assertRaises(BufferError):
            x.fragment(request(bytes_of(65)),10)
        one=x.fragment(request(bytes_of(40)),11)
        self.assertEqual((one.first_sequence,one.last_sequence),(1,2))
        with self.assertRaises(BufferError):
            x.fragment(request(b"more"),12)
        best=x.fragment(request(b"voice",policy=DeliveryPolicy.BEST_EFFORT),13)
        self.assertEqual(best.first_sequence,3)
        p=x.abandon(1,14)
        self.assertEqual(p.packet_id,one.packets[0].packet_id)
        self.assertIsNone(x.abandon(1,15))
        two=x.fragment(request(b"more"),16)
        self.assertEqual(two.first_sequence,4)
        self.assertEqual(x.snapshot(16).abandoned_packets,1)

    def test_gap_feedback_bound_stale_conflict_invalid_and_no_feedback_loop(self):
        _,_,x,y=pair(config=FeedbackConfig(max_gap_nacks=2),seq_config=SequencingConfig(4))
        packets=[x.fragment(request(bytes([i])),10+i).packets[0] for i in range(1,9)]
        r=y.on_data(packets[-1],20)
        self.assertEqual([(m.kind,m.sequence) for m in feedbacks(r)],[(K.ACK,8),(K.NACK,5),(K.NACK,6)])
        self.assertEqual(y.on_data(packets[0],21).received.disposition,D.STALE)
        self.assertEqual(y.on_data(packets[0],21).feedback,())
        env=SequencedFragment.from_packet(packets[-1])
        f=replace(env.fragment,payload=b"Z",sdu_crc32=zlib.crc32(b"Z"))
        conflict=replace(env,fragment=f).to_packet(11,22,1,DeliveryPolicy.RELIABLE)
        r2=y.on_data(conflict,22)
        self.assertEqual(r2.received.disposition,D.CONFLICT)
        self.assertEqual(r2.feedback,())
        invalid=y.on_data(r.feedback[0],23)
        self.assertEqual(invalid.received.disposition,D.INVALID)
        self.assertEqual(invalid.feedback,())
        self.assertEqual(y.snapshot(23).generated_nacks,2)

    def test_local_session_reset_and_previous_feedback_isolation(self):
        a,b,x,y=pair()
        p=x.fragment(request(bytes_of(40)),10).packets
        old=y.on_data(p[0],11).feedback[0]
        with self.assertRaises(ValueError):
            FeedbackEndpoint(a)
        a.reset(12)
        b.reset(12)
        self.assertEqual(x.on_feedback(old,13).disposition,F.CLOSED)
        self.assertEqual(x.snapshot(13).cancelled_packets,2)
        self.assertEqual(y.on_data(p[1],14).received.disposition,D.CLOSED)
        self.assertEqual(y.on_data(p[1],14).feedback,())
        establish(a,b,20)
        new_x=FeedbackEndpoint(a)
        new_y=FeedbackEndpoint(b)
        batch=new_x.fragment(request(b"fresh"),25)
        self.assertEqual(batch.first_sequence,1)
        self.assertEqual(new_x.on_feedback(old,26).disposition,F.INVALID)
        result=new_y.on_data(batch.packets[0],27)
        self.assertEqual(new_x.on_feedback(result.feedback[0],28).disposition,F.ACKNOWLEDGED)
        self.assertEqual(new_x.snapshot(28).pending,())

    def test_config_guards_and_zero_gap_nacks(self):
        for kwargs in (dict(max_pending_packets=0),dict(max_pending_packets=65537),
                       dict(max_gap_nacks=-1),dict(max_gap_nacks=257),
                       dict(max_gap_nacks=True)):
            with self.assertRaises(ValueError):
                FeedbackConfig(**kwargs)
        a,b=endpoints()
        with self.assertRaises(ValueError):
            FeedbackEndpoint(a)
        _,_,x,y=pair(config=FeedbackConfig(max_gap_nacks=0))
        p=x.fragment(request(bytes_of(40)),10).packets
        r=y.on_data(p[1],11)
        self.assertEqual(r.received.disposition,D.GAP)
        self.assertEqual(len(r.feedback),1)
        self.assertEqual(feedbacks(r)[0].kind,K.ACK)
        with self.assertRaisesRegex(ValueError,"backwards"):
            y.snapshot(10)

    def test_real_bidirectional_ofdm_feedback_packets(self):
        a,b,x,y=pair()
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}
        i=0
        def transport(packet):
            nonlocal i
            tx=ports[packet.source].encode(packet,i,"QPSK","repetition")
            iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=950+i).apply(tx)
            batch=ports[packet.destination].receive(iq,.001,i+10)
            i+=1
            self.assertEqual(len(batch.accepted),1)
            self.assertEqual(batch.accepted[0].packet,packet)
            return batch.accepted[0].packet

        for sender,receiver,payload in ((x,y,bytes_of(70)),(y,x,b"voice"*13)):
            batch=sender.fragment(request(payload),10+i)
            for p in reversed(batch.packets):
                r=receiver.on_data(transport(p),10+i)
                for response in r.feedback:
                    event=sender.on_feedback(transport(response),10+i)
                    self.assertIn(event.disposition,(F.ACKNOWLEDGED,F.NEGATIVE))
            self.assertEqual(r.received.message.indication.payload,payload)
            self.assertEqual(sender.snapshot(10+i).pending,())


if __name__=="__main__":
    unittest.main()
