from dataclasses import replace
import random
import unittest
import zlib

from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest, UINT64_MAX
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.fragmentation import DataFragment, FragmentationConfig, FragmentationEndpoint
from adaptive_sdr.mac.packet import MacPacketCodec, MacPacketError
from adaptive_sdr.mac.sequencing import (
    SequencedFragment, SequencedFragmentationEndpoint, SequenceDisposition as D,
    SequencingConfig, SequenceWindow, SEQUENCE_HEADER_BYTES, SEQUENCED_OVERHEAD_BYTES,
    MIN_SEQUENCED_PDU_BYTES, MAX_OBSERVATION_WINDOW)
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def endpoints(limit_a=160,limit_b=128):
    a=ConnectionEndpoint(11,22,ConnectionRole.INITIATOR,MacLimits(max_pdu_bytes=limit_a),
                         nonce_factory=iter((100,101)).__next__)
    b=ConnectionEndpoint(22,11,ConnectionRole.RESPONDER,MacLimits(max_pdu_bytes=limit_b),
                         nonce_factory=iter((200,201)).__next__)
    return a,b


def establish(a,b,t=0):
    req=a.start(t)
    res=b.on_packet(req,t+1)
    conf=a.on_packet(res,t+2)
    ready=b.on_packet(conf,t+3)
    a.on_packet(ready,t+4)


def pair(config=None,fragmentation_config=None,**kwargs):
    a,b=endpoints(**kwargs)
    establish(a,b)
    return (a,b,SequencedFragmentationEndpoint(a,config,fragmentation_config),
            SequencedFragmentationEndpoint(b,config,fragmentation_config))


def request(data,stream=1,rid=10,policy=DeliveryPolicy.RELIABLE):
    return ServiceRequest(rid,stream,data,policy,5)


def bytes_of(n):
    return bytes(i%251 for i in range(n))


class TestMacSequencing(unittest.TestCase):
    def test_wire_format_and_packet_validation(self):
        f=DataFragment(bytes(range(16)),1,3,0,zlib.crc32(b"abc"),b"abc")
        env=SequencedFragment(7,f)
        golden=bytes.fromhex("41534551010000000000000000000007")+f.encode()
        self.assertEqual(env.encode(),golden)
        self.assertEqual(SEQUENCE_HEADER_BYTES,16)
        self.assertEqual(SEQUENCED_OVERHEAD_BYTES,96)
        self.assertEqual(SequencedFragment.decode(golden),env)
        p=env.to_packet(11,22,3,DeliveryPolicy.RELIABLE)
        codec=MacPacketCodec()
        wire=codec.encode(p)
        self.assertEqual(len(wire),99)
        self.assertEqual(SequencedFragment.from_packet(codec.decode(wire)),env)
        self.assertEqual(env.inner_packet(p),f.to_packet(11,22,3,DeliveryPolicy.RELIABLE))
        for body in (golden[:16],b"BAD!"+golden[4:],golden[:4]+b"\x02"+golden[5:],
                     golden[:5]+b"\x01"+golden[6:],golden[:7]+b"\x01"+golden[8:],
                     golden[:8]+bytes(8)+golden[16:]):
            with self.assertRaises(ValueError):
                SequencedFragment.decode(body)
        with self.assertRaises(ValueError):
            SequencedFragment.from_packet(replace(p,stream_id=4))
        with self.assertRaises(MacPacketError):
            codec.decode(wire[:-1]+bytes([wire[-1]^1]))
        for seq in (-1,0,True,UINT64_MAX+1):
            with self.assertRaises(ValueError):
                SequencedFragment(seq,f)

    def test_window_order_gaps_duplicates_conflicts_and_prefix(self):
        w=SequenceWindow(SequencingConfig(8))
        self.assertEqual(w.snapshot().missing_ranges,())
        self.assertEqual(w.observe(1,101),D.IN_ORDER)
        self.assertEqual(w.observe(4,104),D.GAP)
        s=w.snapshot()
        self.assertEqual(s.missing_ranges,((2,3),))
        self.assertEqual(s.contiguous_through,1)
        self.assertEqual(w.observe(3,103),D.OUT_OF_ORDER)
        self.assertEqual(w.observe(3,103),D.DUPLICATE)
        self.assertEqual(w.observe(3,999),D.CONFLICT)
        self.assertEqual(w.observe(2,102),D.OUT_OF_ORDER)
        s=w.snapshot()
        self.assertEqual(s.missing_ranges,())
        self.assertEqual(s.contiguous_through,4)
        self.assertEqual(s.unique_packets,4)
        self.assertEqual(s.reordered_packets,2)
        self.assertEqual(s.duplicates,1)
        self.assertEqual(s.conflicts,1)
        self.assertEqual(s.gap_arrivals,1)
        self.assertEqual(w.observe(5,105),D.IN_ORDER)
        self.assertEqual(w.snapshot().contiguous_through,5)

    def test_window_stale_and_large_jump_no_unbounded_allocation(self):
        w=SequenceWindow(SequencingConfig(4))
        w.observe(1,1)
        w.observe(4,4)
        w.observe(6,6)
        s=w.snapshot()
        self.assertEqual(s.retained_from,3)
        self.assertEqual(s.missing_ranges,((3,3),(5,5)))
        self.assertEqual(s.aged_out_missing,1)
        self.assertEqual(w.observe(2,2),D.STALE)
        self.assertEqual(w.observe(3,3),D.OUT_OF_ORDER)
        self.assertEqual(w.observe(UINT64_MAX,7),D.GAP)
        s=w.snapshot()
        self.assertEqual(s.retained_from,UINT64_MAX-3)
        self.assertEqual(s.retained_missing,3)
        self.assertEqual(s.aged_out_missing,UINT64_MAX-s.unique_packets-s.retained_missing)
        self.assertEqual(s.contiguous_through,1)
        self.assertEqual(w.observe(UINT64_MAX,7),D.DUPLICATE)

    def test_window_randomized_reference_model(self):
        rng=random.Random(437)
        for size in (1,2,7,32,64):
            w=SequenceWindow(SequencingConfig(size))
            seen={}
            high=0
            for _ in range(400):
                seq=rng.randint(max(1,high-size*2),max(1,high+size*2))
                pid=rng.randrange(6)
                floor=max(1,high-size+1)
                if seq<floor:
                    expected=D.STALE
                elif seq in seen:
                    expected=D.DUPLICATE if seen[seq]==pid else D.CONFLICT
                else:
                    expected=(D.IN_ORDER if seq==high+1 else
                              D.GAP if seq>high else D.OUT_OF_ORDER)
                self.assertEqual(w.classify(seq,pid),expected)
                self.assertEqual(w.observe(seq,pid),expected)
                if expected.is_new:
                    seen[seq]=pid
                    high=max(high,seq)
                s=w.snapshot()
                floor=max(1,high-size+1)
                missing={v for lo,hi in s.missing_ranges for v in range(lo,hi+1)}
                self.assertEqual(missing,set(range(floor,high+1))-seen.keys())
                self.assertEqual(s.aged_out_missing,floor-1-sum(v<floor for v in seen))
                self.assertEqual(s.unique_packets,len(seen))
                contiguous=0
                while contiguous+1 in seen:
                    contiguous+=1
                self.assertEqual(s.contiguous_through,contiguous)

    def test_sequence_assignment_across_messages_streams_and_independent_directions(self):
        a,b,x,y=pair()
        cap=128-SEQUENCED_OVERHEAD_BYTES
        self.assertEqual(x.fragment_payload_bytes,cap)
        p=x.fragment(request(bytes_of(2*cap+1),stream=7),10)
        q=x.fragment(request(b"text",stream=5,policy=DeliveryPolicy.BEST_EFFORT),11)
        r=y.fragment(request(b"reply"),12)
        self.assertEqual((p.first_sequence,p.last_sequence),(1,3))
        self.assertEqual((q.first_sequence,q.last_sequence),(4,4))
        self.assertEqual((r.first_sequence,r.last_sequence),(1,1))
        self.assertEqual((p.message_id,q.message_id),(1,2))
        for i,packet in enumerate(p.packets+q.packets,1):
            self.assertEqual(SequencedFragment.from_packet(packet).sequence,i)
            self.assertLessEqual(packet.wire_size,a.session.agreed_pdu_bytes)
        self.assertEqual(x.snapshot(12).last_generated_sequence,4)
        self.assertEqual(y.snapshot(12).last_generated_sequence,1)

    def test_out_of_order_fragments_and_gap_repair(self):
        _,_,x,y=pair()
        data=bytes_of(95)
        packets=x.fragment(request(data),10).packets
        first=y.on_packet(packets[2],11)
        self.assertEqual(first.disposition,D.GAP)
        self.assertIsNone(first.message)
        self.assertEqual(y.snapshot(11).window.missing_ranges,((1,2),))
        second=y.on_packet(packets[0],12)
        self.assertEqual(second.disposition,D.OUT_OF_ORDER)
        self.assertIsNone(second.message)
        self.assertEqual(y.on_packet(packets[0],13).disposition,D.DUPLICATE)
        result=y.on_packet(packets[1],14)
        self.assertEqual(result.disposition,D.OUT_OF_ORDER)
        self.assertEqual(result.message.indication.payload,data)
        self.assertEqual(y.snapshot(14).window.contiguous_through,3)
        self.assertEqual(y.snapshot(14).window.missing_ranges,())
        self.assertEqual(y.on_packet(packets[2],15).disposition,D.DUPLICATE)
        self.assertEqual(y.snapshot(15).reassembly.completed_messages,1)

    def test_best_effort_later_message_not_blocked_by_gap(self):
        _,_,x,y=pair()
        lost=x.fragment(request(b"lost"),10)
        later=x.fragment(request(b"later",policy=DeliveryPolicy.BEST_EFFORT),11)
        r=y.on_packet(later.packets[0],12)
        self.assertEqual(r.disposition,D.GAP)
        self.assertEqual(r.message.indication.payload,b"later")
        self.assertEqual(y.snapshot(12).window.missing_ranges,((1,1),))
        self.assertEqual(y.snapshot(12).window.contiguous_through,0)
        self.assertEqual(y.on_packet(lost.packets[0],13).message.indication.payload,b"lost")
        self.assertEqual(y.snapshot(13).window.contiguous_through,2)

    def test_conflicting_sequence_and_invalid_packets_not_forwarded(self):
        _,_,x,y=pair()
        packet=x.fragment(request(b"one"),10).packets[0]
        env=SequencedFragment.from_packet(packet)
        r=y.on_packet(packet,11)
        self.assertEqual(r.message.indication.payload,b"one")
        changed=replace(env.fragment,payload=b"two",sdu_crc32=zlib.crc32(b"two"))
        conflict=replace(env,fragment=changed).to_packet(11,22,1,packet.policy)
        self.assertEqual(y.on_packet(conflict,12).disposition,D.CONFLICT)
        for bad in (env.to_packet(33,22,1,packet.policy),
                    env.to_packet(11,33,1,packet.policy),
                    replace(env,sequence=99,fragment=replace(env.fragment,session_id=bytes(16)))
                    .to_packet(11,22,1,packet.policy),
                    replace(packet,packet_id=0),
                    env.inner_packet(packet)):
            self.assertEqual(y.on_packet(bad,13).disposition,D.INVALID)
        s=y.snapshot(13)
        self.assertEqual(s.window.highest_seen,1)
        self.assertEqual(s.window.conflicts,1)
        self.assertEqual(s.invalid_packets,5)
        self.assertEqual(s.reassembly.completed_messages,1)
        with self.assertRaisesRegex(ValueError,"backwards"):
            y.snapshot(12)

    def test_capacity_rejection_allows_retry_same_sequence(self):
        config=FragmentationConfig(max_inflight_messages=1)
        _,_,x,y=pair(fragmentation_config=config)
        first=x.fragment(request(bytes_of(40)),10)
        second=x.fragment(request(b"second"),11)
        self.assertEqual(y.on_packet(first.packets[0],12).disposition,D.IN_ORDER)
        denied=y.on_packet(second.packets[0],13)
        self.assertEqual(denied.disposition,D.CAPACITY_REJECTED)
        self.assertTrue(denied.reassembly_rejected)
        self.assertEqual(y.snapshot(13).window.highest_seen,1)
        self.assertIsNotNone(y.on_packet(first.packets[1],14).message)
        accepted=y.on_packet(second.packets[0],15)
        self.assertEqual(accepted.disposition,D.IN_ORDER)
        self.assertEqual(accepted.message.indication.payload,b"second")
        self.assertEqual(y.snapshot(15).capacity_rejections,1)

    def test_old_packets_after_recent_id_expiry_still_filtered(self):
        config=FragmentationConfig(recent_id_ttl_ns=2,recent_id_limit=1)
        _,_,x,y=pair(config=SequencingConfig(2),fragmentation_config=config)
        first=x.fragment(request(b"one"),10).packets[0]
        self.assertIsNotNone(y.on_packet(first,11).message)
        self.assertEqual(y.snapshot(13).reassembly.recent_ids,0)
        self.assertEqual(y.on_packet(first,13).disposition,D.DUPLICATE)
        for t in (14,15):
            p=x.fragment(request(b"later"),t).packets[0]
            self.assertIsNotNone(y.on_packet(p,t).message)
        self.assertEqual(y.on_packet(first,16).disposition,D.STALE)
        self.assertEqual(y.snapshot(16).reassembly.completed_messages,3)

    def test_local_reset_and_mixed_session_isolation(self):
        a,b,x,y=pair()
        packets=x.fragment(request(bytes_of(40)),10).packets
        y.on_packet(packets[0],11)
        with self.assertRaises(ValueError):
            SequencedFragmentationEndpoint(a)
        a.reset(12)
        b.reset(12)
        self.assertEqual(y.on_packet(packets[1],13).disposition,D.CLOSED)
        s=y.snapshot(13)
        self.assertFalse(s.active)
        self.assertEqual(s.reassembly.cancelled_messages,1)
        with self.assertRaises(ValueError):
            x.fragment(request(b"closed"),14)
        establish(a,b,20)
        new_x=SequencedFragmentationEndpoint(a)
        new_y=SequencedFragmentationEndpoint(b)
        p=new_x.fragment(request(b"new"),25)
        self.assertEqual(p.first_sequence,1)
        self.assertEqual(new_y.on_packet(packets[0],26).disposition,D.INVALID)
        self.assertEqual(new_y.on_packet(p.packets[0],27).message.indication.payload,b"new")

    def test_config_and_minimum_mtu_preserve_existing_mode(self):
        for size in (0,-1,True,MAX_OBSERVATION_WINDOW+1):
            with self.assertRaises(ValueError):
                SequencingConfig(size)
        a,b=endpoints(limit_a=96,limit_b=96)
        with self.assertRaises(ValueError):
            SequencedFragmentationEndpoint(a)
        establish(a,b)
        with self.assertRaisesRegex(ValueError,"too small"):
            SequencedFragmentationEndpoint(a)
        legacy=FragmentationEndpoint(a)
        batch=legacy.fragment(request(b"legacy"),10)
        self.assertEqual(len(batch.packets),1)
        self.assertEqual(DataFragment.from_packet(batch.packets[0]).payload,b"legacy")
        _,_,x,y=pair(limit_a=MIN_SEQUENCED_PDU_BYTES,limit_b=MIN_SEQUENCED_PDU_BYTES)
        p=x.fragment(request(b"abc"),10)
        self.assertEqual(len(p.packets),3)
        self.assertTrue(all(v.wire_size==MIN_SEQUENCED_PDU_BYTES for v in p.packets))
        for packet in p.packets[:-1]:
            self.assertIsNone(y.on_packet(packet,11).message)
        self.assertEqual(y.on_packet(p.packets[-1],11).message.indication.payload,b"abc")

    def test_sequence_exhaustion_rejects_without_wrap(self):
        _,_,x,_=pair()
        x._last_tx_sequence=UINT64_MAX-1
        with self.assertRaises(OverflowError):
            x.fragment(request(bytes_of(33)),10)
        batch=x.fragment(request(b"last"),11)
        self.assertEqual(batch.first_sequence,UINT64_MAX)
        self.assertEqual(batch.message_id,1)
        with self.assertRaises(OverflowError):
            x.fragment(request(b"overflow"),12)

    def test_megabyte_reverse_order_and_mtu(self):
        _,_,x,y=pair(limit_a=1024,limit_b=1024)
        data=bytes_of(1_048_576)
        batch=x.fragment(request(data),10)
        self.assertGreater(len(batch.packets),1000)
        self.assertTrue(all(p.wire_size<=1024 for p in batch.packets))
        for p in reversed(batch.packets):
            r=y.on_packet(p,11)
        self.assertEqual(r.message.indication.payload,data)
        s=y.snapshot(12)
        self.assertEqual(s.window.contiguous_through,len(batch.packets))
        self.assertEqual(s.window.missing_ranges,())

    def test_bidirectional_sequenced_fragments_over_actual_ofdm(self):
        a,b,x,y=pair()
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}
        seq=0
        for sender,receiver,data in ((x,y,bytes_of(100)),(y,x,b"voice"*19)):
            batch=sender.fragment(request(data),10+seq)
            for packet in reversed(batch.packets):
                tx=ports[packet.source].encode(packet,seq,"QPSK","repetition")
                iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=813+seq).apply(tx)
                rx=ports[packet.destination].receive(iq,.001,11+seq)
                self.assertEqual(len(rx.accepted),1)
                r=receiver.on_packet(rx.accepted[0].packet,11+seq)
                seq+=1
            self.assertEqual(r.message.indication.payload,data)
            self.assertEqual(receiver.snapshot(10+seq).window.missing_ranges,())


if __name__=="__main__":
    unittest.main()
