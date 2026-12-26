from dataclasses import replace
import unittest
import zlib

from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.fragmentation import (
    DataFragment, FragmentationConfig, FragmentationEndpoint, FRAGMENT_HEADER_BYTES,
    FRAGMENT_OVERHEAD_BYTES, MIN_FRAGMENT_PDU_BYTES)
from adaptive_sdr.mac.packet import MacPacketCodec, MacPacketError
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def endpoints(limit_a=160,limit_b=128,max_a=1_048_576,max_b=1_048_576):
    a=ConnectionEndpoint(11,22,ConnectionRole.INITIATOR,MacLimits(max_a,limit_a),
                         nonce_factory=iter((100,101)).__next__)
    b=ConnectionEndpoint(22,11,ConnectionRole.RESPONDER,MacLimits(max_b,limit_b),
                         nonce_factory=iter((200,201)).__next__)
    return a,b


def establish(a,b,t=0):
    req=a.start(t)
    res=b.on_packet(req,t+1)
    conf=a.on_packet(res,t+2)
    ready=b.on_packet(conf,t+3)
    a.on_packet(ready,t+4)


def pair(config_a=None,config_b=None,**kwargs):
    a,b=endpoints(**kwargs)
    establish(a,b)
    return a,b,FragmentationEndpoint(a,config_a),FragmentationEndpoint(b,config_b)


def request(payload,stream=7,policy=DeliveryPolicy.RELIABLE,rid=123,submitted=5):
    return ServiceRequest(rid,stream,payload,policy,submitted)


def bytes_of(n):
    return bytes(i%251 for i in range(n))


class TestMacFragmentation(unittest.TestCase):
    def test_wire_header_and_packet_validation(self):
        f=DataFragment(bytes(range(16)),1,3,0,zlib.crc32(b"abc"),b"abc")
        golden=bytes.fromhex(
            "4146524701000000000102030405060708090a0b0c0d0e0f"
            "00000000000000010000000300000000352441c2616263")
        self.assertEqual(f.encode(),golden)
        self.assertEqual(FRAGMENT_HEADER_BYTES,44)
        self.assertEqual(DataFragment.decode(golden),f)
        p=f.to_packet(11,22,7,DeliveryPolicy.RELIABLE)
        codec=MacPacketCodec()
        wire=codec.encode(p)
        self.assertEqual(len(wire),FRAGMENT_OVERHEAD_BYTES+3)
        self.assertEqual(DataFragment.from_packet(codec.decode(wire)),f)
        for body in (golden[:44],b"BAD!"+golden[4:],golden[:4]+b"\x02"+golden[5:],
                     golden[:5]+b"\x01"+golden[6:],golden[:7]+b"\x01"+golden[8:]):
            with self.assertRaises(ValueError):
                DataFragment.decode(body)
        for changes in (dict(message_id=0),dict(offset=1),dict(total_bytes=0),
                        dict(session_id=b"bad"),dict(payload=b""),dict(sdu_crc32=-1)):
            with self.assertRaises(ValueError):
                replace(f,**changes)
        with self.assertRaises(ValueError):
            DataFragment.from_packet(replace(p,stream_id=9))
        with self.assertRaises(MacPacketError):
            codec.decode(wire[:-1]+bytes([wire[-1]^1]))

    def test_mtu_boundaries_and_single_fragments(self):
        a,b,x,y=pair()
        cap=128-FRAGMENT_OVERHEAD_BYTES
        self.assertEqual(x.fragment_payload_bytes,cap)
        self.assertEqual(y.fragment_payload_bytes,cap)
        for i,n in enumerate((1,cap,cap+1,2*cap,2*cap+1)):
            t=10+i*10
            payload=bytes_of(n)
            batch=x.fragment(request(payload,rid=55),t)
            self.assertEqual(batch.request_id,55)
            self.assertEqual(batch.message_id,i+1)
            self.assertEqual(len(batch.packets),(n+cap-1)//cap)
            self.assertEqual(len({p.packet_id for p in batch.packets}),len(batch.packets))
            for p in batch.packets:
                self.assertLessEqual(p.wire_size,a.session.agreed_pdu_bytes)
                self.assertEqual(p.policy,DeliveryPolicy.RELIABLE)
            result=None
            for p in reversed(batch.packets):
                result=y.on_packet(p,t+1)
            self.assertEqual(result.indication.payload,payload)
            self.assertEqual(result.indication.stream_id,7)
            self.assertEqual(result.indication.received_ns,t+1)
            self.assertEqual(result.policy,DeliveryPolicy.RELIABLE)
            self.assertEqual(result.message_id,batch.message_id)
            self.assertEqual(y.snapshot(t+2).reserved_bytes,0)
        self.assertEqual(y.snapshot(60).completed_messages,5)

    def test_interleaved_out_of_order_and_duplicate_handling(self):
        _,_,x,y=pair()
        r1=request(bytes_of(140),stream=1)
        r2=request(b"voice"*20,stream=2,policy=DeliveryPolicy.BEST_EFFORT)
        a=x.fragment(r1,10).packets
        b=x.fragment(r2,11).packets
        self.assertIsNone(y.on_packet(a[-1],12))
        self.assertIsNone(y.on_packet(b[1],13))
        self.assertIsNone(y.on_packet(a[-1],14))
        s=y.snapshot(14)
        self.assertEqual(s.reserved_bytes,len(r1.payload)+len(r2.payload))
        self.assertEqual(s.buffered_bytes,44+48)
        self.assertEqual(s.duplicate_packets,1)
        self.assertIsNone(y.on_packet(a[0],15))
        self.assertIsNone(y.on_packet(b[0],16))
        r=y.on_packet(b[2],17)
        self.assertEqual(r.indication.payload,r2.payload)
        self.assertEqual(r.policy,DeliveryPolicy.BEST_EFFORT)
        r=y.on_packet(a[1],18)
        self.assertEqual(r.indication.payload,r1.payload)
        self.assertIsNone(y.on_packet(a[0],19))
        self.assertIsNone(y.on_packet(b[1],20))
        s=y.snapshot(20)
        self.assertEqual(s.completed_messages,2)
        self.assertEqual(s.duplicate_packets,3)
        self.assertEqual(s.inflight_messages,0)
        self.assertEqual(s.buffered_bytes,0)

    def test_conflicting_duplicate_and_inconsistent_metadata(self):
        _,_,x,y=pair()
        for i,change in enumerate(("payload","stream","total")):
            t=10+i*10
            packets=x.fragment(request(bytes_of(100)),t).packets
            p=packets[0]
            f=DataFragment.from_packet(p)
            self.assertIsNone(y.on_packet(p,t+1))
            if change=="payload":
                bad=replace(f,payload=b"X"*len(f.payload)).to_packet(11,22,7,p.policy)
            elif change=="stream":
                bad=f.to_packet(11,22,8,p.policy)
            else:
                bad=replace(f,total_bytes=f.total_bytes+1).to_packet(11,22,7,p.policy)
            self.assertIsNone(y.on_packet(bad,t+2))
            for remaining in packets[1:]:
                self.assertIsNone(y.on_packet(remaining,t+3))
            s=y.snapshot(t+3)
            self.assertEqual(s.conflicting_messages,i+1)
            self.assertEqual(s.reserved_bytes,0)
            self.assertEqual(s.completed_messages,0)

    def test_whole_sdu_checksum_rejects_wrong_content_even_with_valid_mac_crc(self):
        _,_,x,y=pair()
        packets=x.fragment(request(bytes_of(90)),10).packets
        p=packets[1]
        f=DataFragment.from_packet(p)
        bad=replace(f,payload=b"Z"*len(f.payload)).to_packet(11,22,7,p.policy)
        codec=MacPacketCodec()
        self.assertIsNone(y.on_packet(codec.decode(codec.encode(packets[0])),11))
        self.assertIsNone(y.on_packet(codec.decode(codec.encode(bad)),12))
        s=y.snapshot(12)
        self.assertEqual(s.checksum_failures,1)
        self.assertEqual(s.completed_messages,0)
        self.assertEqual(s.reserved_bytes,0)
        self.assertIsNone(y.on_packet(p,13))

    def test_capacity_limits_timeout_and_late_fragments(self):
        config=FragmentationConfig(max_inflight_messages=2,max_reserved_bytes=150,
                                   reassembly_timeout_ns=100,recent_id_ttl_ns=1000)
        _,_,x,y=pair(config_b=config)
        one=x.fragment(request(bytes_of(100)),10).packets
        two=x.fragment(request(bytes_of(60)),11).packets
        self.assertIsNone(y.on_packet(one[0],20))
        self.assertIsNone(y.on_packet(two[0],21))
        self.assertEqual(y.snapshot(21).capacity_rejections,1)
        self.assertIsNone(y.on_packet(one[0],119))
        self.assertEqual(y.snapshot(119).inflight_messages,1)
        s=y.snapshot(120)
        self.assertEqual(s.expired_messages,1)
        self.assertEqual(s.reserved_bytes,0)
        self.assertIsNone(y.on_packet(one[1],121))
        self.assertIsNone(y.on_packet(two[0],122))
        r=y.on_packet(two[1],123)
        self.assertEqual(r.indication.payload,bytes_of(60))
        self.assertEqual(y.snapshot(123).completed_messages,1)
        self.assertEqual(y.snapshot(123).duplicate_packets,2)
        with self.assertRaisesRegex(ValueError,"backwards"):
            y.snapshot(122)

    def test_inflight_message_count_and_fragment_limits(self):
        config=FragmentationConfig(max_fragments_per_message=2,max_inflight_messages=1)
        _,_,x,y=pair(config_a=config,config_b=config)
        with self.assertRaises(ValueError):
            x.fragment(request(bytes_of(97)),10)
        one=x.fragment(request(bytes_of(50)),11)
        self.assertEqual(one.message_id,1)
        two=x.fragment(request(bytes_of(51)),12)
        self.assertIsNone(y.on_packet(one.packets[0],13))
        self.assertIsNone(y.on_packet(two.packets[0],14))
        self.assertEqual(y.snapshot(14).capacity_rejections,1)
        self.assertIsNotNone(y.on_packet(one.packets[1],15))
        self.assertIsNone(y.on_packet(two.packets[0],16))
        self.assertIsNotNone(y.on_packet(two.packets[1],17))
        fresh=DataFragment.from_packet(two.packets[0])
        invalid=replace(fresh,message_id=3,total_bytes=150).to_packet(11,22,7,two.packets[0].policy)
        self.assertIsNone(y.on_packet(invalid,18))
        self.assertEqual(y.snapshot(18).inflight_messages,0)

    def test_malformed_noncanonical_and_foreign_are_rejected(self):
        _,_,x,y=pair(max_b=100)
        p=x.fragment(request(bytes_of(90)),10).packets[0]
        f=DataFragment.from_packet(p)
        for bad in (f.to_packet(33,22,7,p.policy),f.to_packet(11,33,7,p.policy),
                    replace(f,session_id=bytes(16)).to_packet(11,22,7,p.policy),
                    replace(f,offset=1).to_packet(11,22,7,p.policy),
                    replace(f,payload=f.payload[:-1]).to_packet(11,22,7,p.policy),
                    replace(f,total_bytes=101).to_packet(11,22,7,p.policy),
                    replace(p,packet_id=0)):
            self.assertIsNone(y.on_packet(bad,11))
        self.assertEqual(y.snapshot(11).rejected_packets,7)
        self.assertEqual(y.snapshot(11).reserved_bytes,0)
        self.assertIsNone(y.on_packet(p,12))
        self.assertEqual(y.snapshot(12).inflight_messages,1)

    def test_session_lifecycle_and_previous_session_isolation(self):
        a,b,x,y=pair()
        batch=x.fragment(request(bytes_of(100)),10)
        self.assertIsNone(y.on_packet(batch.packets[0],11))
        with self.assertRaises(ValueError):
            FragmentationEndpoint(a)
        a.reset(12)
        b.reset(12)
        self.assertFalse(x.snapshot(13).active)
        self.assertEqual(y.snapshot(13).cancelled_messages,1)
        self.assertEqual(y.snapshot(13).reserved_bytes,0)
        with self.assertRaises(ValueError):
            x.fragment(request(b"test"),14)
        establish(a,b,20)
        n=FragmentationEndpoint(a)
        m=FragmentationEndpoint(b)
        fresh=n.fragment(request(b"new session"),25)
        self.assertEqual(fresh.message_id,1)
        self.assertIsNone(m.on_packet(batch.packets[1],26))
        self.assertEqual(m.snapshot(26).rejected_packets,1)
        self.assertEqual(m.on_packet(fresh.packets[0],27).indication.payload,b"new session")
        self.assertFalse(y.snapshot(27).active)

    def test_config_limits_and_minimum_negotiated_pdu(self):
        for kwargs in (dict(max_fragments_per_message=0),dict(max_reserved_bytes=-1),
                       dict(max_inflight_messages=True),dict(recent_id_limit=0),
                       dict(reassembly_timeout_ns=0),dict(recent_id_ttl_ns=0)):
            with self.assertRaises(ValueError):
                FragmentationConfig(**kwargs)
        a,b=endpoints(limit_a=80,limit_b=80)
        with self.assertRaises(ValueError):
            FragmentationEndpoint(a)
        establish(a,b)
        with self.assertRaisesRegex(ValueError,"too small"):
            FragmentationEndpoint(a)
        _,_,x,y=pair(limit_a=MIN_FRAGMENT_PDU_BYTES,limit_b=MIN_FRAGMENT_PDU_BYTES,max_a=3)
        packets=x.fragment(request(b"abc"),10).packets
        self.assertEqual(len(packets),3)
        self.assertTrue(all(p.wire_size==MIN_FRAGMENT_PDU_BYTES for p in packets))
        for p in packets[:-1]:
            self.assertIsNone(y.on_packet(p,11))
        self.assertEqual(y.on_packet(packets[-1],12).indication.payload,b"abc")
        with self.assertRaises(ValueError):
            x.fragment(request(b"abcd"),13)
        with self.assertRaises(ValueError):
            x.fragment(request(b"a",submitted=20),14)

    def test_recent_cache_bound_and_expiration(self):
        config=FragmentationConfig(recent_id_limit=2,recent_id_ttl_ns=10)
        _,_,x,y=pair(config_b=config)
        for t in (10,11,12):
            p=x.fragment(request(b"a"),t).packets[0]
            self.assertIsNotNone(y.on_packet(p,t))
        self.assertEqual(y.snapshot(12).recent_ids,2)
        self.assertEqual(y.snapshot(21).recent_ids,1)
        self.assertEqual(y.snapshot(22).recent_ids,0)

    def test_megabyte_sdu_and_multiple_packet_ids(self):
        _,_,x,y=pair(limit_a=1024,limit_b=1024)
        payload=bytes_of(1_048_576)
        batch=x.fragment(request(payload),10)
        self.assertGreater(len(batch.packets),1000)
        self.assertEqual(len(set(p.packet_id for p in batch.packets)),len(batch.packets))
        result=None
        for p in reversed(batch.packets):
            result=y.on_packet(p,11)
        self.assertEqual(result.indication.payload,payload)
        self.assertEqual(y.snapshot(12).reserved_bytes,0)

    def test_bidirectional_fragmented_data_over_actual_ofdm(self):
        a,b,x,y=pair()
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}
        phy_sequence=0
        for sender,receiver,payload in ((x,y,bytes_of(105)),(y,x,b"audio"*23)):
            batch=sender.fragment(request(payload),10+phy_sequence)
            result=None
            for packet in reversed(batch.packets):
                tx=ports[packet.source].encode(packet,phy_sequence,"QPSK","repetition")
                iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=741+phy_sequence).apply(tx)
                batch_rx=ports[packet.destination].receive(iq,.001,11+phy_sequence)
                self.assertEqual(len(batch_rx.accepted),1)
                recovered=batch_rx.accepted[0].packet
                self.assertEqual(recovered,packet)
                result=receiver.on_packet(recovered,11+phy_sequence)
                phy_sequence+=1
            self.assertEqual(result.indication.payload,payload)


if __name__=="__main__":
    unittest.main()
