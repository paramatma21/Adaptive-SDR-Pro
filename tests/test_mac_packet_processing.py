"""Phase 9.18 invariants for the optimized packet hot paths."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from adaptive_sdr.mac.architecture import DeliveryPolicy as DP, ServiceRequest
from adaptive_sdr.mac.fragmentation import DataFragment, FragmentationEndpoint
from adaptive_sdr.mac.packet import MacPacketCodec
from adaptive_sdr.mac.sequencing import (
    SequencedFragment, SequencedFragmentationEndpoint, SequenceDisposition as SD,
    SEQUENCE_HEADER_BYTES,
)
from adaptive_sdr.mac.transmission_queue import TxItem
from test_mac_sequencing import endpoints, establish
from test_mac_qos import pair, complete


def connection_pair(mtu=512):
    a,b=endpoints(mtu,mtu)
    establish(a,b)
    return a,b


class TestPacketProcessing(unittest.TestCase):
    def test_transmit_wire_equivalence_to_original_layered_encoding(self):
        a,b=connection_pair()
        c,d=connection_pair()
        fast=SequencedFragmentationEndpoint(a)
        reference=FragmentationEndpoint(c,reserved_overhead_bytes=SEQUENCE_HEADER_BYTES)
        codec=MacPacketCodec(a.limits)
        seq=0
        for idx,(size,policy) in enumerate(((1,DP.RELIABLE),(fast.fragment_payload_bytes,DP.BEST_EFFORT),
                (fast.fragment_payload_bytes+1,DP.RELIABLE),(12345,DP.BEST_EFFORT)),1):
            req=ServiceRequest(idx,idx,bytes(i%251 for i in range(size)),policy,4+idx)
            slow=reference.fragment(req,4+idx)
            expected=tuple(SequencedFragment(seq+1+i,DataFragment.from_packet(p)).to_packet(
                p.source,p.destination,p.stream_id,p.policy) for i,p in enumerate(slow.packets))
            # A sequenced TX never constructs synthetic inner MAC packets.
            with patch.object(DataFragment,'to_packet',side_effect=AssertionError('redundant inner packet')):
                result=fast.fragment(req,4+idx)
            self.assertEqual(result.message_id,slow.message_id)
            self.assertEqual(result.first_sequence,seq+1)
            self.assertEqual(tuple(map(codec.encode,result.packets)),tuple(map(codec.encode,expected)))
            seq+=len(expected)
            self.assertEqual(result.last_sequence,seq)

    def test_receive_single_validated_envelope_and_out_of_order_reassembly(self):
        a,b=connection_pair()
        tx,rx=SequencedFragmentationEndpoint(a),SequencedFragmentationEndpoint(b)
        data=bytes(i%251 for i in range(tx.fragment_payload_bytes*3+11))
        batch=tx.fragment(ServiceRequest(1,1,data,DP.RELIABLE,4),4)
        order=(2,0,2,3,1)
        delivered=[]
        with patch.object(DataFragment,'decode',wraps=DataFragment.decode) as parse, \
             patch.object(DataFragment,'to_packet',side_effect=AssertionError('redundant inner packet')):
            for i,index in enumerate(order,5):
                result=rx.on_packet(batch.packets[index],i)
                if result.message is not None: delivered.append(result.message.indication.payload)
                if i==7: self.assertEqual(result.disposition,SD.DUPLICATE)
            self.assertEqual(parse.call_count,len(order))
        self.assertEqual(delivered,[data])
        self.assertEqual(rx.snapshot(10).reassembly.completed_messages,1)

    def test_new_receive_path_retains_identity_address_geometry_mtu_checks(self):
        a,b=connection_pair(128)
        tx,rx=SequencedFragmentationEndpoint(a),SequencedFragmentationEndpoint(b)
        data=b'x'*(tx.fragment_payload_bytes+2)
        good=tx.fragment(ServiceRequest(1,1,data,DP.RELIABLE,4),4).packets[0]
        env=SequencedFragment.from_packet(good)
        f=env.fragment
        invalid=(
            replace(good,packet_id=good.packet_id^1),
            env.to_packet(33,22,1,DP.RELIABLE),
            env.to_packet(11,33,1,DP.RELIABLE),
            SequencedFragment(env.sequence,replace(f,session_id=b'x'*16)).to_packet(11,22,1,DP.RELIABLE),
            SequencedFragment(env.sequence,replace(f,offset=1)).to_packet(11,22,1,DP.RELIABLE),
            SequencedFragment(env.sequence,replace(f,payload=f.payload[:-1])).to_packet(11,22,1,DP.RELIABLE),
            SequencedFragment(env.sequence,replace(f,total_bytes=len(data)+100,payload=f.payload+b'x')).to_packet(11,22,1,DP.RELIABLE),
        )
        for i,pkt in enumerate(invalid,5):
            self.assertEqual(rx.on_packet(pkt,i).disposition,SD.INVALID)
        s=rx.snapshot(15)
        self.assertEqual(s.invalid_packets,len(invalid))
        self.assertEqual(s.reassembly.inflight_messages,0)
        self.assertEqual(s.window.highest_seen,0)
        self.assertEqual(rx.on_packet(good,16).disposition,SD.IN_ORDER)

    def test_queue_validates_new_items_but_reuses_verified_sequence(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        data=b'a'*(aa.fragment_payload_bytes*2)
        sub=aa.submit(ServiceRequest(1,4,data,DP.RELIABLE,4),4)
        packets=sub.update.new_packets
        with patch.object(SequencedFragment,'from_packet',wraps=SequencedFragment.from_packet) as parse:
            self.assertTrue(qa.enqueue_update(sub.update,4).accepted)
            initial=qa.snapshot(4)
            self.assertEqual(parse.call_count,len(packets))
            for now in range(5,15):
                self.assertEqual(qa.snapshot(now).queued_bytes,initial.queued_bytes)
            self.assertEqual(parse.call_count,len(packets))
            lease=qa.prepare_next(1,15)
            self.assertEqual(qa.snapshot(15).occupied_bytes,initial.occupied_bytes)
            rr=lease.adaptive.burst.reservation
            self.assertTrue(qa.eligible(lease.lease_id,rr.start_ns))
            end=complete(qa,lease)
            self.assertEqual(parse.call_count,len(packets))
            self.assertEqual(qa.snapshot(end).queued_bytes,packets[1].wire_size)
            qa.enqueue([TxItem(packets[1])],end)
            self.assertEqual(parse.call_count,len(packets)+1)
            with self.assertRaises(ValueError):
                qa.enqueue([TxItem(replace(packets[1],packet_id=packets[1].packet_id^1))],end)
            self.assertEqual(qa.snapshot(end).queued_packets,1)
            qa.enqueue_update(aa.cancel(sub.message_id,end),end)
            self.assertEqual(qa.snapshot(end).occupied_bytes,0)


if __name__=='__main__': unittest.main()
