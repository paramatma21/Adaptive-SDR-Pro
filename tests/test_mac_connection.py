from dataclasses import replace
from collections import deque
import unittest

from adaptive_sdr.mac.architecture import MacLimits, DeliveryPolicy
from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.connection import (
    ConnectionConfig, ConnectionEndpoint, ConnectionRole, ConnectionState,
    HandshakeKind, HandshakeMessage, HANDSHAKE_BODY_BYTES, HANDSHAKE_PDU_BYTES)
from adaptive_sdr.mac.packet import MacPacket, MacPacketCodec, PacketKind
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def endpoints(timeout=100, attempts=5, a_limit=1024, b_limit=512,
              a_nonces=(101, 102), b_nonces=(201, 202)):
    config = ConnectionConfig(timeout, attempts)
    a = ConnectionEndpoint(11, 22, ConnectionRole.INITIATOR,
                           MacLimits(max_pdu_bytes=a_limit), config, iter(a_nonces).__next__)
    b = ConnectionEndpoint(22, 11, ConnectionRole.RESPONDER,
                           MacLimits(max_pdu_bytes=b_limit), config, iter(b_nonces).__next__)
    return a, b


def complete(a, b, at=0):
    req = a.start(at)
    response = b.on_packet(req, at+1)
    confirm = a.on_packet(response, at+2)
    ready = b.on_packet(confirm, at+3)
    a.on_packet(ready, at+4)
    return req, response, confirm, ready


class TestMacConnection(unittest.TestCase):
    def test_wire_codec_and_invalid_transcript_fields(self):
        request = HandshakeMessage(HandshakeKind.REQUEST, 1, 0, 1024, 0)
        expected = bytes.fromhex("41434f4e01010000000000000000000100000000000000000000040000000000")
        self.assertEqual(len(expected), HANDSHAKE_BODY_BYTES)
        self.assertEqual(request.encode(), expected)
        self.assertEqual(HandshakeMessage.decode(expected), request)
        packet = request.to_packet(11, 22)
        wire = MacPacketCodec().encode(packet)
        self.assertEqual(len(wire), HANDSHAKE_PDU_BYTES)
        self.assertEqual(HandshakeMessage.from_packet(MacPacketCodec().decode(wire)), request)
        self.assertEqual(request.to_packet(11, 22).packet_id, packet.packet_id)
        for b in (expected[:-1], expected+b"x", b"BAD!"+expected[4:],
                  expected[:4]+b"\x02"+expected[5:], expected[:7]+b"\x01"+expected[8:]):
            with self.subTest(body=b), self.assertRaises(ValueError):
                HandshakeMessage.decode(b)
        for p in (replace(packet, stream_id=1), replace(packet, packet_id=1),
                  replace(packet, policy=DeliveryPolicy.RELIABLE)):
            with self.subTest(packet=p), self.assertRaises(ValueError):
                HandshakeMessage.from_packet(p)
        for fields in (dict(initiator_nonce=0), dict(responder_nonce=2),
                       dict(agreed_pdu_bytes=512), dict(offered_pdu_bytes=10)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(request, **fields)
        with self.assertRaises(ValueError):
            HandshakeMessage(HandshakeKind.RESPONSE, 1, 2, 128, 129)

    def test_four_way_session_and_pdu_negotiation(self):
        a,b=endpoints()
        req=a.start(0)
        self.assertIsNone(a.session)
        response=b.on_packet(req,1)
        self.assertIsNone(b.session)
        confirm=a.on_packet(response,2)
        self.assertIsNone(a.session)
        self.assertEqual(a.state,ConnectionState.WAIT_READY)
        ready=b.on_packet(confirm,3)
        self.assertEqual(b.state,ConnectionState.ESTABLISHED)
        self.assertIsNone(a.session)
        self.assertIsNone(a.on_packet(ready,4))
        self.assertEqual(a.state,ConnectionState.ESTABLISHED)
        self.assertEqual(a.session,b.session)
        self.assertEqual(len(a.session.session_id),32)
        self.assertEqual(a.session.agreed_pdu_bytes,512)
        self.assertEqual(a.sent_counts,{"REQUEST":1,"CONFIRM":1})
        self.assertEqual(b.sent_counts,{"RESPONSE":1,"READY":1})
        self.assertIsNone(a.poll(10000))
        self.assertIsNone(b.poll(10000))

    def test_actual_four_control_packets_over_ofdm(self):
        a,b=endpoints(a_limit=768,b_limit=384)
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}
        managers={11:a,22:b}
        packet=a.start(0)
        trace=[]
        for i in range(4):
            sent=ports[packet.source].encode(packet,i,"QPSK","repetition")
            iq=WirelessChannel(sample_rate=4e6,snr_db=35,seed=20+i).apply(sent)
            batch=ports[packet.destination].receive(iq,.001,200+i)
            self.assertEqual(len(batch.accepted),1)
            received=batch.accepted[0].packet
            self.assertEqual(received,packet)
            trace.append(HandshakeMessage.from_packet(received).kind)
            packet=managers[packet.destination].on_packet(received,(i+1)*5)
        self.assertIsNone(packet)
        self.assertEqual(trace,list(HandshakeKind))
        self.assertEqual(a.session,b.session)
        self.assertEqual(a.session.agreed_pdu_bytes,384)

    def test_each_single_lost_control_recovers(self):
        for dropped_kind in HandshakeKind:
            with self.subTest(dropped_kind=dropped_kind):
                a,b=endpoints()
                managers={11:a,22:b}
                codec=MacPacketCodec()
                q=deque([a.start(0)])
                dropped=False
                for t in range(0,1200,10):
                    while q:
                        packet=q.popleft()
                        p=codec.decode(codec.encode(packet))
                        if not dropped and HandshakeMessage.from_packet(p).kind==dropped_kind:
                            dropped=True
                            continue
                        reply=managers[p.destination].on_packet(p,t)
                        if reply is not None:
                            q.append(reply)
                    if a.session and b.session:
                        break
                    for ep in (a,b):
                        retry=ep.poll(t)
                        if retry is not None:
                            q.append(retry)
                self.assertTrue(dropped)
                self.assertIsNotNone(a.session)
                self.assertEqual(a.session,b.session)
                self.assertGreater(sum(a.sent_counts.values())+sum(b.sent_counts.values()),4)

    def test_bounded_timeout_for_initiator_and_responder(self):
        a,b=endpoints(attempts=2)
        first=a.start(0)
        self.assertIsNone(a.poll(99))
        self.assertEqual(a.poll(100),first)
        self.assertIsNone(a.poll(200))
        self.assertEqual(a.state,ConnectionState.FAILED)
        self.assertIsNone(a.session)
        self.assertIn("exhausted",a.failure_reason)
        self.assertEqual(a.sent_counts,{"REQUEST":2})
        response=b.on_packet(first,0)
        self.assertEqual(b.poll(100), response)
        self.assertIsNone(b.poll(200))
        self.assertEqual(b.state,ConnectionState.FAILED)
        self.assertIsNone(b.session)
        self.assertIsNone(a.on_packet(response,201))
        self.assertIsNone(a.poll(1000))

    def test_lost_all_ready_does_not_falsely_establish_initiator(self):
        a,b=endpoints(attempts=2)
        request=a.start(0)
        response=b.on_packet(request,1)
        confirm=a.on_packet(response,2)
        self.assertIsNotNone(b.on_packet(confirm,3)) # lost READY
        self.assertEqual(a.poll(102),confirm)
        self.assertIsNotNone(b.on_packet(confirm,103)) # lost READY again
        self.assertIsNone(a.poll(202))
        self.assertEqual(a.state,ConnectionState.FAILED)
        self.assertIsNone(a.session)
        self.assertEqual(b.state,ConnectionState.ESTABLISHED)
        self.assertIsNone(b.on_packet(confirm,203))
        self.assertEqual(b.sent_counts,{"RESPONSE":1,"READY":2})

    def test_foreign_stale_and_wrong_stage_ignored(self):
        a,b=endpoints()
        req=a.start(0)
        response=b.on_packet(req,1)
        msg=HandshakeMessage.from_packet(response)
        old=replace(msg,initiator_nonce=999).to_packet(22,11)
        wrong_peer=msg.to_packet(33,11)
        premature=replace(msg,kind=HandshakeKind.READY).to_packet(22,11)
        for p in (old,wrong_peer,premature):
            self.assertIsNone(a.on_packet(p,2))
            self.assertEqual(a.state,ConnectionState.WAIT_RESPONSE)
        confirm=a.on_packet(response,3)
        changed=replace(HandshakeMessage.from_packet(confirm),agreed_pdu_bytes=256).to_packet(11,22)
        self.assertIsNone(b.on_packet(changed,4))
        self.assertEqual(b.state,ConnectionState.WAIT_CONFIRM)
        ready=b.on_packet(confirm,5)
        a.on_packet(ready,6)
        sid=a.session.session_id
        self.assertIsNone(b.on_packet(req,7))
        self.assertEqual(b.session.session_id,sid)
        # An exact final duplicate is paced and does not reopen the session.
        self.assertIsNone(b.on_packet(confirm,8))
        self.assertEqual(b.on_packet(confirm,105),ready)
        self.assertEqual(b.session.session_id,sid)

    def test_explicit_local_reset_and_fresh_session(self):
        a,b=endpoints()
        _,old_response,_,old_ready=complete(a,b)
        old_id=a.session.session_id
        a.reset(10)
        b.reset(10)
        req=a.start(11)
        self.assertIsNone(a.on_packet(old_response,12))
        self.assertIsNone(a.on_packet(old_ready,13))
        resp=b.on_packet(req,14)
        confirm=a.on_packet(resp,15)
        ready=b.on_packet(confirm,16)
        a.on_packet(ready,17)
        self.assertEqual(a.session,b.session)
        self.assertNotEqual(old_id,a.session.session_id)

    def test_validation_and_monotonic_deadlines(self):
        for cfg in ((0,5),(10,0),(10,257),(True,5)):
            with self.subTest(cfg=cfg),self.assertRaises(ValueError):
                ConnectionConfig(*cfg)
        with self.assertRaises(ValueError):
            endpoints(a_limit=HANDSHAKE_PDU_BYTES-1)
        a,b=endpoints()
        with self.assertRaises(ValueError):
            b.start(0)
        a.start(10)
        with self.assertRaisesRegex(ValueError,"backwards"):
            a.poll(9)
        with self.assertRaises(ValueError):
            a.start(11)
        with self.assertRaises(ValueError):
            ConnectionEndpoint(11,11,ConnectionRole.INITIATOR)
        repeated,_=endpoints(a_nonces=(9,9))
        repeated.start(0)
        repeated.reset(1)
        with self.assertRaisesRegex(ValueError,"repeated"):
            repeated.start(2)


if __name__=="__main__":
    unittest.main()
