"""Two-peer floor arbitration, media gating, and MAC service integration."""
from dataclasses import replace
import random
import unittest

from adaptive_sdr.mac.architecture import ServiceIndication, DeliveryPolicy
from adaptive_sdr.mac.connection import ConnectionSession
from adaptive_sdr.mac.flow_control import FlowController, CreditDisposition, FlowDisposition, is_credit_feedback
from adaptive_sdr.mac.packet import PacketKind
from adaptive_sdr.mac.transmission_queue import TxItem
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from adaptive_sdr.mac.qos import TrafficClass
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, PCM16Frame, EncodedFrame, MediaKind, MediaCodec, MediaMacBudget,
)
from adaptive_sdr.multimedia.ptt import (
    PttController, PttConfig, PttControl, PttState as S, ControlKind as K,
    FloorToken, PttVoiceCodec, PttAudioUnit, PTT_CONTROL_BYTES,
)
from adaptive_sdr.multimedia.opus_codec import OpusEncoder, OpusDecoder, OpusUnavailable
from test_mac_qos import pair, complete

SESSION = ConnectionSession(11, 22, 101, 202, 512, 512)
FAST = PttConfig(request_timeout_ns=20, talk_timeout_ns=100,
                 retry_interval_ns=5, max_retries=3)


def controllers(config=FAST):
    return PttController(SESSION, 11, 0, config=config), PttController(SESSION, 22, 0, config=config)


def single(messages, kind=None):
    if kind is not None:
        messages = [m for m in messages if m.kind == kind]
    assert len(messages) == 1, messages
    return messages[0]


def frame(seq=0, capture=0, config=None):
    config = config or AudioConfig()
    return PCM16Frame(config, config.stamp(seq, capture), bytes(config.pcm_bytes))


class FakeCodec:
    def __init__(self):
        self.resets = self.encodes = self.decodes = 0

    def reset(self):
        self.resets += 1

    def encode(self, raw):
        self.encodes += 1
        return (EncodedFrame(MediaKind.AUDIO, MediaCodec.OPUS, raw.config, raw.stamp, b"fake"),)

    def decode(self, encoded):
        self.decodes += 1
        return (PCM16Frame(encoded.config, encoded.stamp, bytes(encoded.config.pcm_bytes)),)


class TestPtt(unittest.TestCase):
    def assert_exclusive(self, a, b, time):
        self.assertFalse(a.snapshot(time).transmit_allowed and b.snapshot(time).transmit_allowed)

    def grant_follower(self, a, b, start=1):
        req = single(b.press(start), K.REQUEST)
        self.assertFalse(b.snapshot(start).transmit_allowed)
        grant = single(a.receive(req, start+1), K.GRANT)
        ready = single(b.receive(grant, start+2), K.READY)
        a.receive(ready, start+3)
        self.assert_exclusive(a, b, start+3)
        return req.token

    def grant_coordinator(self, a, b, start=1):
        grant = single(a.press(start), K.GRANT)
        self.assertFalse(a.snapshot(start).transmit_allowed)
        ready = single(b.receive(grant, start+1), K.READY)
        a.receive(ready, start+2)
        self.assert_exclusive(a, b, start+2)
        return grant.token

    def test_control_wire_and_mac_request(self):
        a, b = controllers()
        msg = single(b.press(1))
        self.assertEqual(len(msg.encode()), PTT_CONTROL_BYTES)
        self.assertEqual(PttControl.decode(msg.encode()), msg)
        req = msg.request(MediaMacBudget(512), 42, 1)
        self.assertEqual((req.stream_id, req.policy), (3, DeliveryPolicy.RELIABLE))
        self.assertEqual(req.request_id, 42)
        self.assertEqual(req.payload, msg.encode())
        for payload in (b"", msg.encode()[:-1], b"TEST"+msg.encode()[4:],
                        msg.encode()[:4]+b"\x02"+msg.encode()[5:],
                        msg.encode()[:6]+b"\x01"+msg.encode()[7:]):
            with self.assertRaises(ValueError):
                PttControl.decode(payload)
        with self.assertRaises(ValueError):
            FloorToken(11, 0)
        with self.assertRaises(ValueError):
            PttConfig(retry_interval_ns=20, request_timeout_ns=10)

    def test_follower_grant_release_and_reverse_direction(self):
        a, b = controllers()
        old = self.grant_follower(a,b)
        self.assertEqual(b.snapshot(4).state, S.TRANSMITTING)
        self.assertEqual(a.snapshot(4).receive_token, old)
        release = single(b.release(5), K.RELEASE)
        self.assertFalse(b.snapshot(5).transmit_allowed)
        self.assertIsNotNone(a.snapshot(5).reserved_floor)
        ack = single(a.receive(release,6), K.RELEASE_ACK)
        b.receive(ack,7)
        self.assertEqual(a.snapshot(7).state, S.IDLE)
        self.assertEqual(b.snapshot(7).state, S.IDLE)
        token = self.grant_coordinator(a,b,8)
        self.assertEqual(a.snapshot(10).transmit_token, token)
        self.assertEqual(b.snapshot(10).receive_token, token)
        self.assertFalse(a.receive_allowed(old,10))

    def test_coordinator_requires_ready_and_late_ready_ignored(self):
        a,b=controllers()
        grant = single(a.press(1))
        ready = single(b.receive(grant,2))
        self.assertFalse(a.snapshot(2).transmit_allowed)
        release = single(a.release(3), K.RELEASE)
        a.receive(ready,4)
        self.assertFalse(a.snapshot(4).transmit_allowed)
        ack = single(b.receive(release,5), K.RELEASE_ACK)
        a.receive(ack,6)
        self.assertEqual(b.snapshot(6).state,S.IDLE)
        self.assertEqual(a.snapshot(6).state,S.IDLE)

    def test_simultaneous_press_coordinator_first(self):
        a,b=controllers()
        grant=single(a.press(1))
        request=single(b.press(1))
        denial=single(a.receive(request,2),K.DENY)
        b.receive(denial,2)
        ready=single(b.receive(grant,3),K.READY)
        a.receive(ready,4)
        self.assert_exclusive(a,b,4)
        self.assertTrue(a.snapshot(4).transmit_allowed)
        self.assertFalse(b.snapshot(4).transmit_allowed)
        # A held, denied button never auto-requests the floor.
        self.assertEqual(b.press(5),())

    def test_simultaneous_press_follower_request_arrives_first(self):
        a,b=controllers()
        request=single(b.press(1))
        grant=single(a.receive(request,2))
        self.assertEqual(a.press(2),())
        ready=single(b.receive(grant,3))
        a.receive(ready,4)
        self.assert_exclusive(a,b,4)
        self.assertTrue(b.snapshot(4).transmit_allowed)
        self.assertFalse(a.snapshot(4).transmit_allowed)

    def test_crossed_grant_cancels_pending_and_ignores_delayed_request(self):
        a,b=controllers()
        grant=single(a.press(1))
        req=single(b.press(1))
        response=b.receive(grant,2)
        cancel=single(response,K.RELEASE)
        ready=single(response,K.READY)
        ack=single(a.receive(cancel,3),K.RELEASE_ACK)
        b.receive(ack,3)
        a.receive(ready,4)
        denied=single(a.receive(req,5),K.DENY)
        b.receive(denied,5)
        self.assert_exclusive(a,b,5)
        self.assertTrue(a.snapshot(5).transmit_allowed)

    def test_cancel_before_request_or_delayed_grant(self):
        a,b=controllers()
        req=single(b.press(1))
        release=single(b.release(2))
        ack=single(a.receive(release,3),K.RELEASE_ACK)
        b.receive(ack,4)
        self.assertEqual(single(a.receive(req,5)).kind,K.DENY)
        self.assertIsNone(a.snapshot(5).reserved_floor)
        req2=single(b.press(6))
        grant=single(a.receive(req2,7))
        cancel=single(b.release(8),K.RELEASE)
        late_response=single(b.receive(grant,9),K.RELEASE)
        self.assertFalse(b.snapshot(9).transmit_allowed)
        self.assertEqual(cancel.token,late_response.token)
        a.receive(late_response,10)
        self.assertIsNone(a.snapshot(10).reserved_floor)

    def test_lost_release_no_unsafe_reassignment_after_timeout(self):
        a,b=controllers()
        token=self.grant_follower(a,b)
        release=single(b.release(5))
        # Drop release and its retries; coordinator times out and revokes
        # rather than transferring the floor.
        self.assertFalse(b.snapshot(5).transmit_allowed)
        rev=single(a.poll(103),K.REVOKE)
        self.assertEqual(rev.token,token)
        self.assertEqual(a.snapshot(103).state,S.REVOKING)
        self.assertEqual(a.press(104),())
        self.assertFalse(a.snapshot(104).transmit_allowed)
        self.assertEqual(a.snapshot(104).reserved_floor,token)
        response=single(b.receive(rev,105),K.RELEASE)
        ack=single(a.receive(response,106),K.RELEASE_ACK)
        b.receive(ack,107)
        a.release(107)
        new=self.grant_coordinator(a,b,108)
        self.assertTrue(a.snapshot(110).transmit_allowed)
        self.assertFalse(b.receive_allowed(token,110))
        self.assertEqual(new.owner,11)

    def test_request_timeout_and_retry_bounds(self):
        a,b=controllers()
        request=single(b.press(1))
        self.assertEqual(b.poll(5),())
        for now in (6,11,16):
            self.assertEqual(single(b.poll(now)),request)
        self.assertEqual(b.poll(20),())
        cleanup=single(b.poll(21),K.RELEASE)
        self.assertEqual(cleanup.token,request.token)
        self.assertEqual(b.snapshot(21).request_timeouts,1)
        self.assertFalse(b.snapshot(21).transmit_allowed)
        # Release retries are also finite, and failure remains blocked.
        for now in (26,31,36):
            self.assertEqual(single(b.poll(now)),cleanup)
        self.assertEqual(b.poll(45),())
        b.release(45)
        self.assertEqual(b.press(46),())
        self.assertEqual(b.snapshot(46).state,S.RELEASING)

    def test_talk_timeout_gates_audio_even_without_poll(self):
        a,b=controllers()
        token=self.grant_follower(a,b)
        self.assertTrue(b.snapshot(102).transmit_allowed)
        self.assertFalse(b.snapshot(103).transmit_allowed)
        self.assertIsNone(b.transmit_token(103))
        release=single(b.poll(103),K.RELEASE)
        self.assertEqual(release.token,token)
        self.assertFalse(a.receive_allowed(token,103))
        self.assertEqual(b.snapshot(103).talk_timeouts,1)

    def test_duplicate_grant_and_release_ack_idempotence(self):
        a,b=controllers()
        request=single(b.press(1))
        grant=single(a.receive(request,2),K.GRANT)
        repeated=single(a.receive(request,3),K.GRANT)
        self.assertEqual(repeated,grant)
        ready=single(b.receive(grant,4),K.READY)
        self.assertEqual(single(b.receive(grant,5),K.READY),ready)
        a.receive(ready,6)
        rel=single(b.release(7),K.RELEASE)
        ack=single(a.receive(rel,8),K.RELEASE_ACK)
        self.assertEqual(single(a.receive(rel,9),K.RELEASE_ACK),ack)
        b.receive(ack,10)
        b.receive(ack,11)
        self.assertEqual(b.snapshot(11).state,S.IDLE)

    def test_release_overtakes_coordinator_grant(self):
        a,b=controllers()
        grant=single(a.press(1),K.GRANT)
        release=single(a.release(2),K.RELEASE)
        ack=single(b.receive(release,3),K.RELEASE_ACK)
        self.assertEqual(b.receive(grant,4),())
        self.assertIsNone(b.snapshot(4).receive_token)
        a.receive(ack,5)

    def test_wrong_session_direction_and_stream_rejected(self):
        a,b=controllers()
        req=single(b.press(1))
        for msg in (replace(req,session_id=b"x"*16),
                    replace(req,kind=K.GRANT),
                    replace(req,sender=11,recipient=22)):
            self.assertEqual(a.receive(msg,2),())
        self.assertEqual(a.on_indication(ServiceIndication(1,req.encode(),2),2),())
        self.assertEqual(a.on_indication(ServiceIndication(3,b"bad",2),2),())
        self.assertEqual(a.snapshot(2).ignored_controls,5)
        self.assertIsNone(a.snapshot(2).reserved_floor)
        self.assertEqual(single(a.on_indication(ServiceIndication(3,req.encode(),2),2)).kind,K.GRANT)

    def test_media_gate_pregrant_release_deadline_and_repeat_talk_spurt(self):
        a,b=controllers(PttConfig())
        enc,dec=FakeCodec(),FakeCodec()
        pipe=PttVoiceCodec(b,enc,dec)
        receiver=PttVoiceCodec(a,FakeCodec(),dec)
        self.assertIsNone(pipe.encode(frame(0,0),0))
        token=self.grant_follower(a,b,start=10)
        self.assertIsNone(pipe.encode(frame(0,11),13))
        self.assertEqual(enc.encodes,0)
        unit=pipe.encode(frame(1,13),13)
        self.assertEqual(enc.encodes,1)
        self.assertEqual(enc.resets,1)
        self.assertEqual(unit.token,token)
        self.assertEqual(len(receiver.decode(unit,14)),1)
        self.assertEqual(dec.resets,1)
        self.assertTrue(b.eligible(unit,14))
        self.assertFalse(b.eligible(unit,100_000_014))
        self.assertIsNone(pipe.encode(frame(1,13),100_000_014))
        rel=single(b.release(100_000_015),K.RELEASE)
        self.assertFalse(b.eligible(unit,100_000_015))
        ack=single(a.receive(rel,100_000_016),K.RELEASE_ACK)
        b.receive(ack,100_000_017)
        self.assertEqual(receiver.decode(unit,100_000_017),())
        new=self.grant_follower(a,b,100_000_018)
        self.assertNotEqual(new,token)
        self.assertIsNone(pipe.encode(frame(2,100_000_019),100_000_021))
        new_unit=pipe.encode(frame(3,100_000_021),100_000_021)
        self.assertEqual(enc.resets,2)
        self.assertEqual(len(receiver.decode(new_unit,100_000_022)),1)
        self.assertEqual(dec.resets,2)
        self.assertEqual(receiver.decode(unit,100_000_022),())

    def test_close_fail_closed_and_old_session_rejected(self):
        a,b=controllers()
        self.grant_follower(a,b)
        release=single(b.close(5),K.RELEASE)
        self.assertFalse(b.snapshot(5).transmit_allowed)
        self.assertEqual(b.press(6),())
        self.assertEqual(b.close(6),())
        a.receive(release,6)
        self.assertIsNone(a.snapshot(6).reserved_floor)
        other=replace(SESSION,initiator_nonce=303)
        new=PttController(other,11,10,config=FAST)
        self.assertEqual(new.receive(release,10),())
        self.assertEqual(new.snapshot(10).ignored_controls,1)

    def test_loss_duplication_reordering_stress_no_dual_floor(self):
        for seed in range(35):
            rng=random.Random(seed)
            a,b=controllers(FAST)
            endpoints={11:a,22:b}
            transit=[]
            for t in range(1,240):
                for endpoint in (a,b):
                    action=rng.randrange(9)
                    controls=endpoint.press(t) if action==0 else endpoint.release(t) if action==1 else endpoint.poll(t)
                    transit.extend(controls)
                for _ in range(rng.randrange(4)):
                    if not transit:
                        break
                    msg=transit.pop(rng.randrange(len(transit)))
                    if rng.random()<.25:
                        continue
                    if rng.random()<.25:
                        transit.append(msg)
                    transit.extend(endpoints[msg.recipient].receive(msg,t))
                    self.assert_exclusive(a,b,t)
                self.assert_exclusive(a,b,t)
                self.assertLess(len(transit),300)

    def test_native_opus_ptt_bidirectional_software(self):
        try:
            encoder=OpusEncoder()
        except OpusUnavailable as exc:
            self.skipTest("native libopus unavailable: "+str(exc))
        with encoder, OpusDecoder() as decoder, OpusEncoder() as encoder2, OpusDecoder() as decoder2:
            a,b=controllers(PttConfig())
            left=PttVoiceCodec(a,encoder,decoder)
            right=PttVoiceCodec(b,encoder2,decoder2)
            token=self.grant_coordinator(a,b,1)
            unit=left.encode(frame(0,4),4)
            self.assertEqual(unit.token,token)
            self.assertEqual(right.decode(unit,5)[0].stamp,unit.frame.stamp)
            release=single(a.release(6),K.RELEASE)
            ack=single(b.receive(release,7),K.RELEASE_ACK)
            a.receive(ack,8)
            self.grant_follower(a,b,9)
            unit=right.encode(frame(0,12),12)
            self.assertEqual(left.decode(unit,13)[0].stamp,unit.frame.stamp)

    def test_peer_clock_epochs_independent(self):
        a=PttController(SESSION,11,1_000_000_000,config=FAST)
        b=PttController(SESSION,22,5,config=FAST)
        request=single(b.press(6))
        grant=single(a.receive(request,1_000_000_002))
        ready=single(b.receive(grant,7))
        a.receive(ready,1_000_000_003)
        self.assertTrue(b.snapshot(8).transmit_allowed)
        self.assertTrue(a.receive_allowed(grant.token,1_000_000_004))
        sender=PttVoiceCodec(b,FakeCodec(),FakeCodec())
        receiver=PttVoiceCodec(a,FakeCodec(),FakeCodec())
        unit=sender.encode(frame(0,8),8)
        self.assertGreater(1_000_000_004,unit.deadline_ns)
        self.assertEqual(len(receiver.decode(unit,1_000_000_004)),1)

    def test_bidirectional_ptt_over_existing_tdd_ofdm_control_path(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        eps={11:PttController(a.session,11,4),22:PttController(b.session,22,4)}
        flows={11:FlowController(qa),22:FlowController(qb)}
        queues={11:qa,22:qb}
        arqs={11:aa,22:bb}
        ports={11:ap,22:bp}
        budget=MediaMacBudget(a.session.agreed_pdu_bytes)
        pending={11:[],22:list(eps[22].press(4))}
        t=4
        reqid=1
        seq=0
        dropped=False
        phase=0
        granted=[]
        def queue_controls(addr,controls):
            for msg in controls:
                if msg not in pending[addr]:
                    pending[addr].append(msg)
        for _ in range(500):
            for addr in (11,22):
                flow,q=flows[addr],queues[addr]
                queue_controls(addr,eps[addr].poll(t))
                self.assertTrue(q.enqueue_update(arqs[addr].poll(t),t).accepted)
                credit=flow.poll_credit(t)
                if credit is not None:
                    self.assertTrue(q.enqueue([credit],t).accepted)
                if pending[addr]:
                    sub=flow.submit(pending[addr][0].request(budget,reqid,t),t)
                    if sub.accepted:
                        reqid+=1
                        pending[addr].pop(0)
            progress=False
            for addr,q in queues.items():
                lease=q.prepare_next(seq,t)
                if lease is None:
                    continue
                progress=True
                seq+=1
                burst=lease.adaptive.burst
                rr=burst.reservation
                pkt=burst.packet
                t=complete(q,lease)
                if pkt.kind==PacketKind.DATA and not dropped:
                    dropped=True
                    continue
                dst=pkt.destination
                got=ports[dst].receive(WirelessChannel(snr_db=35,seed=932+seq).apply(burst.iq),
                                       .001,rr.start_ns,t)
                self.assertEqual(len(got.accepted),1)
                self.assertEqual(got.accepted[0].packet,pkt)
                if is_credit_feedback(pkt):
                    self.assertEqual(flows[dst].on_credit(pkt,t),CreditDisposition.ACCEPTED)
                elif pkt.kind==PacketKind.DATA:
                    result=arqs[dst].on_data(pkt,t)
                    if result.data.received.message is not None:
                        indication=result.data.received.message.indication
                        queue_controls(dst,eps[dst].on_indication(indication,t))
                    self.assertTrue(queues[dst].enqueue([TxItem(v) for v in result.data.feedback],t).accepted)
                else:
                    self.assertTrue(queues[dst].enqueue_update(arqs[dst].on_feedback(pkt,t).update,t).accepted)
                self.assert_exclusive(eps[11],eps[22],t)
            if phase==0 and eps[22].transmit_token(t):
                granted.append(22)
                queue_controls(22,eps[22].release(t))
                phase=1
            elif phase==1 and eps[22].snapshot(t).release_wait is None and eps[11].snapshot(t).reserved_floor is None:
                queue_controls(11,eps[11].press(t))
                phase=2
            elif phase==2 and eps[11].transmit_token(t):
                granted.append(11)
                queue_controls(11,eps[11].release(t))
                phase=3
            elif phase==3 and eps[11].snapshot(t).release_wait is None and eps[22].snapshot(t).receive_token is None:
                break
            if not progress:
                t+=5_000_000
            self.assertLess(t,5_000_000_000)
        self.assertTrue(dropped)
        self.assertEqual(granted,[22,11])
        self.assertEqual(phase,3)
        self.assertIsNone(eps[11].snapshot(t).release_wait)
        self.assertEqual(eps[22].snapshot(t).state,S.IDLE)
        self.assertGreaterEqual(bb.snapshot(t).bitmap.window.arq.retransmissions_generated,1)

    def test_real_mac_control_credit_qos_reassembly(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        fa,fb=FlowController(qa),FlowController(qb)
        left=PttController(a.session,11,4)
        right=PttController(b.session,22,4)
        budget=MediaMacBudget(a.session.agreed_pdu_bytes)
        msg=single(right.press(4),K.REQUEST)
        req=msg.request(budget,1,4)
        self.assertEqual(fb.submit(req,4).disposition,FlowDisposition.NO_CREDIT)
        self.assertEqual(fb.on_credit(fa.poll_credit(4).packet,4),CreditDisposition.ACCEPTED)
        sub=fb.submit(req,4)
        self.assertTrue(sub.accepted)
        packet=sub.submission.update.new_packets[0]
        self.assertEqual(qb.classify(packet),TrafficClass.INTERACTIVE)
        received=aa.on_data(packet,5).data.received.message.indication
        grant=single(left.on_indication(received,5),K.GRANT)
        self.assertEqual(PttControl.decode(received.payload),msg)
        self.assertFalse(right.snapshot(5).transmit_allowed)
        self.assertEqual(fa.on_credit(fb.poll_credit(5).packet,5),CreditDisposition.ACCEPTED)
        sub=fa.submit(grant.request(budget,2,5),5)
        self.assertTrue(sub.accepted)
        received=bb.on_data(sub.submission.update.new_packets[0],6).data.received.message.indication
        ready=single(right.on_indication(received,6),K.READY)
        self.assertEqual(ready.token,msg.token)
        self.assertTrue(right.snapshot(6).transmit_allowed)
        self.assertFalse(left.snapshot(6).transmit_allowed)


if __name__=="__main__":
    unittest.main()
