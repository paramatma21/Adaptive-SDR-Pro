"""Token-bound best-effort voice transport, including existing TDD/OFDM path."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from adaptive_sdr.mac.architecture import DeliveryPolicy, PhyTxResult, ServiceIndication
from adaptive_sdr.mac.flow_control import FlowController, CreditDisposition, FlowDisposition
from adaptive_sdr.mac.qos import TrafficClass
from adaptive_sdr.mac.transmission_queue import AdmissionResult, QueueAdmission
from adaptive_sdr.multimedia.architecture import AudioConfig, EncodedFrame, MediaKind, MediaCodec, MediaMacBudget
from adaptive_sdr.multimedia.ptt import PttController, PttConfig, PttVoiceCodec, PttAudioUnit, ControlKind as K
from adaptive_sdr.multimedia.voice_transport import (
    VoicePacket, VoiceTransmitter, VoiceReceiver, VoiceTxConfig, VoiceTxDisposition as T,
    VoiceRxDisposition as R, VOICE_HEADER_BYTES, ReceivedVoice,
)
from adaptive_sdr.multimedia.opus_codec import OpusEncoder, OpusDecoder, OpusUnavailable
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from test_mac_qos import pair
from test_ptt import FakeCodec, single
from test_opus_codec import pcm


def activate(sender, receiver, now):
    if sender.coordinator:
        grant=single(sender.press(now),K.GRANT)
        ready=single(receiver.receive(grant,now+1),K.READY)
        sender.receive(ready,now+2)
    else:
        request=single(sender.press(now),K.REQUEST)
        grant=single(receiver.receive(request,now+1),K.GRANT)
        ready=single(sender.receive(grant,now+2),K.READY)
        receiver.receive(ready,now+3)
    return now+3


def release(sender, receiver, now):
    msg=single(sender.release(now),K.RELEASE)
    ack=single(receiver.receive(msg,now+1),K.RELEASE_ACK)
    sender.receive(ack,now+2)
    return now+2


def setup(sender=22, config=None, talk_config=None, bootstrap=True):
    a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
    endpoints={11:PttController(a.session,11,4,config=talk_config),
               22:PttController(b.session,22,4,config=talk_config)}
    flows={11:FlowController(qa),22:FlowController(qb)}
    receiver=22 if sender==11 else 11
    now=activate(endpoints[sender],endpoints[receiver],5)
    tx=VoiceTransmitter(endpoints[sender],flows[sender],config)
    rx=VoiceReceiver(endpoints[receiver],tx.budget)
    if bootstrap:
        item=flows[receiver].poll_credit(now)
        assert flows[sender].on_credit(item.packet,now)==CreditDisposition.ACCEPTED
    return tx,rx,endpoints,flows,{11:aa,22:bb},{11:ap,22:bp},now


def unit(controller, seq, capture, now, payload=b"opus-example"):
    c=controller.audio
    frame=EncodedFrame(MediaKind.AUDIO,MediaCodec.OPUS,c,c.stamp(seq,capture),payload)
    result=controller.admit(frame,now)
    assert result is not None
    return result


def indication(tx, u, received_ns):
    packet=VoicePacket(tx.controller.session_id,u.token,tx.controller.peer_address,u.frame)
    return ServiceIndication(1,packet.encode(),received_ns)


def finish(tx, lease, sent):
    burst=lease.adaptive.burst
    end=burst.reservation.end_ns
    tx.complete(lease.lease_id,PhyTxResult(burst.phy_sequence,sent,end,"" if sent else "local voice drop"))
    return end


class TestVoiceTransport(unittest.TestCase):
    def test_voice_wire_exact_roundtrip_and_strict_header(self):
        tx,rx,eps,_,_,_,t=setup()
        u=unit(tx.controller,0,t,t)
        packet=VoicePacket(tx.controller.session_id,u.token,11,u.frame)
        payload=packet.encode()
        self.assertEqual(len(payload),VOICE_HEADER_BYTES+len(u.frame.payload))
        self.assertEqual(VOICE_HEADER_BYTES,76)
        self.assertEqual(VoicePacket.decode(payload),packet)
        for wrong in (b"", payload[:-1], payload+b"x", b"BAD!"+payload[4:],
                      payload[:4]+b"\x02"+payload[5:],
                      payload[:5]+b"\x02"+payload[6:],
                      payload[:6]+b"\x01"+payload[7:]):
            with self.assertRaises(ValueError):
                VoicePacket.decode(wrong)
        self.assertRaises(ValueError,VoicePacket,packet.session_id,packet.token,22,packet.frame)

    def test_default_single_fragment_credit_qos_and_exact_expiry(self):
        tx,rx,eps,_,arqs,_,t=setup(sender=11)
        now=50_000_000
        # Frame was captured before queue admission. Queue age must not restart.
        u=unit(tx.controller,0,t,now)
        result=tx.submit(u,1,now)
        self.assertEqual(result.disposition,T.ACCEPTED)
        self.assertEqual(len(result.packet_ids),1)
        lease=tx.prepare_next(1,now)
        self.assertIsNotNone(lease)
        p=lease.record.packet
        self.assertEqual((p.stream_id,p.policy),(1,DeliveryPolicy.BEST_EFFORT))
        self.assertEqual(tx.queue.classify(p),TrafficClass.VOICE)
        self.assertEqual(lease.record.item.expires_ns,u.deadline_ns)
        self.assertTrue(tx.eligible(lease.lease_id,lease.adaptive.burst.reservation.start_ns))
        end=finish(tx,lease,True)
        got=arqs[22].on_data(p,end).data.received.message.indication
        received=rx.receive(got,end)
        self.assertEqual(received.disposition,R.ACCEPTED)
        self.assertEqual(received.unit.frame,u.frame)
        self.assertEqual(tx.snapshot().transmitted_packets,1)

    def test_no_credit_consumes_attempt_no_voice_retry(self):
        tx,rx,eps,flows,_,_,t=setup(bootstrap=False)
        u=unit(tx.controller,0,t,t)
        result=tx.submit(u,1,t)
        self.assertEqual((result.disposition,result.flow_disposition),(T.FLOW_REJECTED,FlowDisposition.NO_CREDIT))
        report=flows[11].poll_credit(t)
        self.assertEqual(flows[22].on_credit(report.packet,t),CreditDisposition.ACCEPTED)
        self.assertEqual(tx.submit(u,2,t).disposition,T.DUPLICATE)
        v=unit(tx.controller,1,t,t)
        self.assertTrue(tx.submit(v,3,t).accepted)
        self.assertEqual(tx.queue.snapshot(t).queued_packets,1)

    def test_oversized_default_and_optional_mac_fragmentation(self):
        tx,rx,eps,_,_,_,t=setup()
        u=unit(tx.controller,0,t,t,payload=b"x"*500)
        self.assertGreater(len(u.frame.payload)+VOICE_HEADER_BYTES,tx.budget.max_payload_bytes)
        self.assertEqual(tx.submit(u,1,t).disposition,T.OVERSIZE)
        self.assertEqual(tx.queue.snapshot(t).queued_packets,0)
        tx,rx,eps,_,arqs,_,t=setup(config=VoiceTxConfig(max_fragments=2))
        u=unit(tx.controller,0,t,t,payload=b"x"*500)
        result=tx.submit(u,1,t)
        self.assertTrue(result.accepted)
        self.assertEqual(len(result.packet_ids),2)
        for seq in (1,2):
            lease=tx.prepare_next(seq,t)
            self.assertTrue(tx.eligible(lease.lease_id,lease.adaptive.burst.reservation.start_ns))
            t=finish(tx,lease,True)
            received=arqs[11].on_data(lease.record.packet,t).data.received.message
            if seq==1:
                self.assertIsNone(received)
            else:
                self.assertEqual(rx.receive(received.indication,t).unit.frame,u.frame)

    def test_queued_release_discards_without_phy_lease(self):
        tx,rx,eps,_,_,_,t=setup()
        u=unit(tx.controller,0,t,t)
        self.assertTrue(tx.submit(u,1,t).accepted)
        self.assertEqual(tx.queue.snapshot(t).queued_packets,1)
        tx.controller.release(t+1)
        self.assertIsNone(tx.prepare_next(1,t+1))
        self.assertEqual(tx.queue.snapshot(t+1).queued_packets,0)
        self.assertEqual(tx.snapshot().cancelled_packets,1)

    def test_expired_frame_and_queued_deadline(self):
        tx,rx,eps,_,_,_,t=setup()
        u=unit(tx.controller,0,t,t)
        self.assertEqual(tx.submit(u,1,u.deadline_ns+1).disposition,T.INELIGIBLE)
        t=u.deadline_ns+2
        v=unit(tx.controller,1,t,t)
        self.assertTrue(tx.submit(v,2,t).accepted)
        self.assertIsNone(tx.prepare_next(1,v.deadline_ns+1))
        self.assertEqual(tx.snapshot().tracked_packets,0)

    def test_release_after_future_lease_prepared_blocks_actual_send(self):
        tx,rx,eps,_,_,_,t=setup(sender=22)
        u=unit(tx.controller,0,t,t)
        self.assertTrue(tx.submit(u,1,t).accepted)
        lease=tx.prepare_next(1,t)
        start=lease.adaptive.burst.reservation.start_ns
        self.assertGreater(start,t+1)
        tx.controller.release(t+1)
        tx.maintain(t+1)
        self.assertFalse(tx.eligible(lease.lease_id,start))
        with self.assertRaises(ValueError):
            tx.complete(lease.lease_id,PhyTxResult(1,True,lease.adaptive.burst.reservation.end_ns))
        finish(tx,lease,False)
        self.assertEqual(tx.snapshot().failed_packets,1)

    def test_lease_must_end_before_talk_timeout(self):
        tx,rx,eps,_,_,_,t=setup(sender=11,talk_config=PttConfig(talk_timeout_ns=1000))
        u=unit(tx.controller,0,t,t)
        self.assertTrue(tx.submit(u,1,t).accepted)
        lease=tx.prepare_next(1,t)
        self.assertIsNotNone(lease)
        start=lease.adaptive.burst.reservation.start_ns
        self.assertFalse(tx.eligible(lease.lease_id,start))
        finish(tx,lease,False)

    def test_unregistered_voice_never_authorized(self):
        tx,rx,eps,flows,_,_,t=setup()
        from adaptive_sdr.mac.architecture import ServiceRequest
        direct=ServiceRequest(1,1,b"bypassed",DeliveryPolicy.BEST_EFFORT,t)
        self.assertTrue(flows[22].submit(direct,t).accepted)
        lease=tx.prepare_next(1,t)
        self.assertFalse(tx.eligible(lease.lease_id,lease.adaptive.burst.reservation.start_ns))
        finish(tx,lease,False)

    def test_staged_batch_tightened_after_flush(self):
        tx,rx,eps,_,_,_,t=setup()
        u=unit(tx.controller,0,t,t)
        with patch.object(tx.queue,"enqueue_update",return_value=AdmissionResult(QueueAdmission.BACKPRESSURE,rejected=1)):
            self.assertEqual(tx.submit(u,1,t).disposition,T.STAGED)
        self.assertEqual(tx.snapshot().staged_packets,1)
        self.assertEqual(tx.queue.snapshot(t).queued_packets,0)
        lease=tx.prepare_next(1,t+1)
        self.assertEqual(lease.record.item.expires_ns,u.deadline_ns)
        self.assertTrue(tx.eligible(lease.lease_id,lease.adaptive.burst.reservation.start_ns))
        finish(tx,lease,True)
        self.assertEqual(tx.snapshot().staged_packets,0)

    def test_staged_batch_cancelled_on_release(self):
        tx,rx,eps,_,_,_,t=setup()
        u=unit(tx.controller,0,t,t)
        with patch.object(tx.queue,"enqueue_update",return_value=AdmissionResult(QueueAdmission.BACKPRESSURE,rejected=1)):
            self.assertEqual(tx.submit(u,1,t).disposition,T.STAGED)
        tx.controller.release(t+1)
        self.assertIsNone(tx.prepare_next(1,t+1))
        self.assertEqual(tx.snapshot().staged_packets,0)
        self.assertEqual(tx.queue.snapshot(t+1).queued_packets,0)

    def test_receiver_foreign_wrong_format_wrong_stream_and_expiry(self):
        tx,rx,eps,_,_,_,t=setup()
        u=unit(tx.controller,0,t,t)
        p=VoicePacket(tx.controller.session_id,u.token,11,u.frame)
        self.assertEqual(rx.receive(ServiceIndication(3,p.encode(),t),t).disposition,R.WRONG_STREAM)
        self.assertEqual(rx.receive(ServiceIndication(1,b"bad",t),t).disposition,R.MALFORMED)
        wrong=replace(p,session_id=b"x"*16)
        self.assertEqual(rx.receive(ServiceIndication(1,wrong.encode(),t),t).disposition,R.FOREIGN)
        other=AudioConfig(sample_rate_hz=16000)
        wrong=replace(p,frame=replace(p.frame,config=other,stamp=other.stamp(0,t)))
        self.assertEqual(rx.receive(ServiceIndication(1,wrong.encode(),t),t).disposition,R.WRONG_FORMAT)
        self.assertEqual(rx.receive(indication(tx,u,t),t+100_000_001).disposition,R.EXPIRED)

    def test_receiver_reorder_duplicate_timeline_and_window(self):
        tx,rx,eps,_,_,_,t=setup()
        rx=VoiceReceiver(rx.controller,tx.budget,window_frames=4)
        units=[unit(tx.controller,i,t+i,t+i) for i in range(8)]
        now=t+9
        r=rx.receive(indication(tx,units[0],now),now)
        self.assertTrue(r.accepted)
        r=rx.receive(indication(tx,units[3],now),now)
        self.assertEqual(r.unit.gap_frames,2)
        r=rx.receive(indication(tx,units[1],now),now)
        self.assertTrue(r.unit.reordered)
        self.assertEqual(rx.receive(indication(tx,units[1],now),now).disposition,R.DUPLICATE)
        p=VoicePacket(tx.controller.session_id,units[4].token,11,
                      replace(units[4].frame,stamp=replace(units[4].frame.stamp,pts_ns=units[4].frame.stamp.pts_ns+1)))
        self.assertEqual(rx.receive(ServiceIndication(1,p.encode(),now),now).disposition,R.TIMELINE)
        self.assertTrue(rx.receive(indication(tx,units[7],now),now).accepted)
        self.assertEqual(rx.receive(indication(tx,units[2],now),now).disposition,R.TOO_OLD)

    def test_receive_recheck_old_talk_spurt_and_ordered_decode(self):
        tx,rx,eps,_,_,_,t=setup()
        a=unit(tx.controller,0,t,t)
        b=unit(tx.controller,1,t+1,t+1)
        first=rx.receive(indication(tx,a,t+2),t+2).unit
        second=rx.receive(indication(tx,b,t+2),t+2).unit
        decoder=FakeCodec()
        codec=PttVoiceCodec(rx.controller,FakeCodec(),decoder)
        self.assertEqual(len(rx.decode_immediate(second,codec,t+2)),1)
        self.assertEqual(rx.decode_immediate(first,codec,t+2),())
        self.assertEqual(rx.decode_immediate(second,codec,t+2),())
        end=release(tx.controller,rx.controller,t+3)
        self.assertFalse(rx.eligible(second,end))
        old=indication(tx,b,end)
        self.assertEqual(rx.receive(old,end).disposition,R.INELIGIBLE)

    def test_sender_and_receiver_clock_epoch_not_compared(self):
        from adaptive_sdr.mac.connection import ConnectionSession
        session=ConnectionSession(11,22,101,202,512,512)
        a=PttController(session,11,5)
        b=PttController(session,22,1_000_000_000)
        grant=single(a.press(6))
        ready=single(b.receive(grant,1_000_000_001))
        a.receive(ready,7)
        u=unit(a,0,8,8)
        wire=VoicePacket(a.session_id,u.token,22,u.frame).encode()
        rx=VoiceReceiver(b,MediaMacBudget(512))
        unit_rx=rx.receive(ServiceIndication(1,wire,1_000_000_002),1_000_000_002).unit
        self.assertEqual(unit_rx.frame.stamp.captured_ns,8)
        self.assertTrue(rx.eligible(unit_rx,1_000_000_003))
        self.assertFalse(rx.eligible(unit_rx,1_100_000_003))

    def test_tracking_bound_and_no_replay_after_capacity_drop(self):
        tx,rx,eps,_,_,_,t=setup(config=VoiceTxConfig(max_tracked_packets=1))
        a=unit(tx.controller,0,t,t)
        self.assertTrue(tx.submit(a,1,t).accepted)
        b=unit(tx.controller,1,t+1,t+1)
        self.assertEqual(tx.submit(b,2,t+1).disposition,T.TRACK_LIMIT)
        self.assertEqual(tx.snapshot().tracked_packets,1)
        lease=tx.prepare_next(1,t+1)
        self.assertTrue(tx.eligible(lease.lease_id,lease.adaptive.burst.reservation.start_ns))
        now=finish(tx,lease,True)
        self.assertEqual(tx.submit(b,3,now).disposition,T.DUPLICATE)

    def test_endpoint_binding_and_budget_validation(self):
        tx,rx,eps,flows,_,_,_=setup()
        with self.assertRaises(ValueError):
            VoiceTransmitter(eps[11],flows[22])
        with self.assertRaises(ValueError):
            VoiceReceiver(eps[11],MediaMacBudget(100))
        for args in (dict(max_fragments=0),dict(max_fragments=9),dict(max_fragments=2,max_tracked_packets=1)):
            with self.assertRaises(ValueError):
                VoiceTxConfig(**args)

    def test_actual_tdd_ofdm_voice_with_lost_packet_no_retransmission(self):
        tx,rx,eps,flows,arqs,ports,t=setup(sender=22)
        received=[]
        for seq in range(3):
            if seq:
                t+=20_000_000
            u=unit(tx.controller,seq,t,t,payload=bytes([seq+1])*60)
            self.assertTrue(tx.submit(u,seq+1,t).accepted)
            lease=tx.prepare_next(seq+1,t)
            burst=lease.adaptive.burst
            rr=burst.reservation
            self.assertTrue(tx.eligible(lease.lease_id,rr.start_ns))
            t=finish(tx,lease,True)
            if seq==1:
                continue  # actual simulated RF loss: no receive event
            got=ports[11].receive(WirelessChannel(snr_db=35,seed=123+seq).apply(burst.iq),
                                  .001,rr.start_ns,t)
            self.assertEqual(len(got.accepted),1)
            result=arqs[11].on_data(got.accepted[0].packet,t)
            r=rx.receive(result.data.received.message.indication,t)
            self.assertTrue(r.accepted)
            self.assertEqual(r.unit.frame,u.frame)
            received.append(r.unit)
        self.assertEqual([u.frame.stamp.sequence for u in received],[0,2])
        self.assertEqual(received[-1].gap_frames,1)
        self.assertEqual(arqs[22].snapshot(t).bitmap.window.arq.retransmissions_generated,0)
        self.assertEqual(arqs[22].snapshot(t).bitmap.window.arq.active_messages,0)

    def test_native_bidirectional_opus_over_tdd_ofdm(self):
        try:
            encoder=OpusEncoder()
        except OpusUnavailable as exc:
            self.skipTest("native libopus unavailable: "+str(exc))
        with encoder, OpusDecoder() as decoder, OpusEncoder() as encoder2, OpusDecoder() as decoder2:
            tx,rx,eps,flows,arqs,ports,t=setup(sender=22)
            codecs={22:PttVoiceCodec(eps[22],encoder,decoder2),
                    11:PttVoiceCodec(eps[11],encoder2,decoder)}
            for sender,dst,physeq in ((22,11,1),(11,22,2)):
                if sender==11:
                    t=release(eps[22],eps[11],t+1)
                    t=activate(eps[11],eps[22],t+1)
                    tx=VoiceTransmitter(eps[11],flows[11])
                    rx=VoiceReceiver(eps[22],tx.budget)
                    report=flows[22].poll_credit(t)
                    self.assertIsNotNone(report)
                    self.assertEqual(flows[11].on_credit(report.packet,t),CreditDisposition.ACCEPTED)
                raw=pcm(eps[sender].audio,0)
                raw=replace(raw,stamp=eps[sender].audio.stamp(0,t))
                u=codecs[sender].encode(raw,t)
                self.assertTrue(tx.submit(u,physeq,t).accepted)
                lease=tx.prepare_next(physeq,t)
                rr=lease.adaptive.burst.reservation
                self.assertTrue(tx.eligible(lease.lease_id,rr.start_ns))
                t=finish(tx,lease,True)
                got=ports[dst].receive(WirelessChannel(snr_db=35,seed=871+physeq).apply(lease.adaptive.burst.iq),.001,rr.start_ns,t)
                self.assertEqual(len(got.accepted),1)
                message=arqs[dst].on_data(got.accepted[0].packet,t).data.received.message
                result=rx.receive(message.indication,t)
                self.assertTrue(result.accepted)
                self.assertEqual(result.unit.frame.payload,u.frame.payload)
                decoded=rx.decode_immediate(result.unit,codecs[dst],t)
                self.assertEqual(len(decoded),1)
                self.assertEqual(decoded[0].stamp,raw.stamp)
                self.assertEqual(len(decoded[0].pcm),len(raw.pcm))
                # Age test and independent new direction use a later control cycle.
                t+=20_000_000


if __name__=="__main__":
    unittest.main()
