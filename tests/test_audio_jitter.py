"""Deterministic jitter/PLC tests and a real native Opus simulated link."""
from dataclasses import replace
import unittest

from adaptive_sdr.mac.architecture import ServiceIndication
from adaptive_sdr.mac.connection import ConnectionSession
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, PCM16Frame, EncodedFrame, MediaKind, MediaCodec, MediaMacBudget,
)
from adaptive_sdr.multimedia.audio_jitter import (
    AudioJitterBuffer, JitterConfig, JitterAdmission as A, JitterState as S, PlayoutKind as K,
)
from adaptive_sdr.multimedia.ptt import PttController, PttVoiceCodec, ControlKind
from adaptive_sdr.multimedia.voice_transport import VoiceReceiver, VoicePacket
from adaptive_sdr.multimedia.opus_codec import OpusEncoder, OpusDecoder, OpusError, OpusUnavailable
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from test_ptt import single
from test_voice_transport import setup as link_setup, finish
from test_opus_codec import pcm

D=20_000_000
BASE=1_000_000_010
SESSION=ConnectionSession(11,22,101,202,512,512)
FIXED=JitterConfig(min_delay_frames=1,initial_delay_frames=1,max_delay_frames=1)


class Decoder:
    def __init__(self, config):
        self.config=config
        self.last=None
        self.resets=0
        self.decoded=[]
        self.concealed=[]

    def reset(self):
        self.last=None
        self.resets+=1

    def decode(self, frame):
        if frame.payload==b"bad":
            raise OpusError("corrupt packet")
        self.last=frame.stamp
        self.decoded.append(frame.stamp.sequence)
        return (PCM16Frame(frame.config,frame.stamp,b"\x10\x00"*(frame.config.pcm_bytes//2)),)

    def conceal(self, stamp):
        if self.last is None or stamp.sequence!=self.last.sequence+1 or stamp.pts_ns!=self.last.end_pts_ns:
            raise OpusError("noncontiguous PLC")
        self.last=stamp
        self.concealed.append(stamp.sequence)
        return (PCM16Frame(self.config,stamp,bytes(self.config.pcm_bytes)),)


class Harness:
    def __init__(self, config=None, audio=None, age=100_000_000):
        self.audio=audio or AudioConfig()
        self.a=PttController(SESSION,11,0,audio=self.audio)
        self.b=PttController(SESSION,22,BASE-10,audio=self.audio)
        grant=single(self.a.press(1))
        ready=single(self.b.receive(grant,BASE-5))
        self.a.receive(ready,2)
        self.token=grant.token
        self.rx=VoiceReceiver(self.b,MediaMacBudget(512),max_receive_age_ns=age)
        self.decoder=Decoder(self.audio)
        self.jitter=AudioJitterBuffer(self.rx,self.decoder,config)

    def received(self, seq, arrival, payload=b"opus", offset=0):
        stamp=self.audio.stamp(seq,10+seq*self.audio.duration_ns,pts_offset_ns=offset)
        frame=EncodedFrame(MediaKind.AUDIO,MediaCodec.OPUS,self.audio,stamp,payload)
        packet=VoicePacket(self.a.session_id,self.token,22,frame)
        res=self.rx.receive(ServiceIndication(1,packet.encode(),arrival),arrival)
        assert res.accepted,res
        return res.unit

    def push(self, seq, arrival, payload=b"opus"):
        u=self.received(seq,arrival,payload)
        return self.jitter.push(u,arrival)

    def release(self, local_time, peer_time):
        rel=single(self.a.release(local_time),ControlKind.RELEASE)
        ack=single(self.b.receive(rel,peer_time),ControlKind.RELEASE_ACK)
        self.a.receive(ack,local_time+1)

    def next_token(self, local_time, peer_time):
        grant=single(self.a.press(local_time),ControlKind.GRANT)
        ready=single(self.b.receive(grant,peer_time),ControlKind.READY)
        self.a.receive(ready,local_time+1)
        self.token=grant.token


class TestAudioJitter(unittest.TestCase):
    def test_prebuffer_reorders_without_moving_start_clock(self):
        h=Harness()
        self.assertEqual(h.push(2,BASE),A.ACCEPTED)
        self.assertEqual(h.push(0,BASE+5_000_000),A.ACCEPTED)
        self.assertEqual(h.push(1,BASE+10_000_000),A.ACCEPTED)
        snap=h.jitter.snapshot(BASE+10_000_000)
        self.assertEqual((snap.state,snap.expected_sequence,snap.next_due_ns),(S.BUFFERING,0,BASE+2*D))
        self.assertIsNone(h.jitter.poll(BASE+2*D-1))
        outputs=[h.jitter.poll(BASE+i*D) for i in (2,3,4)]
        self.assertEqual([o.frame.stamp.sequence for o in outputs],[0,1,2])
        self.assertEqual([o.kind for o in outputs],[K.DECODED]*3)
        self.assertEqual(h.decoder.decoded,[0,1,2])
        self.assertEqual(h.jitter.snapshot(BASE+4*D).concealed_frames,0)

    def test_duplicate_and_late_after_playout(self):
        h=Harness(FIXED)
        unit=h.received(0,BASE)
        self.assertEqual(h.jitter.push(unit,BASE),A.ACCEPTED)
        self.assertEqual(h.jitter.push(unit,BASE),A.DUPLICATE)
        self.assertEqual(h.jitter.poll(BASE+D).frame.stamp.sequence,0)
        self.assertEqual(h.jitter.push(unit,BASE+D),A.LATE)
        self.assertEqual(h.decoder.decoded,[0])

    def test_forward_jitter_drives_bounded_adaptive_prebuffer(self):
        h=Harness(age=500_000_000)
        for seq,delta in ((0,0),(3,1_000_000),(7,2_000_000),(11,3_000_000)):
            self.assertEqual(h.push(seq,BASE+delta),A.ACCEPTED)
        snap=h.jitter.snapshot(BASE+3_000_000)
        self.assertGreater(snap.jitter_ns,0)
        self.assertEqual(snap.target_delay_frames,4)
        self.assertIsNone(h.jitter.poll(BASE+2*D))
        snap=h.jitter.snapshot(BASE+2*D)
        self.assertEqual((snap.applied_delay_frames,snap.next_due_ns),(4,BASE+4*D))
        result=h.jitter.poll(BASE+4*D)
        self.assertEqual(result.frame.stamp.sequence,0)
        self.assertEqual(h.jitter.snapshot(BASE+4*D).delay_increases,2)

    def test_adaptation_does_not_expire_already_schedulable_buffered_audio(self):
        h=Harness()
        for seq,delta in ((0,0),(3,1_000_000),(7,2_000_000),(11,3_000_000)):
            h.push(seq,BASE+delta)
        self.assertEqual(h.jitter.snapshot(BASE+3_000_000).target_delay_frames,4)
        # Sequence three is due at 100 ms and its local receiver-age limit
        # is 101 ms. Delay growth would expire that schedulable frame.
        result=h.jitter.poll(BASE+2*D)
        self.assertEqual(result.frame.stamp.sequence,0)
        self.assertEqual(h.jitter.snapshot(BASE+2*D).applied_delay_frames,2)

    def test_slow_poll_does_not_restart_unbounded_loss_concealment(self):
        h=Harness(replace(FIXED,max_consecutive_missing=2))
        h.push(0,BASE)
        h.jitter.poll(BASE+D)
        # Skip one due slot and emit at most one more missing position.
        h.jitter.poll(BASE+3*D)
        self.assertIsNone(h.jitter.poll(BASE+5*D))
        self.assertEqual(h.jitter.snapshot(BASE+5*D).state,S.IDLE)
        self.assertIsNone(h.jitter.poll(BASE+7*D))

    def test_missing_frame_plc_only_at_deadline_and_late_rejected(self):
        h=Harness(FIXED)
        h.push(0,BASE)
        h.push(2,BASE+1)
        self.assertEqual(h.jitter.poll(BASE+D).kind,K.DECODED)
        self.assertIsNone(h.jitter.poll(BASE+2*D-1))
        missing=h.jitter.poll(BASE+2*D)
        self.assertEqual((missing.kind,missing.frame.stamp.sequence),(K.CONCEALED,1))
        self.assertEqual(missing.frame.stamp.captured_ns,0)
        self.assertEqual(missing.frame.stamp.pts_ns,D)
        late=h.received(1,BASE+2*D+1)
        self.assertEqual(h.jitter.push(late,BASE+2*D+1),A.LATE)
        self.assertEqual(h.jitter.poll(BASE+3*D).frame.stamp.sequence,2)
        self.assertEqual(h.decoder.concealed,[1])

    def test_underrun_deferral_allows_late_packet_within_delay_bound(self):
        h=Harness()
        h.push(0,BASE)
        self.assertEqual(h.jitter.poll(BASE+2*D).kind,K.DECODED)
        self.assertIsNone(h.jitter.poll(BASE+3*D))
        snap=h.jitter.snapshot(BASE+3*D)
        self.assertEqual((snap.applied_delay_frames,snap.next_due_ns),(3,BASE+4*D))
        self.assertEqual(h.push(1,BASE+3*D+1),A.ACCEPTED)
        result=h.jitter.poll(BASE+4*D)
        self.assertEqual((result.kind,result.frame.stamp.sequence),(K.DECODED,1))
        self.assertEqual(h.jitter.snapshot(BASE+4*D).concealed_frames,0)

    def test_prolonged_loss_bounded_and_rebuffer_same_token(self):
        h=Harness(replace(FIXED,max_consecutive_missing=2))
        h.push(0,BASE)
        self.assertEqual(h.jitter.poll(BASE+D).kind,K.DECODED)
        self.assertEqual(h.jitter.poll(BASE+2*D).kind,K.CONCEALED)
        self.assertEqual(h.jitter.poll(BASE+3*D).kind,K.CONCEALED)
        self.assertIsNone(h.jitter.poll(BASE+4*D))
        self.assertEqual(h.jitter.snapshot(BASE+4*D).state,S.IDLE)
        self.assertIsNone(h.jitter.poll(BASE+5*D))
        self.assertEqual(h.push(4,BASE+5*D),A.ACCEPTED)
        self.assertEqual(h.jitter.poll(BASE+6*D).frame.stamp.sequence,4)
        self.assertEqual(h.decoder.concealed,[1,2])
        self.assertGreaterEqual(h.jitter.snapshot(BASE+6*D).rebufferings,1)

    def test_slow_poll_skips_elapsed_slots_not_burst_catchup(self):
        h=Harness(FIXED)
        for seq in range(6):
            h.push(seq,BASE+seq)
        now=BASE+4*D+1
        result=h.jitter.poll(now)
        self.assertEqual((result.kind,result.frame.stamp.sequence),(K.DECODED,3))
        self.assertIsNone(h.jitter.poll(now))
        self.assertEqual(h.jitter.snapshot(now).skipped_slots,3)
        self.assertEqual(h.decoder.decoded,[3])

    def test_capacity_and_large_forward_resync(self):
        h=Harness(replace(FIXED,capacity_frames=4))
        h.push(0,BASE)
        self.assertEqual(h.push(10,BASE+1),A.OVERFLOW)
        self.assertEqual(h.jitter.poll(BASE+D).frame.stamp.sequence,0)
        self.assertEqual(h.push(20,BASE+D+1),A.ACCEPTED)
        self.assertEqual(h.jitter.snapshot(BASE+D+1).skipped_slots,19)
        self.assertEqual(h.jitter.poll(BASE+2*D+1).frame.stamp.sequence,20)

    def test_expired_buffered_data_not_decoded(self):
        h=Harness(FIXED)
        h.push(0,BASE)
        result=h.jitter.poll(BASE+120_000_000)
        if result is not None:
            self.assertEqual(result.kind,K.SILENCE)
        self.assertEqual(h.decoder.decoded,[])
        self.assertEqual(h.jitter.snapshot(BASE+120_000_000).expired_frames,1)

    def test_corrupt_payload_silence_then_decoder_recovery(self):
        h=Harness(FIXED)
        h.push(0,BASE,payload=b"bad")
        h.push(1,BASE+1)
        bad=h.jitter.poll(BASE+D)
        self.assertEqual(bad.kind,K.SILENCE)
        self.assertEqual(bad.frame.pcm,bytes(h.audio.pcm_bytes))
        self.assertEqual(bad.frame.stamp.captured_ns,0)
        good=h.jitter.poll(BASE+2*D)
        self.assertEqual(good.kind,K.DECODED)
        self.assertEqual(good.frame.stamp.sequence,1)
        self.assertEqual(h.jitter.snapshot(BASE+2*D).decode_errors,1)

    def test_release_flushes_and_rejects_stale_output(self):
        h=Harness(FIXED)
        h.push(0,BASE)
        old=h.received(1,BASE+1)
        h.jitter.push(old,BASE+1)
        output=h.jitter.poll(BASE+D)
        self.assertTrue(h.jitter.eligible(output,BASE+D))
        h.release(3,BASE+D+1)
        self.assertFalse(h.jitter.eligible(output,BASE+D+1))
        self.assertEqual(h.jitter.snapshot(BASE+D+1).queued_frames,0)
        self.assertIsNone(h.jitter.poll(BASE+2*D))
        self.assertEqual(h.jitter.push(old,BASE+2*D),A.INELIGIBLE)
        h.next_token(5,BASE+2*D+1)
        self.assertEqual(h.push(2,BASE+2*D+2),A.ACCEPTED)
        new=h.jitter.poll(BASE+3*D+2)
        self.assertNotEqual(new.token,output.token)
        self.assertEqual(new.frame.stamp.sequence,2)
        self.assertFalse(h.jitter.eligible(output,BASE+3*D+2))

    def test_delay_reduction_only_after_rebuffer_or_new_spurt(self):
        h=Harness()
        # Initial delay 2 frames; stable cadence converges to min=1, but
        # the active spurt does not silently delete samples to shrink delay.
        for seq in range(8):
            arrival=BASE+seq*D
            self.assertEqual(h.push(seq,arrival),A.ACCEPTED)
            if seq>=2:
                self.assertIsNotNone(h.jitter.poll(arrival))
        snap=h.jitter.snapshot(BASE+7*D)
        self.assertEqual(snap.target_delay_frames,1)
        self.assertEqual(snap.applied_delay_frames,2)
        h.release(3,BASE+7*D+1)
        self.assertIsNone(h.jitter.poll(BASE+7*D+1))
        h.next_token(5,BASE+7*D+2)
        h.push(8,BASE+7*D+3)
        self.assertEqual(h.jitter.snapshot(BASE+7*D+3).applied_delay_frames,1)

    def test_receiver_age_caps_long_frame_configurations(self):
        h=Harness(audio=AudioConfig(frame_ms=60))
        self.assertEqual(h.jitter.snapshot(BASE).effective_max_delay_frames,1)
        h.push(0,BASE)
        self.assertEqual(h.jitter.snapshot(BASE).next_due_ns,BASE+60_000_000)
        self.assertEqual(h.jitter.poll(BASE+60_000_000).kind,K.DECODED)
        with self.assertRaises(ValueError):
            AudioJitterBuffer(h.rx,h.decoder,JitterConfig(min_delay_frames=2))
        for kwargs in (dict(min_delay_frames=0),dict(initial_delay_frames=5),
                       dict(capacity_frames=2),dict(max_consecutive_missing=-1),dict(stable_frames=True)):
            with self.assertRaises(ValueError):
                JitterConfig(**kwargs)

    def test_output_staleness_and_close(self):
        h=Harness(FIXED)
        h.push(0,BASE)
        output=h.jitter.poll(BASE+D)
        self.assertTrue(h.jitter.eligible(output,BASE+D))
        self.assertFalse(h.jitter.eligible(output,BASE+2*D))
        h.jitter.close(BASE+2*D)
        h.jitter.close(BASE+2*D)
        self.assertEqual(h.jitter.snapshot(BASE+2*D).state,S.CLOSED)
        self.assertIsNone(h.jitter.poll(BASE+3*D))
        with self.assertRaises(ValueError):
            h.jitter.poll(BASE+D)

    def test_native_opus_plc_after_actual_simulated_voice_packet_loss(self):
        try:
            encoder=OpusEncoder()
        except OpusUnavailable as exc:
            self.skipTest("native libopus unavailable: "+str(exc))
        with encoder,OpusDecoder() as decoder:
            tx,rx,eps,_,arqs,ports,t=link_setup(sender=22)
            codec=PttVoiceCodec(eps[22],encoder,decoder)
            config=JitterConfig(min_delay_frames=3,initial_delay_frames=3,max_delay_frames=3)
            jitter=AudioJitterBuffer(rx,decoder,config)
            first_due=None
            for seq in range(3):
                if seq:
                    t+=D
                raw=pcm(eps[22].audio,seq)
                raw=replace(raw,stamp=eps[22].audio.stamp(seq,t))
                u=codec.encode(raw,t)
                self.assertTrue(tx.submit(u,seq+1,t).accepted)
                lease=tx.prepare_next(seq+1,t)
                rr=lease.adaptive.burst.reservation
                self.assertTrue(tx.eligible(lease.lease_id,rr.start_ns))
                t=finish(tx,lease,True)
                if seq==1:
                    continue
                got=ports[11].receive(WirelessChannel(snr_db=35,seed=411+seq).apply(lease.adaptive.burst.iq),
                                      .001,rr.start_ns,t)
                self.assertEqual(len(got.accepted),1)
                result=arqs[11].on_data(got.accepted[0].packet,t).data.received.message
                accepted=rx.receive(result.indication,t)
                self.assertTrue(accepted.accepted)
                self.assertEqual(jitter.push(accepted.unit,t),A.ACCEPTED)
                if seq==0:
                    first_due=jitter.snapshot(t).next_due_ns
            self.assertLessEqual(t,first_due)
            results=[jitter.poll(first_due+i*D) for i in range(3)]
            self.assertEqual([x.kind for x in results],[K.DECODED,K.CONCEALED,K.DECODED])
            self.assertEqual([x.frame.stamp.sequence for x in results],[0,1,2])
            self.assertTrue(all(len(x.frame.pcm)==eps[11].audio.pcm_bytes for x in results))
            self.assertEqual(arqs[22].snapshot(t).bitmap.window.arq.retransmissions_generated,0)


if __name__=="__main__":
    unittest.main()
