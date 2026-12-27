"""Deterministic device callbacks, real worker lifecycle and native Opus."""
from dataclasses import replace
import time
import unittest

from adaptive_sdr.mac.architecture import ServiceIndication
from adaptive_sdr.multimedia.architecture import EncodedFrame, MediaKind, MediaCodec, PCM16Frame
from adaptive_sdr.multimedia.audio_io import AudioPlayback, AudioDeviceError, AudioIOState
from adaptive_sdr.multimedia.audio_jitter import AudioJitterBuffer, JitterAdmission, PlayoutKind
from adaptive_sdr.multimedia.audio_playout import AudioPlayoutScheduler, PlayoutConfig, PlayoutState
from adaptive_sdr.multimedia.opus_codec import OpusEncoder, OpusDecoder, OpusUnavailable
from adaptive_sdr.multimedia.voice_transport import VoicePacket, VoiceRxDisposition
from test_audio_io import Clock, Factory
from test_audio_jitter import Harness, BASE, D, FIXED
from test_opus_codec import pcm


class TestPlayout(unittest.TestCase):
    def setup(self, *, background=False, h=None, start=True, config=None, defer_playback=False):
        h = h or Harness(FIXED)
        clock = Clock(BASE)
        factory = Factory()
        p = AudioPlayoutScheduler(h.jitter, config, clock=clock, stream_factory=factory,
                                  defer_playback=defer_playback)
        self.addCleanup(p.close)
        if start:
            p.start(background=background)
        return h, clock, factory, p

    def packet(self, h, sequence, arrival, payload=b"opus"):
        stamp = h.audio.stamp(sequence, 10+sequence*h.audio.duration_ns)
        unit = EncodedFrame(MediaKind.AUDIO, MediaCodec.OPUS, h.audio, stamp, payload)
        return ServiceIndication(1, VoicePacket(h.a.session_id, h.token, 22, unit).encode(), arrival)

    def inject(self, h, clock, p, sequence, payload=b"opus"):
        result, admitted = p.receive(self.packet(h, sequence, clock.ns, payload))
        self.assertTrue(result.accepted)
        self.assertEqual(admitted, JitterAdmission.ACCEPTED)

    def test_explicit_start_and_initial_silence(self):
        h, c, f, p = self.setup(start=False)
        self.assertEqual(f.streams, [])
        self.assertEqual(p.snapshot().state, PlayoutState.NEW)
        with self.assertRaises(AudioDeviceError):
            p.service()
        p.start(background=False)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes), bytes(h.audio.pcm_bytes))
        self.assertEqual(p.snapshot().playback.capacity_frames, 2)
        p.close()
        self.assertEqual(f.stream.events, ["start", "abort", "close"])
        self.assertEqual(p.snapshot().state, PlayoutState.CLOSED)
        with self.assertRaises(AudioDeviceError):
            p.start()

    def test_real_deadline_and_reordered_pcm_delivery(self):
        h, c, f, p = self.setup()
        self.inject(h,c,p,1)
        c.step(1)
        self.inject(h,c,p,0)
        c.ns = BASE+D-1
        self.assertIsNone(p.service())
        self.assertEqual(f.stream.output(h.audio.pcm_bytes), bytes(h.audio.pcm_bytes))
        c.step(1)
        first = p.service()
        self.assertEqual(first.frame.stamp.sequence,0)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes), first.frame.pcm)
        self.assertIsNone(p.service())
        c.step(D)
        second = p.service()
        self.assertEqual(second.frame.stamp.sequence,1)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes), second.frame.pcm)
        self.assertEqual(p.snapshot().queued_decoded,2)
        self.assertEqual(p.snapshot().playback.delivered_frames,2)

    def test_deferred_audio_rejects_background_polling(self):
        h, c, f, p = self.setup(start=False, defer_playback=True)
        with self.assertRaisesRegex(AudioDeviceError, "manual mode"):
            p.start(background=True)
        self.assertEqual(p.snapshot().state, PlayoutState.NEW)
        p.start(background=False)

    def test_deferred_audio_waits_for_shared_timeline_before_speaker_write(self):
        h, c, f, p = self.setup(defer_playback=True)
        self.inject(h, c, p, 0)
        c.step(D)
        output = p.service()
        self.assertIsNotNone(output)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes), bytes(h.audio.pcm_bytes))
        self.assertEqual(p.snapshot().queued_decoded, 0)
        self.assertTrue(p.present(output, c.ns))
        self.assertEqual(p.snapshot().queued_decoded, 1)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes), output.frame.pcm)

    def test_missing_frame_and_corrupt_frame_reach_device(self):
        h,c,f,p=self.setup()
        self.inject(h,c,p,0)
        self.inject(h,c,p,2,b"bad")
        for kind in (PlayoutKind.DECODED, PlayoutKind.CONCEALED, PlayoutKind.SILENCE):
            c.step(D)
            frame=p.service()
            self.assertEqual(frame.kind,kind)
            self.assertEqual(f.stream.output(h.audio.pcm_bytes),frame.frame.pcm)
        s=p.snapshot()
        self.assertEqual((s.queued_decoded,s.queued_concealed,s.queued_silence),(1,1,1))

    def test_release_clears_queued_audio_and_allows_new_spurt_timeline(self):
        h,c,f,p=self.setup()
        self.inject(h,c,p,7)
        c.step(D)
        self.assertEqual(p.service().frame.stamp.sequence,7)
        self.assertEqual(p.snapshot().playback.queued_frames,1)
        c.step(1)
        with p.serialized() as now:
            h.release(3,now)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes), bytes(h.audio.pcm_bytes))
        self.assertEqual(p.snapshot().flushed_frames,1)
        c.step(1)
        with p.serialized() as now:
            h.next_token(5,now)
        self.inject(h,c,p,0)
        c.step(D)
        first=p.service()
        self.assertEqual(first.frame.stamp.sequence,0)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes),first.frame.pcm)
        self.assertEqual(p.snapshot().playback.rejected_order,0)

    def test_old_packet_and_wrong_stream_do_not_enqueue(self):
        h,c,f,p=self.setup()
        packet=self.packet(h,0,c.ns)
        self.assertTrue(p.receive(packet)[0].accepted)
        self.assertEqual(p.receive(packet)[0].disposition,VoiceRxDisposition.DUPLICATE)
        wrong=replace(packet,stream_id=2)
        self.assertEqual(p.receive(wrong)[0].disposition,VoiceRxDisposition.WRONG_STREAM)
        c.step(D)
        self.assertIsNotNone(p.service())
        self.assertEqual(p.snapshot().queued_decoded,1)

    def test_already_validated_unit_path(self):
        h,c,f,p=self.setup()
        with p.serialized() as now:
            result=h.rx.receive(self.packet(h,0,now),now)
            self.assertEqual(p.push(result.unit),JitterAdmission.ACCEPTED)
        c.step(D)
        self.assertEqual(p.service().kind,PlayoutKind.DECODED)

    def test_slow_worker_skips_stale_positions_no_burst(self):
        h,c,f,p=self.setup()
        for seq in range(6):
            self.inject(h,c,p,seq)
        c.step(4*D+1)
        self.assertEqual(p.service().frame.stamp.sequence,3)
        self.assertIsNone(p.service())
        s=p.snapshot()
        self.assertEqual(s.queued_decoded,1)
        self.assertEqual(s.jitter.skipped_slots,3)
        self.assertEqual(s.max_wakeup_lateness_ns,3*D+1)

    def test_callback_rejects_expired_playout_even_without_scheduler_tick(self):
        h,c,f,p=self.setup()
        self.inject(h,c,p,0)
        c.step(D)
        self.assertIsNotNone(p.service())
        c.step(D)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes),bytes(h.audio.pcm_bytes))
        self.assertEqual(p.snapshot().playback.dropped_expired,1)

    def test_grant_expiry_bounds_callback_independently_of_worker(self):
        h,c,f,p=self.setup()
        with p.serialized() as now:
            deadline=h.b.receive_deadline_ns(h.token,now)
        c.ns=deadline-D-1
        self.inject(h,c,p,0)
        c.step(D)
        self.assertIsNotNone(p.service())
        c.step(1)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes),bytes(h.audio.pcm_bytes))
        self.assertIsNone(p.snapshot().receive_token)

    def test_slow_decode_frame_is_not_replayed(self):
        h,c,f,p=self.setup()
        decode=h.decoder.decode
        def slow(frame):
            c.step(D)
            return decode(frame)
        h.decoder.decode=slow
        self.inject(h,c,p,0)
        c.step(D)
        self.assertIsNone(p.service())
        self.assertEqual(p.snapshot().rejected_outputs,1)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes),bytes(h.audio.pcm_bytes))

    def test_device_failure_fails_closed(self):
        h,c,f,p=self.setup()
        self.inject(h,c,p,0)
        c.step(D)
        p.service()
        f.stream.kw["finished_callback"]()
        with self.assertRaises(AudioDeviceError):
            p.service()
        snap=p.snapshot()
        self.assertEqual(snap.state,PlayoutState.FAILED)
        self.assertEqual(snap.playback.state,AudioIOState.CLOSED)
        self.assertEqual(snap.playback.queued_frames,0)
        self.assertIsNotNone(snap.error)

    def test_failing_start_aborts_and_cannot_restart(self):
        h,c,f,p=self.setup(start=False)
        f.start_error=OSError("device busy")
        with self.assertRaisesRegex(AudioDeviceError,"device busy"):
            p.start(background=False)
        self.assertEqual(p.snapshot().state,PlayoutState.FAILED)
        self.assertEqual(f.stream.events,["start","abort","close"])
        with self.assertRaises(AudioDeviceError):
            p.start()

    def test_unexpected_decoder_failure_stops_worker_and_sink(self):
        h,c,f,p=self.setup()
        h.decoder.decode=lambda frame: (_ for _ in ()).throw(RuntimeError("decoder stopped"))
        self.inject(h,c,p,0)
        c.step(D)
        with self.assertRaisesRegex(RuntimeError,"decoder stopped"):
            p.service()
        self.assertEqual(p.snapshot().state,PlayoutState.FAILED)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes),bytes(h.audio.pcm_bytes))

    def test_background_worker_owns_poll_and_joins(self):
        h,c,f,p=self.setup(background=True)
        with self.assertRaises(AudioDeviceError):
            p.service()
        self.inject(h,c,p,0)
        with p.serialized():
            c.step(D)
        end=time.monotonic()+2
        while p.snapshot().queued_decoded==0 and time.monotonic()<end:
            time.sleep(.005)
        self.assertEqual(p.snapshot().queued_decoded,1)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes),b"\x10\x00"*(h.audio.pcm_bytes//2))
        self.assertTrue(p.snapshot().worker_alive)
        p.close()
        self.assertFalse(p.snapshot().worker_alive)
        self.assertEqual(f.stream.events,["start","abort","close"])

    def test_configuration_and_bounded_queue(self):
        for opts in (dict(queue_frames=0),dict(queue_frames=True),dict(queue_frames=5),
                     dict(max_poll_ns=0),dict(max_poll_ns=100_000_000)):
            with self.assertRaises(ValueError):
                PlayoutConfig(**opts)
        h,c,f,p=self.setup(config=PlayoutConfig(queue_frames=1))
        self.inject(h,c,p,0)
        c.step(D)
        p.service()
        self.inject(h,c,p,1)
        c.step(D)
        p.service()
        self.assertEqual(p.snapshot().playback.queued_frames,1)
        self.assertEqual(p.snapshot().playback.dropped_expired,1)

    def test_native_opus_through_receive_jitter_and_speaker(self):
        h=Harness(FIXED)
        try:
            encoder=OpusEncoder(h.audio)
        except OpusUnavailable as exc:
            self.skipTest("native libopus unavailable: "+str(exc))
        self.addCleanup(encoder.close)
        decoder=OpusDecoder(h.audio)
        self.addCleanup(decoder.close)
        h.jitter=AudioJitterBuffer(h.rx,decoder,FIXED)
        h,c,f,p=self.setup(h=h)
        source=pcm(h.audio,0)
        encoded=encoder.encode(source)
        self.assertEqual(len(encoded),1)
        result,admission=p.receive(ServiceIndication(1,
            VoicePacket(h.a.session_id,h.token,22,encoded[0]).encode(),c.ns))
        self.assertTrue(result.accepted)
        self.assertEqual(admission,JitterAdmission.ACCEPTED)
        c.step(D)
        out=p.service()
        self.assertEqual(out.kind,PlayoutKind.DECODED)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes),out.frame.pcm)
        c.step(D)
        out=p.service()
        self.assertEqual(out.kind,PlayoutKind.CONCEALED)
        self.assertEqual(f.stream.output(h.audio.pcm_bytes),out.frame.pcm)


class TestTimedPlayback(unittest.TestCase):
    def test_absolute_deadline_and_reset_order(self):
        c=Clock(BASE)
        f=Factory()
        p=AudioPlayback(clock=c,stream_factory=f)
        self.addCleanup(p.close)
        p.start()
        def frame(seq):
            return PCM16Frame(p.config,p.config.stamp(seq,0),bytes([seq+1])*p.config.pcm_bytes)
        self.assertTrue(p.write_timed(frame(5),valid_until_ns=c.ns+1))
        c.step(1)
        self.assertEqual(f.stream.output(p.config.pcm_bytes),bytes(p.config.pcm_bytes))
        self.assertFalse(p.write_timed(frame(6),valid_until_ns=c.ns))
        self.assertEqual(p.snapshot().dropped_expired,2)
        self.assertIsNone(p.write(frame(6)))
        self.assertEqual(p.flush(reset_order=True),1)
        self.assertIsNone(p.write(frame(0)))
        self.assertEqual(f.stream.output(p.config.pcm_bytes),frame(0).pcm)

    def test_earlier_deadline_of_second_entry_is_pruned(self):
        c=Clock(BASE)
        f=Factory()
        p=AudioPlayback(clock=c,stream_factory=f)
        self.addCleanup(p.close)
        p.start()
        for i,delta in ((0,100),(1,1)):
            p.write_timed(PCM16Frame(p.config,p.config.stamp(i,0),b"\x01"*p.config.pcm_bytes),
                    valid_until_ns=c.ns+delta)
        c.step(1)
        self.assertEqual(f.stream.output(p.config.pcm_bytes),b"\x01"*p.config.pcm_bytes)
        self.assertEqual(p.snapshot().dropped_expired,1)
        self.assertEqual(f.stream.output(p.config.pcm_bytes),bytes(p.config.pcm_bytes))


if __name__=="__main__":
    unittest.main()
