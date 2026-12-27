"""Phase 10.1 device-independent architecture and MAC compatibility."""
from dataclasses import replace
import unittest

from adaptive_sdr.mac.architecture import DeliveryPolicy, ServiceIndication
from adaptive_sdr.mac.flow_control import FlowController, CreditDisposition, FlowDisposition
from adaptive_sdr.mac.qos import TrafficClass
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, VideoConfig, FrameStamp, PCM16Frame, RGB24Frame, EncodedFrame,
    MediaKind as K, MediaCodec as C, MediaRoute as R, MediaMacBudget,
    MediaSessionConfig, MediaSession, MediaSessionState as S, FrameDisposition as D,
    UINT64_MAX,
)
from test_mac_qos import pair


def audio(config=None,seq=0,capture=0,payload=b'a'):
    config=config or AudioConfig()
    return EncodedFrame(K.AUDIO,C.OPUS,config,config.stamp(seq,capture),payload)


def video(config=None,seq=0,capture=0,keyframe=False):
    config=config or VideoConfig()
    return EncodedFrame(K.VIDEO,C.H264,config,config.stamp(seq,capture),b'video',keyframe)


class TestMultimediaArchitecture(unittest.TestCase):
    def test_audio_defaults_and_exact_pcm_sizes(self):
        c=AudioConfig()
        self.assertEqual((c.sample_rate_hz,c.channels,c.frame_ms,c.samples_per_channel,c.pcm_bytes),
                         (48000,1,20,960,1920))
        self.assertEqual(c.stamp(100,7).pts_ns,2_000_000_000)
        r=PCM16Frame(c,c.stamp(0,5),bytes(c.pcm_bytes))
        self.assertEqual(len(r.pcm),1920)
        stereo=AudioConfig(16000,2,40,32000)
        self.assertEqual(stereo.pcm_bytes,2560)
        for kwargs in (dict(sample_rate_hz=44100),dict(channels=3),dict(channels=True),
                       dict(frame_ms=15),dict(bitrate_bps=0)):
            with self.assertRaises(ValueError): AudioConfig(**kwargs)
        for payload in (b'x',bytearray(c.pcm_bytes)):
            with self.assertRaises(ValueError): replace(r,pcm=payload)

    def test_video_rational_timestamps_without_drift(self):
        for num,den in ((15,1),(30000,1001),(60,1)):
            c=VideoConfig(320,240,num,den)
            frames=[c.stamp(i,0) for i in range(1000)]
            self.assertEqual(frames[-1].end_pts_ns,1000*1_000_000_000*den//num)
            self.assertTrue(all(a.end_pts_ns==b.pts_ns for a,b in zip(frames,frames[1:])))
        c=VideoConfig()
        frame=RGB24Frame(c,c.stamp(0,10),bytes(c.rgb_bytes))
        self.assertEqual(len(frame.rgb),320*240*3)
        with self.assertRaises(ValueError): replace(frame,rgb=b'x')
        for kwargs in (dict(width=321),dict(height=0),dict(width=1920,height=1920),
                       dict(fps_num=61),dict(fps_den=0),dict(bitrate_bps=1)):
            with self.assertRaises(ValueError): VideoConfig(**kwargs)

    def test_frame_metadata_and_codec_validation(self):
        for args in ((-1,0,1,0),(0,0,0,0),(0,UINT64_MAX,1,0),(True,0,1,0),(0,0,1,-1)):
            with self.assertRaises(ValueError): FrameStamp(*args)
        a=audio(); v=video(keyframe=True)
        self.assertEqual(a.codec,C.OPUS)
        self.assertTrue(v.keyframe)
        for changes in (dict(codec=C.H264),dict(keyframe=True),dict(payload=b''),
                        dict(config=VideoConfig()),dict(payload=bytearray(b'a'))):
            with self.assertRaises(ValueError): replace(a,**changes)
        with self.assertRaises(ValueError): replace(v,codec=C.OPUS)
        with self.assertRaises(ValueError): replace(a,stamp=FrameStamp(0,0,1,0))

    def test_session_lifecycle_disabled_by_default(self):
        s=MediaSession()
        self.assertEqual(s.snapshot(0).state,S.NEW)
        self.assertEqual(s.admit(audio(),0).disposition,D.CLOSED)
        s.start(1)
        self.assertEqual(s.admit(audio(capture=1),1).disposition,D.DISABLED)
        self.assertFalse(any(t.enabled for t in s.snapshot(1).tracks))
        s.enable(K.AUDIO,True,2)
        r=s.admit(audio(seq=1,capture=2),3)
        self.assertTrue(r.ready)
        self.assertEqual(r.deadline_ns,100_000_002)
        self.assertEqual(s.admit(video(capture=3),3).disposition,D.DISABLED)
        s.close(4); s.close(5)
        self.assertEqual(s.admit(audio(seq=2,capture=5),5).disposition,D.CLOSED)
        self.assertEqual(s.snapshot(5).state,S.CLOSED)
        with self.assertRaises(ValueError): s.start(6)
        with self.assertRaises(ValueError): s.enable(K.AUDIO,True,6)
        with self.assertRaises(ValueError): s.snapshot(5)

    def test_no_revival_of_pre_enable_frames_and_ordering(self):
        s=MediaSession()
        s.start(10); s.enable(K.AUDIO,True,20)
        self.assertEqual(s.admit(audio(capture=15),21).disposition,D.DISABLED)
        self.assertTrue(s.admit(audio(seq=1,capture=22),22).ready)
        self.assertEqual(s.admit(audio(seq=1,capture=22),23).disposition,D.OUT_OF_ORDER)
        s.enable(K.AUDIO,False,24); s.enable(K.AUDIO,True,30)
        self.assertEqual(s.admit(audio(seq=2,capture=25),30).disposition,D.DISABLED)
        s.enable(K.AUDIO,True,31) # same enable state does not move gate
        self.assertTrue(s.admit(audio(seq=3,capture=30),31).ready)
        bad=replace(audio(seq=4,capture=32),stamp=FrameStamp(4,1,20_000_000,32))
        self.assertEqual(s.admit(bad,32).disposition,D.OUT_OF_ORDER)
        snapshot=s.snapshot(32).tracks[0]
        self.assertEqual((snapshot.ready_frames,snapshot.disabled_frames,snapshot.out_of_order_frames),(2,2,2))

    def test_deadlines_independent_tracks_and_bounds(self):
        cfg=MediaSessionConfig(audio_max_age_ns=10,video_max_age_ns=20,max_encoded_unit_bytes=4)
        s=MediaSession(cfg); s.start(0)
        s.enable(K.AUDIO,True,0); s.enable(K.VIDEO,True,0)
        self.assertTrue(s.admit(audio(capture=0),10).ready)
        self.assertEqual(s.admit(audio(seq=1,capture=1),12).disposition,D.STALE)
        self.assertEqual(s.admit(video(capture=2),12).disposition,D.TOO_LARGE)
        with self.assertRaises(ValueError): s.admit(audio(seq=2,capture=50),13)
        with self.assertRaises(ValueError): s.admit(audio(AudioConfig(channels=2),seq=3,capture=12),13)
        tracks={t.kind:t for t in s.snapshot(13).tracks}
        self.assertEqual((tracks[K.AUDIO].stale_frames,tracks[K.VIDEO].oversized_frames),(1,1))
        with self.assertRaises(ValueError): MediaSessionConfig(audio=None,video=None)
        only=MediaSession(MediaSessionConfig(video=None)); only.start(0)
        with self.assertRaises(ValueError): only.enable(K.VIDEO,True,0)

    def test_mac_budget_and_route_mapping(self):
        b=MediaMacBudget(512)
        self.assertEqual(b.fragment_payload_bytes,416)
        self.assertEqual(b.max_payload_bytes,416)
        for route,stream,policy in ((R.AUDIO,1,DeliveryPolicy.BEST_EFFORT),
                                    (R.VIDEO,2,DeliveryPolicy.BEST_EFFORT),
                                    (R.CONTROL,3,DeliveryPolicy.RELIABLE)):
            req=b.request(route,1,b'packetized',5)
            self.assertEqual((req.stream_id,req.policy),(stream,policy))
            self.assertEqual(b.receive(ServiceIndication(stream,req.payload,6)),(route,req.payload))
        with self.assertRaises(ValueError): b.request(R.VIDEO,1,b'x'*417,0)
        with self.assertRaises(ValueError): b.receive(ServiceIndication(4,b'x',0))
        self.assertEqual(MediaMacBudget(512,600,2).max_payload_bytes,600)
        self.assertEqual(MediaMacBudget(512,10000,2).max_payload_bytes,832)

    def test_existing_mac_flow_and_qos_integration(self):
        a,b,ap,bp,x,y,aa,bb,qa,qb=pair()
        fa,fb=FlowController(qa),FlowController(qb)
        budget=MediaMacBudget(a.session.agreed_pdu_bytes)
        voice=budget.request(R.AUDIO,1,b'encoded-audio-chunk',4)
        self.assertEqual(fa.submit(voice,4).disposition,FlowDisposition.NO_CREDIT)
        report=fb.poll_credit(4)
        self.assertEqual(fa.on_credit(report.packet,4),CreditDisposition.ACCEPTED)
        for req,cls in ((voice,TrafficClass.VOICE),
                        (budget.request(R.VIDEO,2,b'encoded-video-chunk',4),TrafficClass.VIDEO),
                        (budget.request(R.CONTROL,3,b'media-control-message',4),TrafficClass.INTERACTIVE)):
            r=fa.submit(req,4)
            self.assertTrue(r.accepted)
            self.assertEqual(qa.classify(r.submission.update.new_packets[0]),cls)
        self.assertEqual(qa.snapshot(4).queued_packets,3)
        self.assertEqual(aa.snapshot(4).bitmap.window.arq.active_messages,1)


if __name__=='__main__': unittest.main()
