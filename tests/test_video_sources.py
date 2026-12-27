"""No-camera video source tests; no desktop or real RF access."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import time
import unittest

import numpy as np

from adaptive_sdr.multimedia.architecture import VideoConfig, RGB24Frame
from adaptive_sdr.multimedia.video_sources import (
    SyntheticVideoSource, PrerecordedVideoSource, ScreenVideoSource,
    VideoSourceError, VideoSourceState as State,
)
from test_audio_io import Clock

BASE=1_000_000_000
CFG=VideoConfig(width=32,height=24,fps_num=10)


class FakeDecodedFrame:
    def __init__(self, pts, value, *, width=32,height=24,time_base=Fraction(1,10),duration=1):
        self.pts,self.time_base,self.duration=pts,time_base,duration
        self.width,self.height=width,height
        self.value=value
        self.reformats=0

    def reformat(self, *, width,height,format):
        assert format=="rgb24"
        self.reformats += 1
        return SimpleNamespace(to_ndarray=lambda:np.full((height,width,3),self.value,dtype=np.uint8))


class FakeContainer:
    def __init__(self, frames, rate=10, has_video=True):
        self.frames=frames
        self.streams=SimpleNamespace(video=[SimpleNamespace(average_rate=rate)] if has_video else [])
        self.closed=0
        self.decoded=0

    def decode(self, *, video):
        assert video==0
        for f in self.frames:
            self.decoded += 1
            yield f

    def close(self):
        self.closed += 1


class TestVideoSources(unittest.TestCase):
    def synthetic(self, config=CFG, *, start=True, **kwargs):
        c=Clock(BASE)
        source=SyntheticVideoSource(config,clock=c,**kwargs)
        self.addCleanup(source.close)
        if start:
            source.start(background=False)
        return c,source

    def file(self, frames, *, config=CFG, rate=10, start=True, has_video=True, **kwargs):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path=Path(temp.name)/"clip.mp4"
        path.write_bytes(b"fake local video")
        container=FakeContainer(frames,rate,has_video)
        calls=[]
        def factory(path, *, format):
            calls.append((path,format))
            return container
        c=Clock(BASE)
        s=PrerecordedVideoSource(path,config,clock=c,open_factory=factory,**kwargs)
        self.addCleanup(s.close)
        if start:
            s.start(background=False)
        return c,s,container,calls

    def test_synthetic_explicit_start_exact_rgb_and_motion(self):
        c,s=self.synthetic(start=False)
        self.assertIsNone(s.read())
        self.assertEqual(s.snapshot().state,State.NEW)
        with self.assertRaises(VideoSourceError):
            s.service()
        s.start(background=False)
        s.service()
        first=s.read()
        self.assertIsInstance(first,RGB24Frame)
        self.assertEqual((first.stamp.sequence,first.stamp.pts_ns,first.stamp.captured_ns),(0,0,BASE))
        self.assertEqual(len(first.rgb),CFG.rgb_bytes)
        self.assertIsNone(s.read())
        s.service()
        self.assertIsNone(s.read())
        c.step(CFG.pts_ns(1))
        s.service()
        second=s.read()
        self.assertEqual(second.stamp.sequence,1)
        self.assertNotEqual(first.rgb,second.rgb)
        s.close()
        self.assertEqual(s.snapshot().state,State.CLOSED)
        with self.assertRaises(VideoSourceError):
            s.start()

    def test_video_source_uses_shared_media_session_timeline(self):
        from adaptive_sdr.multimedia.media_timeline import MediaSessionTimeline

        timeline = MediaSessionTimeline()
        timeline.start(BASE)
        c = Clock(BASE)
        source = SyntheticVideoSource(CFG, clock=c, timeline=timeline)
        self.addCleanup(source.close)
        source.start(background=False)
        source.service()
        frame = source.read()
        self.assertEqual(frame.stamp.pts_ns, 0)
        self.assertEqual(frame.stamp.captured_ns, BASE)
        self.assertEqual(timeline.snapshot().video_frames, 1)
        timeline.close()

    def test_deterministic_pattern(self):
        c,a=self.synthetic()
        d,b=self.synthetic()
        for seq in range(4):
            c.ns=d.ns=BASE+CFG.pts_ns(seq)
            a.service();b.service()
            self.assertEqual(a.read(),b.read())

    def test_fractional_rate_boundaries_and_pts_offset(self):
        config=VideoConfig(width=32,height=24,fps_num=30000,fps_den=1001)
        c,s=self.synthetic(config,pts_offset_ns=1_000_000)
        for seq in range(1000):
            c.ns=BASE+config.pts_ns(seq)
            s.service()
            frame=s.read()
            self.assertEqual(frame.stamp,config.stamp(seq,c.ns,pts_offset_ns=1_000_000))
        self.assertEqual(s.snapshot().skipped_slots,0)

    def test_late_service_skips_obsolete_slots_and_only_latest_retained(self):
        c,s=self.synthetic()
        s.service()
        c.step(CFG.pts_ns(3))
        s.service()
        frame=s.read()
        self.assertEqual(frame.stamp.sequence,3)
        snap=s.snapshot()
        self.assertEqual((snap.skipped_slots,snap.overwritten_frames,snap.queued_frames),(2,0,0))
        # At 300 ms the original slot was expired, not replayed.
        self.assertEqual(snap.expired_frames,1)
        c.step(CFG.pts_ns(1))
        s.service()
        c.step(CFG.pts_ns(1))
        s.service()
        self.assertEqual(s.snapshot().overwritten_frames,1)
        self.assertEqual(s.read().stamp.sequence,5)

    def test_expiry_at_consumer_and_slow_capture(self):
        c,s=self.synthetic(max_age_ns=50_000_000)
        s.service()
        c.step(50_000_001)
        self.assertIsNone(s.read())
        acquire=s._acquire
        def slow(seq,pts):
            c.step(51_000_000)
            return acquire(seq,pts)
        s._acquire=slow
        c.ns=BASE+CFG.pts_ns(1)
        s.service()
        self.assertIsNone(s.read())
        self.assertEqual(s.snapshot().expired_frames,2)

    def test_background_producer_nonblocking_read_and_clean_join(self):
        c,s=self.synthetic(start=False)
        entered=threading.Event()
        unblock=threading.Event()
        original=s._acquire
        def acquire(seq,pts):
            entered.set()
            if not unblock.wait(2):
                raise RuntimeError("test producer timed out")
            return original(seq,pts)
        s._acquire=acquire
        self.addCleanup(unblock.set)
        s.start()
        self.assertTrue(entered.wait(2))
        # Slow acquisition does not hold the queue lock.
        self.assertIsNone(s.read())
        with self.assertRaises(VideoSourceError):
            s.service()
        unblock.set()
        end=time.monotonic()+2
        while s.snapshot().produced_frames==0 and time.monotonic()<end:
            time.sleep(.005)
        self.assertIsNotNone(s.read())
        self.assertTrue(s.snapshot().worker_alive)
        s.close()
        self.assertFalse(s.snapshot().worker_alive)

    def test_source_failure_is_reported_and_queue_discarded(self):
        c,s=self.synthetic()
        s.service()
        c.step(CFG.pts_ns(1))
        def fail(*args):
            raise OSError("source lost")
        s._acquire=fail
        with self.assertRaisesRegex(VideoSourceError,"source lost"):
            s.service()
        self.assertIsNone(s.read())
        self.assertEqual(s.snapshot().state,State.FAILED)
        self.assertIn("source lost",s.snapshot().error)

    def test_file_opens_only_on_start_and_selects_first_video_track(self):
        c,s,container,calls=self.file([FakeDecodedFrame(0,30)],start=False)
        self.assertEqual(calls,[])
        s.start(background=False)
        self.assertEqual(calls[0][1],"mov")
        s.service()
        self.assertEqual(s.read().rgb,bytes([30])*CFG.rgb_bytes)
        s.close();s.close()
        self.assertEqual(container.closed,1)

    def test_file_downsample_by_source_pts_and_eof(self):
        frames=[FakeDecodedFrame(i,10+i,time_base=Fraction(1,20)) for i in range(6)]
        c,s,container,_=self.file(frames,rate=20)
        for seq,value in enumerate((10,12,14)):
            c.ns=BASE+CFG.pts_ns(seq)
            s.service()
            self.assertEqual(s.read().rgb[0],value)
        c.ns=BASE+CFG.pts_ns(3)
        s.service()
        self.assertEqual(s.snapshot().state,State.EOF)
        self.assertIsNone(s.read())
        self.assertEqual(container.decoded,6)

    def test_file_upsampling_reuses_converted_frame(self):
        frames=[FakeDecodedFrame(i,20+i,time_base=Fraction(1,5)) for i in range(2)]
        c,s,_,_=self.file(frames,rate=5)
        for seq,value in enumerate((20,20,21,21)):
            c.ns=BASE+CFG.pts_ns(seq)
            s.service()
            self.assertEqual(s.read().rgb[0],value)
        self.assertEqual([f.reformats for f in frames],[1,1])
        c.ns=BASE+CFG.pts_ns(4)
        s.service()
        self.assertEqual(s.snapshot().state,State.EOF)

    def test_variable_rate_negative_origin_and_timestamp_repair(self):
        frames=[FakeDecodedFrame(-10,40),FakeDecodedFrame(-8,41),
                FakeDecodedFrame(None,42),FakeDecodedFrame(-9,43)]
        c,s,_,_=self.file(frames)
        for seq,value in enumerate((40,40,41,42,43)):
            c.ns=BASE+CFG.pts_ns(seq)
            s.service()
            self.assertEqual(s.read().rgb[0],value)
        self.assertEqual(s.snapshot().timestamp_repairs,2)

    def test_file_decode_budget_bounds_catchup(self):
        frames=[FakeDecodedFrame(i,i) for i in range(50)]
        c,s,container,_=self.file(frames,max_decode_per_slot=2)
        s.service()
        self.assertEqual(s.read().rgb[0],0)
        c.ns=BASE+CFG.pts_ns(30)
        before=container.decoded
        s.service()
        self.assertLessEqual(container.decoded-before,2)
        self.assertIsNone(s.read())
        self.assertEqual(s.snapshot().decode_budget_hits,1)
        self.assertEqual(s.snapshot().unavailable_slots,1)

    def test_minimum_decode_budget_exact_timestamp_progress(self):
        c,s,_,_=self.file([FakeDecodedFrame(i,50+i) for i in range(3)],max_decode_per_slot=1)
        for seq in range(3):
            c.ns=BASE+CFG.pts_ns(seq)
            s.service()
            self.assertEqual(s.read().rgb[0],50+seq)

    def test_aspect_ratio_preserved_black_letterbox(self):
        c,s,_,_=self.file([FakeDecodedFrame(0,72,width=64,height=16)])
        s.service()
        image=np.frombuffer(s.read().rgb,np.uint8).reshape(CFG.height,CFG.width,3)
        self.assertTrue(np.all(image[:8]==0))
        self.assertTrue(np.all(image[8:16]==72))
        self.assertTrue(np.all(image[16:]==0))

    def test_file_no_video_and_missing_file_fail_without_stream(self):
        c,s,container,_=self.file([],start=False,has_video=False)
        with self.assertRaisesRegex(VideoSourceError,"no video track"):
            s.start(background=False)
        self.assertEqual(s.snapshot().state,State.FAILED)
        self.assertEqual(container.closed,1)
        with TemporaryDirectory() as tmp:
            missing=PrerecordedVideoSource(Path(tmp)/"missing.mp4")
            self.addCleanup(missing.close)
            with self.assertRaises(VideoSourceError):
                missing.start(background=False)
        with self.assertRaises(ValueError):
            PrerecordedVideoSource("remote.m3u8")

    def test_screen_explicit_region_and_no_actual_display_access(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        calls=[]
        def fake(**kwargs):
            calls.append(kwargs)
            return Image.new("RGB",(64,16),(12,34,56))
        c=Clock(BASE)
        s=ScreenVideoSource((-10,4,54,20),CFG,grabber=fake,clock=c)
        self.addCleanup(s.close)
        self.assertEqual(calls,[])
        s.start(background=False)
        self.assertEqual(calls,[])
        s.service()
        self.assertEqual(calls,[dict(bbox=(-10,4,54,20),all_screens=True)])
        image=np.frombuffer(s.read().rgb,np.uint8).reshape(CFG.height,CFG.width,3)
        self.assertTrue(np.all(image[:8]==0))
        self.assertTrue(np.all(image[8:16]==[12,34,56]))
        self.assertTrue(np.all(image[16:]==0))

    def test_screen_rejects_invalid_regions_and_wrong_returned_size(self):
        for region in (None,(0,0,0,100),(0,0,100,0),(0,0,9000,100),(True,0,10,10)):
            with self.assertRaises(ValueError):
                ScreenVideoSource(region,CFG)
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        c=Clock(BASE)
        s=ScreenVideoSource((0,0,32,24),CFG,clock=c,grabber=lambda **kw:Image.new("RGB",(1,1)))
        self.addCleanup(s.close)
        s.start(background=False)
        with self.assertRaisesRegex(VideoSourceError,"unexpected region"):
            s.service()
        self.assertIsNone(s.read())

    def test_native_local_y4m_file(self):
        try:
            import av  # noqa: F401
        except ImportError:
            self.skipTest("PyAV unavailable in this environment")
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"original_test.y4m"
            header=b"YUV4MPEG2 W16 H16 F5:1 Ip A1:1 C420jpeg\n"
            with path.open("wb") as output:
                output.write(header)
                for y in (40,100,180):
                    output.write(b"FRAME\n"+bytes([y])*256+bytes([128])*128)
            cfg=VideoConfig(width=16,height=16,fps_num=10)
            c=Clock(BASE)
            s=PrerecordedVideoSource(path,cfg,clock=c)
            try:
                s.start(background=False)
                images=[]
                for seq in range(6):
                    c.ns=BASE+cfg.pts_ns(seq)
                    s.service()
                    frame=s.read()
                    self.assertIsNotNone(frame)
                    self.assertEqual(len(frame.rgb),cfg.rgb_bytes)
                    images.append(frame.rgb)
                self.assertEqual(images[0],images[1])
                self.assertEqual(images[2],images[3])
                self.assertEqual(images[4],images[5])
                self.assertLess(images[0][0],images[2][0])
                self.assertLess(images[2][0],images[4][0])
                c.ns=BASE+cfg.pts_ns(6)
                s.service()
                self.assertEqual(s.snapshot().state,State.EOF)
            finally:
                s.close()


if __name__=="__main__":
    unittest.main()
