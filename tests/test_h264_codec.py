"""H.264 contract tests, real FFmpeg bitstreams and native PyAV round trips."""
from dataclasses import replace
from fractions import Fraction
import re
import shutil
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from adaptive_sdr.multimedia.architecture import (
    VideoConfig,RGB24Frame,EncodedFrame,MediaKind,MediaCodec,FrameStamp,
)
from adaptive_sdr.multimedia.h264_codec import (
    H264Encoder,H264Decoder,H264Options,H264Error,H264Unavailable,CodecState,
    inspect_access_unit,benchmark,_Packet,_Picture,_codec_tick,
)
from adaptive_sdr.multimedia.video_sources import SyntheticVideoSource
from test_audio_io import Clock

CFG=VideoConfig(width=32,height=24,fps_num=15,bitrate_bps=200000)
START=b"\x00\x00\x00\x01"
SPS=START+b"\x67\x42\x11"
PPS=b"\x00\x00\x01\x68\xCE\x12"
IDR=START+b"\x65\x88\x12"
DELTA=START+b"\x41\x9A\x20"
KEY=SPS+PPS+IDR


def raw(seq=0,*,config=CFG,offset=123,value=33):
    return RGB24Frame(config,config.stamp(seq,10000+seq*100,pts_offset_ns=offset),
                      bytes([value])*config.rgb_bytes)


def access(seq=0,*,key=True,payload=None,config=CFG,offset=123):
    return EncodedFrame(MediaKind.VIDEO,MediaCodec.H264,config,raw(seq,config=config,offset=offset).stamp,
                        (KEY if key else DELTA) if payload is None else payload,key)


class FakeEncoder:
    def __init__(self,config,options,delay=0):
        self.config=config
        self.options=options
        self.delay=delay
        self.pending=[]
        self.calls=0
        self.closed=False
        self.force=False

    def request_keyframe(self):
        self.force=True

    def encode(self,frame,tick):
        key=self.force or self.calls%self.options.gop_frames==0
        self.force=False
        self.calls+=1
        self.pending.append(_Packet(tick,KEY if key else DELTA,key))
        return (self.pending.pop(0),) if len(self.pending)>self.delay else ()

    def flush(self):
        result=tuple(self.pending)
        self.pending.clear()
        return result

    def close(self):
        self.closed=True


class FakeDecoder:
    def __init__(self,config,options,delay=0):
        self.config=config
        self.delay=delay
        self.pending=[]
        self.calls=0
        self.closed=False

    def decode(self,frame,tick):
        self.calls+=1
        self.pending.append(_Picture(tick,bytes([33])*self.config.rgb_bytes))
        return (self.pending.pop(0),) if len(self.pending)>self.delay else ()

    def flush(self):
        result=tuple(self.pending)
        self.pending.clear()
        return result

    def close(self):
        self.closed=True


class TestH264Contracts(unittest.TestCase):
    def encoder(self,options=None,delay=0):
        enc=H264Encoder(CFG,options,backend_factory=lambda c,o:FakeEncoder(c,o,delay))
        self.addCleanup(enc.close)
        return enc

    def decoder(self,options=None,delay=0):
        dec=H264Decoder(CFG,options,backend_factory=lambda c,o:FakeDecoder(c,o,delay))
        self.addCleanup(dec.close)
        return dec

    def test_encoder_request_forces_next_idr(self):
        enc=self.encoder(H264Options(gop_frames=30))
        first,=enc.encode(raw(0))
        second,=enc.encode(raw(1))
        self.assertTrue(first.keyframe)
        self.assertFalse(second.keyframe)
        self.assertTrue(enc.request_keyframe())
        self.assertFalse(enc.request_keyframe())
        forced,=enc.encode(raw(2))
        self.assertTrue(forced.keyframe)
        self.assertIsNone(enc._force_tick)

    def test_options_and_annex_b_framing(self):
        for args in (dict(preset="unknown"),dict(gop_frames=0),dict(threads=True),
                     dict(max_pending_frames=17),dict(max_access_unit_bytes=0)):
            with self.assertRaises(ValueError):
                H264Options(**args)
        info=inspect_access_unit(KEY)
        self.assertTrue(info.keyframe)
        self.assertEqual(info.nal_types,(7,8,5))
        self.assertFalse(inspect_access_unit(DELTA).keyframe)
        self.assertTrue(inspect_access_unit(bytes(2)+KEY).keyframe)

    def test_malformed_access_units(self):
        for bad in (b"",b"not Annex B",b"garbage"+KEY,START,START+b"\x81\x12",
                    START+b"\x61",START+b"\x61"+IDR,SPS+PPS,IDR,
                    KEY+DELTA,START+b"\x62\x99",KEY+START,
                    (START+b"\x06\xAA")*4097+KEY):
            with self.subTest(bad=bad[:30]):
                with self.assertRaises(H264Error):
                    inspect_access_unit(bad)
        with self.assertRaises(H264Error):
            inspect_access_unit(KEY,max_bytes=len(KEY)-1)

    def test_native_timestamp_rescaling(self):
        class Item:
            pts=6
            time_base=Fraction(1,30)
        self.assertEqual(_codec_tick(Item(),Fraction(1,15)),3)
        Item.time_base=None
        self.assertEqual(_codec_tick(Item(),Fraction(1,15)),6)
        for pts,base in ((None,None),(-1,None),(1,Fraction(1,30))):
            Item.pts,Item.time_base=pts,base
            with self.assertRaises(H264Error):
                _codec_tick(Item(),Fraction(1,15))

    def test_metadata_and_source_sequence_gaps(self):
        enc=self.encoder(H264Options(gop_frames=2))
        dec=self.decoder()
        for i,seq in enumerate((7,8,12,17)):
            frame=raw(seq)
            packet,=enc.encode(frame)
            self.assertEqual(packet.stamp,frame.stamp)
            self.assertEqual(packet.keyframe,i%2==0)
            picture,=dec.decode(packet)
            self.assertEqual(picture,frame)
        self.assertEqual(enc.snapshot().keyframes,2)
        self.assertEqual(dec.snapshot().keyframes,2)
        self.assertEqual(enc.snapshot().pending_frames,0)

    def test_wrong_format_offset_duplicate_and_duration_rejected(self):
        enc=self.encoder()
        enc.encode(raw(1))
        other=replace(raw(2),config=VideoConfig(width=24,height=32))
        bad_duration=replace(raw(2),stamp=replace(raw(2).stamp,duration_ns=1))
        backwards_capture=replace(raw(2),stamp=replace(raw(2).stamp,captured_ns=0))
        for invalid in (raw(1),raw(0),raw(2,offset=999),other,bad_duration,backwards_capture):
            with self.assertRaises(ValueError):
                enc.encode(invalid)
        self.assertEqual(enc.snapshot().submitted_frames,1)
        self.assertEqual(enc.state,CodecState.ACTIVE)
        self.assertEqual(len(enc.encode(raw(2))),1)

    def test_encoder_and_decoder_delayed_outputs_drain(self):
        enc=self.encoder(delay=1)
        dec=self.decoder(delay=1)
        decoded=[]
        self.assertEqual(enc.encode(raw(0)),())
        self.assertEqual(enc.snapshot().pending_frames,1)
        for seq in (1,2,3):
            packets=enc.encode(raw(seq))
            self.assertEqual(len(packets),1)
            decoded.extend(dec.decode(packets[0]))
        tail=enc.flush()
        self.assertEqual(len(tail),1)
        decoded.extend(dec.decode(tail[0]))
        decoded.extend(dec.flush())
        self.assertEqual(decoded,[raw(i) for i in range(4)])
        self.assertEqual(enc.flush(),())
        self.assertEqual(dec.flush(),())
        for codec in (enc,dec):
            self.assertEqual(codec.state,CodecState.DRAINED)
            self.assertEqual(codec.snapshot().pending_frames,0)
        with self.assertRaises(H264Error):
            enc.encode(raw(4))
        with self.assertRaises(H264Error):
            dec.decode(access(4))

    def test_pending_limit_fails_closed(self):
        enc=self.encoder(H264Options(max_pending_frames=2),delay=3)
        enc.encode(raw(0))
        enc.encode(raw(1))
        with self.assertRaisesRegex(H264Error,"pending-frame limit"):
            enc.encode(raw(2))
        self.assertEqual(enc.state,CodecState.FAILED)
        self.assertEqual(enc.snapshot().pending_frames,0)
        self.assertTrue(enc._backend.closed)

    def test_missing_native_timestamp_and_drain_fail_closed(self):
        enc=self.encoder()
        enc._backend.encode=lambda frame,tick:(_Packet(tick+1,KEY,True),)
        with self.assertRaisesRegex(H264Error,"timestamp"):
            enc.encode(raw())
        self.assertEqual(enc.state,CodecState.FAILED)
        delayed=self.encoder(delay=2)
        delayed.encode(raw())
        delayed._backend.flush=lambda:()
        with self.assertRaisesRegex(H264Error,"pending"):
            delayed.flush()
        self.assertEqual(delayed.state,CodecState.FAILED)

    def test_encoder_validates_native_keyframe_and_access_unit_limit(self):
        enc=self.encoder()
        enc._backend.encode=lambda frame,tick:(_Packet(tick,KEY,False),)
        with self.assertRaisesRegex(H264Error,"keyframe"):
            enc.encode(raw())
        enc=self.encoder(H264Options(max_access_unit_bytes=3))
        with self.assertRaisesRegex(H264Error,"oversized"):
            enc.encode(raw())

    def test_decoder_requires_first_idr_but_can_retry_initial_input(self):
        dec=self.decoder()
        with self.assertRaisesRegex(H264Error,"start with an IDR"):
            dec.decode(access(key=False))
        self.assertEqual(dec.state,CodecState.ACTIVE)
        self.assertEqual(dec._backend.calls,0)
        self.assertEqual(dec.decode(access(5))[0].stamp,raw(5).stamp)

    def test_bad_midstream_unit_fails_closed(self):
        dec=self.decoder()
        dec.decode(access())
        with self.assertRaisesRegex(H264Error,"keyframe flag"):
            dec.decode(access(1,key=False,payload=KEY))
        self.assertEqual(dec.state,CodecState.FAILED)
        self.assertTrue(dec._backend.closed)
        with self.assertRaises(H264Error):
            dec.decode(access(2))

    def test_bad_decoded_size_and_native_error_fail_closed(self):
        dec=self.decoder()
        dec._backend.decode=lambda frame,tick:(_Picture(tick,b"short"),)
        with self.assertRaises(H264Error):
            dec.decode(access())
        self.assertEqual(dec.state,CodecState.FAILED)
        enc=self.encoder()
        def fail(*args):
            raise OSError("codec stopped")
        enc._backend.encode=fail
        with self.assertRaisesRegex(H264Error,"codec stopped"):
            enc.encode(raw())
        self.assertEqual(enc.snapshot().errors,1)

    def test_close_discards_pending_idempotently(self):
        enc=self.encoder(delay=2)
        enc.encode(raw())
        enc.close();enc.close()
        self.assertTrue(enc.closed)
        self.assertEqual(enc.snapshot().pending_frames,0)
        self.assertEqual(enc.snapshot().output_frames,0)
        with self.assertRaises(H264Error):
            enc.flush()

    def test_fractional_source_timestamps_preserved(self):
        cfg=VideoConfig(width=32,height=24,fps_num=30000,fps_den=1001)
        with H264Encoder(cfg,backend_factory=FakeEncoder) as enc,H264Decoder(cfg,backend_factory=FakeDecoder) as dec:
            for seq in (0,1,3,9,10):
                original=raw(seq,config=cfg)
                packet,=enc.encode(original)
                recovered,=dec.decode(packet)
                self.assertEqual(recovered.stamp,original.stamp)

    def test_pyav_adapter_configuration_and_packet_timing_with_injected_api(self):
        class NativePacket:
            def __init__(self,payload):
                self.payload=payload
                self.pts=self.dts=self.time_base=None
                self.is_keyframe=False
            def __bytes__(self):
                return self.payload
        class NativePicture:
            def __init__(self,array):
                self.array=array
                self.height,self.width=array.shape[:2]
                self.pts=self.time_base=None
                self.pict_type=0
            def reformat(self,**kwargs):
                self.requested_format=kwargs["format"]
                return self
            def to_ndarray(self,**kwargs):
                self.output_format=kwargs["format"]
                return self.array
        class Context:
            def __init__(self):
                self.closed=False
                self.calls=0
            def open(self):
                self.opened=True
            def close(self):
                self.closed=True
            def encode(self,picture):
                if picture is None:
                    return []
                self.input=picture
                key=self.calls==0 or picture.pict_type==1
                packet=NativePacket(KEY if key else DELTA)
                packet.pts=picture.pts
                packet.time_base=picture.time_base
                packet.is_keyframe=key
                self.calls+=1
                return [packet]
            def decode(self,packet):
                if packet is None:
                    return []
                self.input=packet
                picture=NativePicture(np.full((CFG.height,CFG.width,3),33,dtype=np.uint8))
                picture.pts=packet.pts
                # Real raw decoder may leave time_base unset.
                return [picture]
        contexts={}
        def create(name,mode):
            contexts[name,mode]=Context()
            return contexts[name,mode]
        av=SimpleNamespace(CodecContext=SimpleNamespace(create=create),
                           Packet=NativePacket,
                           VideoFrame=SimpleNamespace(from_ndarray=lambda array,format:NativePicture(array)),
                           video=SimpleNamespace(frame=SimpleNamespace(PictureType=SimpleNamespace(I=1))))
        with patch("adaptive_sdr.multimedia.h264_codec._load_av",return_value=av):
            with H264Encoder(CFG,H264Options(gop_frames=5)) as enc,H264Decoder(CFG) as dec:
                encoder=contexts["libx264","w"]
                decoder=contexts["h264","r"]
                self.assertEqual((encoder.width,encoder.height,encoder.pix_fmt),(32,24,"yuv420p"))
                self.assertEqual((encoder.bit_rate,encoder.gop_size,encoder.max_b_frames),(200000,5,0))
                self.assertEqual(encoder.options["tune"],"zerolatency")
                self.assertEqual(encoder.options["forced-idr"],"1")
                self.assertEqual(encoder.time_base,Fraction(1,15))
                self.assertEqual(decoder.thread_type,"SLICE")
                for seq in (11,14):
                    frame=raw(seq)
                    packet,=enc.encode(frame)
                    self.assertEqual(encoder.input.requested_format,"yuv420p")
                    out,=dec.decode(packet)
                    self.assertEqual(decoder.input.pts,seq-11)
                    self.assertEqual(decoder.input.dts,seq-11)
                    self.assertEqual(decoder.input.time_base,Fraction(1,15))
                    self.assertEqual(out,frame)
                self.assertTrue(enc.request_keyframe())
                forced,=enc.encode(raw(15))
                self.assertTrue(forced.keyframe)
                self.assertEqual(encoder.input.pict_type,1)
                self.assertEqual(enc.flush(),())
                self.assertEqual(dec.flush(),())
        self.assertTrue(encoder.closed)
        self.assertTrue(decoder.closed)


class TestNativeH264(unittest.TestCase):
    def test_native_ffmpeg_annex_b_and_rgb_decode(self):
        executable=shutil.which("ffmpeg")
        if executable is None:
            self.skipTest("FFmpeg executable unavailable")
        inventory=subprocess.run([executable,"-hide_banner","-encoders"],capture_output=True,
                                  timeout=15,check=True).stdout
        if b"libx264" not in inventory:
            self.skipTest("FFmpeg executable libx264 unavailable")
        c=Clock(0)
        src=SyntheticVideoSource(CFG,clock=c)
        src.start(background=False)
        try:
            frames=[]
            for seq in range(8):
                c.ns=CFG.pts_ns(seq)
                src.service()
                frames.append(src.read())
        finally:
            src.close()
        rgb=b"".join(frame.rgb for frame in frames)
        coded=subprocess.run([executable,"-hide_banner","-loglevel","error",
            "-f","rawvideo","-pix_fmt","rgb24","-s","32x24","-r","15","-i","pipe:0",
            "-an","-c:v","libx264","-pix_fmt","yuv420p","-preset","veryfast","-tune","zerolatency",
            "-profile:v","baseline","-b:v","200k","-g","3","-bf","0","-threads","2",
            "-x264-params","annexb=1:repeat-headers=1:bframes=0:scenecut=0:keyint=3:aud=1",
            "-f","h264","pipe:1"],input=rgb,capture_output=True,timeout=20,check=True).stdout
        # Explicit access-unit delimiters are used in this CLI fixture only.
        positions=[m.start() for m in re.finditer(rb"\x00\x00\x00?\x01",coded)
                   if (coded[m.end()]&31)==9]
        self.assertEqual(len(positions),8)
        self.assertEqual(positions[0],0)
        packets=[coded[start:end] for start,end in zip(positions,positions[1:]+[len(coded)])]
        info=[inspect_access_unit(packet) for packet in packets]
        self.assertEqual([i for i,p in enumerate(info) if p.keyframe],[0,3,6])
        decoded=subprocess.run([executable,"-hide_banner","-loglevel","error",
            "-f","h264","-i","pipe:0","-f","rawvideo","-pix_fmt","rgb24","pipe:1"],
            input=coded,capture_output=True,timeout=20,check=True).stdout
        self.assertEqual(len(decoded),len(rgb))
        self.assertNotEqual(decoded,rgb) # H.264 is normally lossy.
        self.assertLess(len(coded),len(rgb))

    def test_native_pyav_software_benchmark(self):
        try:
            import av  # noqa: F401
        except ImportError:
            self.skipTest("PyAV unavailable in this environment")
        result=benchmark(VideoConfig(width=320,height=240,fps_num=15),H264Options(gop_frames=10),frames=32)
        self.assertEqual(result["status"],"PASS")
        self.assertEqual(result["frames"],32)
        self.assertGreaterEqual(result["keyframes"],3)
        self.assertGreater(result["compression_ratio"],1)
        self.assertGreater(result["codec_roundtrip_fps"],0)

    def test_native_pyav_forced_idr_after_feedback_request(self):
        try:
            import av  # noqa: F401
        except ImportError:
            self.skipTest("PyAV unavailable in this environment")
        with H264Encoder(CFG,H264Options(gop_frames=30)) as enc:
            first,=enc.encode(raw(0))
            second,=enc.encode(raw(1))
            self.assertTrue(first.keyframe)
            self.assertFalse(second.keyframe)
            self.assertTrue(enc.request_keyframe())
            forced,=enc.encode(raw(2))
            self.assertTrue(forced.keyframe)
            self.assertTrue(inspect_access_unit(forced.payload).keyframe)

    def test_native_pyav_fractional_rate_and_skipped_source_slots(self):
        try:
            import av  # noqa: F401
        except ImportError:
            self.skipTest("PyAV unavailable in this environment")
        cfg=VideoConfig(width=34,height=26,fps_num=30000,fps_den=1001)
        outputs=[]
        stamps=[]
        with H264Encoder(cfg,H264Options(gop_frames=3)) as enc,H264Decoder(cfg) as dec:
            for seq in (7,8,11,12,15,20):
                original=raw(seq,config=cfg)
                stamps.append(original.stamp)
                for packet in enc.encode(original):
                    outputs.extend(dec.decode(packet))
            for packet in enc.flush():
                outputs.extend(dec.decode(packet))
            outputs.extend(dec.flush())
        self.assertEqual([frame.stamp for frame in outputs],stamps)
        self.assertTrue(all(len(frame.rgb)==cfg.rgb_bytes for frame in outputs))


if __name__=="__main__":
    unittest.main()
