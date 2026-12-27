"""Phase 10.10 — persistent low-latency H.264 (Annex B) video codecs.

PyAV is imported only when constructing a native codec. Raw RGB24 goes in
and complete Annex B access units come out; no container, file, network or
device is opened. Calls on a codec instance must be serialized.
"""
import argparse
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import json
import math
import re
import time

import numpy as np

from adaptive_sdr.multimedia.architecture import (
    VideoConfig, RGB24Frame, EncodedFrame, FrameStamp, MediaKind, MediaCodec,
    MAX_ENCODED_UNIT_BYTES,
)

_START = re.compile(rb"\x00\x00\x00?\x01")
_PRESETS = frozenset(("ultrafast","superfast","veryfast","faster","fast","medium"))
_MAX_NALS = 4096


class H264Error(RuntimeError):
    """Codec operation or access-unit validation failed."""


class H264Unavailable(H264Error):
    """PyAV or the required software codec is unavailable."""


class CodecState(str, Enum):
    ACTIVE = "active"
    DRAINED = "drained"
    FAILED = "failed"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class H264Options:
    preset: str = "veryfast"
    gop_frames: int = 30
    threads: int = 2
    max_pending_frames: int = 4
    max_access_unit_bytes: int = MAX_ENCODED_UNIT_BYTES

    def __post_init__(self):
        if not isinstance(self.preset,str) or self.preset not in _PRESETS:
            raise ValueError("invalid low-latency libx264 preset")
        for value,lo,hi,label in (
            (self.gop_frames,1,600,"GOP size"),
            (self.threads,1,16,"codec threads"),
            (self.max_pending_frames,1,16,"pending frames"),
            (self.max_access_unit_bytes,1,MAX_ENCODED_UNIT_BYTES,"access unit byte limit"),
        ):
            if type(value) is not int or not lo<=value<=hi:
                raise ValueError("invalid "+label)


@dataclass(frozen=True, slots=True)
class AccessUnitInfo:
    nal_types: tuple[int,...]
    keyframe: bool


def inspect_access_unit(payload, *, max_bytes=MAX_ENCODED_UNIT_BYTES):
    """Validate framing and the supported IDR/non-IDR access-unit shape.

    This is a bounded Annex B framing check, not complete H.264 syntax
    validation or a sandbox for an untrusted native decoder.
    """
    if type(max_bytes) is not int or not 1<=max_bytes<=MAX_ENCODED_UNIT_BYTES:
        raise ValueError("invalid access unit byte limit")
    if not isinstance(payload,bytes) or not 1<=len(payload)<=max_bytes:
        raise H264Error("empty, oversized or non-bytes H.264 access unit")
    types=[]
    header_index=None
    for match in _START.finditer(payload):
        if header_index is None:
            if any(memoryview(payload)[:match.start()]):
                raise H264Error("unexpected bytes before Annex B start code")
        elif match.start()<=header_index+1:
            raise H264Error("empty or truncated Annex B NAL unit")
        header_index=match.end()
        if header_index>=len(payload):
            raise H264Error("missing Annex B NAL header")
        header=payload[header_index]
        kind=header&31
        if header&128 or not 1<=kind<=23:
            raise H264Error("invalid Annex B NAL header")
        types.append(kind)
        if len(types)>_MAX_NALS:
            raise H264Error("too many NAL units")
    if not types or len(payload)<=header_index+1:
        raise H264Error("missing or truncated Annex B NAL payload")
    # This adapter produces normal non-partitioned AVC slices, not SVC/MVC,
    # auxiliary pictures or data-partitioned streams.
    if any(kind not in (1,5,6,7,8,9,10,11,12) for kind in types):
        raise H264Error("unsupported H.264 NAL unit type")
    idr=5 in types
    delta=1 in types
    if idr==delta:
        raise H264Error("access unit must contain IDR or non-IDR slices")
    if idr:
        first_slice=types.index(5)
        if 7 not in types[:first_slice] or 8 not in types[:first_slice]:
            raise H264Error("IDR access unit lacks preceding SPS/PPS")
    return AccessUnitInfo(tuple(types),idr)


@dataclass(frozen=True, slots=True)
class _Packet:
    tick: int
    payload: bytes
    keyframe: bool


@dataclass(frozen=True, slots=True)
class _Picture:
    tick: int
    rgb: bytes


@dataclass(frozen=True, slots=True)
class H264Snapshot:
    state: CodecState
    submitted_frames: int
    output_frames: int
    output_bytes: int
    keyframes: int
    pending_frames: int
    errors: int
    error: str | None


def _load_av():
    try:
        import av
    except (ImportError,OSError) as exc:
        raise H264Unavailable("PyAV/FFmpeg is not available in this environment") from exc
    return av


def _codec_tick(item, tick_base):
    pts=getattr(item,"pts",None)
    if type(pts) is not int:
        raise H264Error("native codec output lacks an integer timestamp")
    # A raw decoder can leave frame.time_base unset. Packet timestamps were
    # explicitly supplied in tick_base; when provided, rescale exactly.
    base=getattr(item,"time_base",None)
    result=Fraction(pts)*(Fraction(base) if base is not None else tick_base)/tick_base
    if result.denominator!=1 or not 0<=result.numerator<=2**63-1:
        raise H264Error("native codec output timestamp is outside the expected timeline")
    return result.numerator


def _dispose_context(context):
    # Older PyAV releases may provide an explicit close; modern versions
    # release the native context when its owning Python reference is dropped.
    close=getattr(context,"close",None)
    if callable(close):
        close()


class _PyAvEncoder:
    def __init__(self, config, options):
        self.av=_load_av()
        self.config=config
        self.time_base=Fraction(config.fps_den,config.fps_num)
        self.context=None
        self._force_keyframe=False
        try:
            context=self.av.CodecContext.create("libx264","w")
        except Exception as exc:
            raise H264Unavailable("PyAV libx264 encoder is unavailable") from exc
        self.context=context
        try:
            context.width=config.width
            context.height=config.height
            context.pix_fmt="yuv420p"
            context.time_base=self.time_base
            context.framerate=config.fps
            context.bit_rate=config.bitrate_bps
            context.gop_size=options.gop_frames
            context.max_b_frames=0
            context.thread_count=options.threads
            # Bounded GOP and no automatic scene-cut IDRs. SPS/PPS are
            # repeated in-band so complete IDR units need no container.
            context.options={
                "preset":options.preset,"tune":"zerolatency","profile":"baseline","forced-idr":"1",
                "x264-params":f"annexb=1:repeat-headers=1:bframes=0:scenecut=0:keyint={options.gop_frames}",
            }
            context.open()
        except Exception as exc:
            self.close()
            raise H264Error(f"cannot open low-latency libx264: {exc}") from exc

    def _packets(self, packets):
        for packet in packets:
            yield _Packet(_codec_tick(packet,self.time_base),bytes(packet),bool(packet.is_keyframe))

    def request_keyframe(self):
        if self.context is None:
            raise H264Error("encoder is closed")
        self._force_keyframe=True

    def encode(self, frame, tick):
        rgb=np.frombuffer(frame.rgb,np.uint8).reshape(self.config.height,self.config.width,3)
        picture=self.av.VideoFrame.from_ndarray(rgb,format="rgb24")
        picture=picture.reformat(width=self.config.width,height=self.config.height,format="yuv420p")
        picture.pts=tick
        picture.time_base=self.time_base
        if self._force_keyframe:
            picture.pict_type=self.av.video.frame.PictureType.I
        packets=self.context.encode(picture)
        self._force_keyframe=False
        return self._packets(packets)

    def flush(self):
        return self._packets(self.context.encode(None))

    def close(self):
        if self.context is not None:
            context,self.context=self.context,None
            _dispose_context(context)


class _PyAvDecoder:
    def __init__(self, config, options):
        self.av=_load_av()
        self.config=config
        self.time_base=Fraction(config.fps_den,config.fps_num)
        self.context=None
        try:
            context=self.av.CodecContext.create("h264","r")
        except Exception as exc:
            raise H264Unavailable("PyAV H.264 decoder is unavailable") from exc
        self.context=context
        try:
            context.thread_count=options.threads
            # Avoid frame-thread latency. Slice threading allows a complete
            # picture to be decoded without waiting on later pictures.
            context.thread_type="SLICE"
            context.open()
        except Exception as exc:
            self.close()
            raise H264Error(f"cannot open H.264 decoder: {exc}") from exc

    def _pictures(self, pictures):
        for picture in pictures:
            if (picture.width,picture.height)!=(self.config.width,self.config.height):
                raise H264Error("decoded picture differs from negotiated dimensions")
            if getattr(picture,"is_corrupt",False):
                raise H264Error("native decoder reported a corrupt picture")
            tick=_codec_tick(picture,self.time_base)
            rgb=picture.to_ndarray(format="rgb24")
            if rgb.shape!=(self.config.height,self.config.width,3) or rgb.dtype!=np.uint8:
                raise H264Error("native decoder returned invalid RGB24 pixels")
            yield _Picture(tick,rgb.tobytes())

    def decode(self, frame, tick):
        packet=self.av.Packet(frame.payload)
        packet.pts=tick
        packet.dts=tick
        packet.time_base=self.time_base
        return self._pictures(self.context.decode(packet))

    def flush(self):
        return self._pictures(self.context.decode(None))

    def close(self):
        if self.context is not None:
            context,self.context=self.context,None
            _dispose_context(context)


class _Codec:
    def __init__(self, config, options, backend_factory, default_factory):
        self.config=VideoConfig() if config is None else config
        self.options=H264Options() if options is None else options
        if not isinstance(self.config,VideoConfig) or not isinstance(self.options,H264Options):
            raise ValueError("expected VideoConfig and H264Options")
        if backend_factory is not None and not callable(backend_factory):
            raise ValueError("invalid codec backend factory")
        self._backend=(backend_factory or default_factory)(self.config,self.options)
        self._state=CodecState.ACTIVE
        self._last=None
        self._first_sequence=self._offset=None
        self._pending={}
        self._submitted=self._output=self._output_bytes=self._keyframes=self._errors=0
        self._error=None

    @property
    def state(self):
        return self._state

    @property
    def closed(self):
        return self._state==CodecState.CLOSED

    def snapshot(self):
        return H264Snapshot(self._state,self._submitted,self._output,self._output_bytes,
                            self._keyframes,len(self._pending),self._errors,self._error)

    def _active(self):
        if self._state!=CodecState.ACTIVE:
            raise H264Error(f"H.264 codec is {self._state.value}")

    def _validate_stamp(self, stamp):
        if not isinstance(stamp,FrameStamp):
            raise ValueError("expected FrameStamp")
        relative=self.config.pts_ns(stamp.sequence)
        offset=stamp.pts_ns-relative
        if offset<0 or stamp.duration_ns!=self.config.pts_ns(stamp.sequence+1)-relative:
            raise ValueError("H.264 codec requires fixed configured frame cadence")
        if self._offset is not None and offset!=self._offset:
            raise ValueError("H.264 presentation offset changed midstream")
        if self._last is not None and (stamp.sequence<=self._last.sequence or
                stamp.pts_ns<self._last.end_pts_ns or stamp.captured_ns<self._last.captured_ns):
            raise ValueError("duplicate or backwards H.264 timeline")
        tick=stamp.sequence-(self._first_sequence if self._first_sequence is not None else stamp.sequence)
        if not 0<=tick<=2**63-1:
            raise ValueError("H.264 timeline is outside native timestamp bounds")
        return tick,offset

    def _admit(self, stamp, keyframe=False):
        tick,offset=self._validate_stamp(stamp)
        if len(self._pending)>=self.options.max_pending_frames:
            self._fail(H264Error("H.264 pending-frame limit exceeded"))
        if self._first_sequence is None:
            self._first_sequence=stamp.sequence
            self._offset=offset
        self._pending[tick]=(stamp,keyframe)
        self._last=stamp
        self._submitted+=1
        return tick

    def _match(self,tick):
        # No B-frames or frame-thread reorder are expected. Fail closed
        # rather than fabricate sequence/timing for an unexpected output.
        if type(tick) is not int or not self._pending or tick!=next(iter(self._pending)):
            raise H264Error("unexpected, duplicate or reordered native codec timestamp")
        return self._pending.pop(tick)

    def _fail(self,exc):
        self._state=CodecState.FAILED
        self._errors+=1
        self._error=f"{type(exc).__name__}: {exc}"
        self._pending.clear()
        try:
            self._backend.close()
        except Exception as close_error:
            self._error+=f"; cleanup: {close_error}"
        raise H264Error(self._error) from exc

    def flush(self):
        """Drain delayed output once; no encoding/decoding after draining."""
        if self._state==CodecState.DRAINED:
            return ()
        self._active()
        try:
            result=self._collect(self._backend.flush())
            if self._pending:
                raise H264Error("native codec drain did not return all pending frames")
            self._state=CodecState.DRAINED
            return result
        except Exception as exc:
            self._fail(exc)

    def close(self):
        """Discard pending output without flushing; close is idempotent."""
        if self._state==CodecState.CLOSED:
            return
        self._pending.clear()
        try:
            self._backend.close()
        except Exception as exc:
            self._state=CodecState.FAILED
            self._error=f"codec close: {exc}"
            raise H264Error(self._error) from exc
        self._state=CodecState.CLOSED

    def __enter__(self):
        self._active()
        return self

    def __exit__(self,exc_type,exc,tb):
        self.close()


class H264Encoder(_Codec):
    """Persistent RGB24 -> H.264 Annex B, fixed configured frame cadence."""
    def __init__(self,config=None,options=None,*,backend_factory=None):
        super().__init__(config,options,backend_factory,_PyAvEncoder)
        self._force_requested=False
        self._force_tick=None

    def request_keyframe(self):
        """Force the next submitted picture to be an IDR access unit."""
        self._active()
        if self._force_requested or self._force_tick is not None:
            return False
        request=getattr(self._backend,"request_keyframe",None)
        if not callable(request):
            raise H264Error("encoder backend cannot force an IDR keyframe")
        try:
            request()
        except Exception as exc:
            self._fail(exc)
        self._force_requested=True
        return True

    def _collect(self,packets):
        result=[]
        for packet in packets:
            if not isinstance(packet,_Packet) or type(packet.keyframe) is not bool:
                raise H264Error("invalid native access-unit result")
            info=inspect_access_unit(packet.payload,max_bytes=self.options.max_access_unit_bytes)
            if packet.keyframe!=info.keyframe:
                raise H264Error("native keyframe flag disagrees with IDR slices")
            if packet.tick==self._force_tick:
                if not info.keyframe:
                    raise H264Error("forced keyframe request did not produce an IDR")
                self._force_tick=None
            if self._output==0 and not info.keyframe:
                raise H264Error("encoder did not start with an IDR access unit")
            stamp,_=self._match(packet.tick)
            result.append(EncodedFrame(MediaKind.VIDEO,MediaCodec.H264,self.config,stamp,
                                       packet.payload,info.keyframe))
            self._output+=1
            self._output_bytes+=len(packet.payload)
            self._keyframes+=int(info.keyframe)
        return tuple(result)

    def encode(self,frame):
        self._active()
        if not isinstance(frame,RGB24Frame) or frame.config!=self.config:
            raise ValueError("expected a matching RGB24 video frame")
        tick=self._admit(frame.stamp)
        if self._force_requested:
            self._force_tick=tick
            self._force_requested=False
        try:
            return self._collect(self._backend.encode(frame,tick))
        except Exception as exc:
            self._fail(exc)


class H264Decoder(_Codec):
    """Persistent H.264 Annex B -> RGB24 with exact original metadata."""
    def __init__(self,config=None,options=None,*,backend_factory=None):
        super().__init__(config,options,backend_factory,_PyAvDecoder)

    def _collect(self,pictures):
        result=[]
        for picture in pictures:
            if not isinstance(picture,_Picture):
                raise H264Error("invalid native decoded picture")
            stamp,keyframe=self._match(picture.tick)
            result.append(RGB24Frame(self.config,stamp,picture.rgb))
            self._output+=1
            self._output_bytes+=len(picture.rgb)
            self._keyframes+=int(keyframe)
        return tuple(result)

    def decode(self,frame):
        self._active()
        if (not isinstance(frame,EncodedFrame) or frame.kind!=MediaKind.VIDEO
                or frame.codec!=MediaCodec.H264 or frame.config!=self.config):
            raise ValueError("expected matching H.264 video access unit")
        self._validate_stamp(frame.stamp)
        try:
            info=inspect_access_unit(frame.payload,max_bytes=self.options.max_access_unit_bytes)
            if info.keyframe!=frame.keyframe:
                raise H264Error("received keyframe flag disagrees with IDR slices")
            if self._submitted==0 and not info.keyframe:
                raise H264Error("decoder must start with an IDR access unit")
        except H264Error as exc:
            # Reject an initial delta without touching the native context.
            # Midstream invalid input may break the reference chain; fail
            # closed. Explicit recovery is a separate milestone.
            if self._submitted:
                self._fail(exc)
            raise
        tick=self._admit(frame.stamp,info.keyframe)
        try:
            return self._collect(self._backend.decode(frame,tick))
        except Exception as exc:
            self._fail(exc)


def benchmark(config=None,options=None,*,frames=60):
    """Native software round trip over original synthetic RGB24 frames."""
    from adaptive_sdr.multimedia.video_sources import SyntheticVideoSource
    config=VideoConfig() if config is None else config
    options=H264Options() if options is None else options
    if type(frames) is not int or not 1<=frames<=600:
        raise ValueError("benchmark frame count must be 1..600")
    clock=[0]
    source=SyntheticVideoSource(config,clock=lambda:clock[0])
    originals={}
    encoded_bytes=decoded_count=keyframes=0
    errors=[]
    encode_times=[]
    decode_times=[]
    def accept(output):
        nonlocal decoded_count
        for raw in output:
            original=originals.pop(raw.stamp.sequence,None)
            if original is None or original.stamp!=raw.stamp or raw.config!=config:
                raise H264Error("benchmark metadata mismatch")
            difference=np.frombuffer(original.rgb,np.uint8).astype(np.float32)-np.frombuffer(raw.rgb,np.uint8)
            errors.append(float(np.mean(difference*difference)))
            decoded_count+=1
    def send(packets,decoder):
        nonlocal encoded_bytes,keyframes
        for packet in packets:
            encoded_bytes+=len(packet.payload)
            keyframes+=int(packet.keyframe)
            start=time.perf_counter_ns()
            output=decoder.decode(packet)
            decode_times.append(time.perf_counter_ns()-start)
            accept(output)
    with H264Encoder(config,options) as encoder,H264Decoder(config,options) as decoder:
        source.start(background=False)
        try:
            for seq in range(frames):
                clock[0]=config.pts_ns(seq)
                source.service()
                raw=source.read()
                if raw is None:
                    raise H264Error("benchmark source failed to produce a frame")
                originals[seq]=raw
                start=time.perf_counter_ns()
                packets=encoder.encode(raw)
                encode_times.append(time.perf_counter_ns()-start)
                send(packets,decoder)
            start=time.perf_counter_ns()
            tail=encoder.flush()
            encode_times.append(time.perf_counter_ns()-start)
            send(tail,decoder)
            start=time.perf_counter_ns()
            tail=decoder.flush()
            decode_times.append(time.perf_counter_ns()-start)
            accept(tail)
        finally:
            source.close()
    if decoded_count!=frames or originals or encoded_bytes<=0 or not keyframes:
        raise H264Error("native H.264 round trip was incomplete")
    seconds=config.pts_ns(frames)/1e9
    mse=sum(errors)/frames
    raw_bytes=frames*config.rgb_bytes
    encode_ms=sum(encode_times)/1e6
    decode_ms=sum(decode_times)/1e6
    return {"status":"PASS","encoder":"libx264","decoder":"h264",
            "width":config.width,"height":config.height,"fps":float(config.fps),
            "frames":frames,"keyframes":keyframes,"target_bitrate_bps":config.bitrate_bps,
            "raw_rgb_bytes":raw_bytes,"encoded_bytes":encoded_bytes,
            "compression_ratio":raw_bytes/encoded_bytes,"measured_encoded_bitrate_bps":encoded_bytes*8/seconds,
            "psnr_db":None if mse==0 else 10*math.log10(255**2/mse),
            "encode_ms_per_frame":encode_ms/frames,"decode_ms_per_frame":decode_ms/frames,
            "codec_roundtrip_fps":frames*1000/max(1e-9,encode_ms+decode_ms)}


def main():
    parser=argparse.ArgumentParser(description="Native webcam-free H.264 software round-trip benchmark")
    parser.add_argument("--frames",type=int,default=60)
    parser.add_argument("--width",type=int,default=320)
    parser.add_argument("--height",type=int,default=240)
    parser.add_argument("--fps",type=int,default=15)
    parser.add_argument("--bitrate",type=int,default=200000)
    parser.add_argument("--gop",type=int,default=30)
    parser.add_argument("--preset",default="veryfast")
    args=parser.parse_args()
    report=benchmark(VideoConfig(args.width,args.height,args.fps,1,args.bitrate),
                     H264Options(preset=args.preset,gop_frames=args.gop),frames=args.frames)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
