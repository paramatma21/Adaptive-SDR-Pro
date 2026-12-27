"""Phase 10.1 — local, device-independent audio/video service architecture.

These types are not the on-air multimedia packet format. Actual capture,
codecs, packetization, playback and radio I/O are separate milestones.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, TypeVar
from fractions import Fraction

from adaptive_sdr.mac.architecture import (
    DeliveryPolicy, MacLimits, ServiceRequest, ServiceIndication, UINT64_MAX, _uint,
)
from adaptive_sdr.mac.sequencing import SEQUENCED_OVERHEAD_BYTES
from adaptive_sdr.phy.advanced_frame import MAX_PAYLOAD

NS_PER_SECOND=1_000_000_000
MAX_ENCODED_UNIT_BYTES=4*1024*1024
MAX_VIDEO_PIXELS=1920*1080


def _positive(v,minimum,maximum,label):
    if type(v) is not int or not minimum<=v<=maximum:
        raise ValueError('invalid '+label)


def _time(v,label):
    _uint(v,UINT64_MAX,label)


class MediaKind(str,Enum):
    AUDIO='audio'
    VIDEO='video'


class MediaCodec(str,Enum):
    OPUS='opus'
    H264='h264'


class MediaRoute(str,Enum):
    AUDIO='audio'
    VIDEO='video'
    CONTROL='control'

    @property
    def stream_id(self):
        return {MediaRoute.AUDIO:1,MediaRoute.VIDEO:2,MediaRoute.CONTROL:3}[self]

    @property
    def policy(self):
        return DeliveryPolicy.RELIABLE if self==MediaRoute.CONTROL else DeliveryPolicy.BEST_EFFORT

    @classmethod
    def from_kind(cls,kind):
        if not isinstance(kind,MediaKind): raise ValueError('invalid media kind')
        return cls(kind.value)

    @classmethod
    def from_stream(cls,stream_id):
        for route in cls:
            if type(stream_id) is int and route.stream_id==stream_id: return route
        raise ValueError('not a multimedia stream')


@dataclass(frozen=True,slots=True)
class FrameStamp:
    """Per-track sequence and relative media timeline; local capture clock.

    pts_ns is relative to the media session. captured_ns is a local
    monotonic-clock observation, never interpreted as a peer clock.
    """
    sequence: int
    pts_ns: int
    duration_ns: int
    captured_ns: int

    def __post_init__(self):
        _time(self.sequence,'frame sequence')
        _time(self.pts_ns,'media PTS')
        _positive(self.duration_ns,1,UINT64_MAX,'frame duration')
        _time(self.captured_ns,'capture time')
        if self.pts_ns+self.duration_ns>UINT64_MAX:
            raise ValueError('media timestamp overflow')

    @property
    def end_pts_ns(self):
        return self.pts_ns+self.duration_ns


@dataclass(frozen=True,slots=True)
class AudioConfig:
    sample_rate_hz: int=48000
    channels: int=1
    frame_ms: int=20
    bitrate_bps: int=24000

    def __post_init__(self):
        if type(self.sample_rate_hz) is not int or self.sample_rate_hz not in (8000,12000,16000,24000,48000):
            raise ValueError('unsupported Opus PCM sample rate')
        _positive(self.channels,1,2,'audio channels')
        if type(self.frame_ms) is not int or self.frame_ms not in (10,20,40,60):
            raise ValueError('unsupported integer Opus frame duration')
        _positive(self.bitrate_bps,6000,256000,'audio bitrate')

    @property
    def samples_per_channel(self):
        return self.sample_rate_hz*self.frame_ms//1000

    @property
    def pcm_bytes(self):
        return self.samples_per_channel*self.channels*2

    @property
    def duration_ns(self):
        return self.frame_ms*1_000_000

    def stamp(self,sequence,captured_ns,*,pts_offset_ns=0):
        _time(sequence,'audio sequence'); _time(pts_offset_ns,'audio PTS offset')
        return FrameStamp(sequence,pts_offset_ns+sequence*self.duration_ns,
                          self.duration_ns,captured_ns)


@dataclass(frozen=True,slots=True)
class VideoConfig:
    width: int=320
    height: int=240
    fps_num: int=15
    fps_den: int=1
    bitrate_bps: int=200000

    def __post_init__(self):
        _positive(self.width,16,1920,'video width')
        _positive(self.height,16,1920,'video height')
        if self.width%2 or self.height%2 or self.width*self.height>MAX_VIDEO_PIXELS:
            raise ValueError('H.264 dimensions must be even and within pixel limit')
        _positive(self.fps_num,1,120000,'frame-rate numerator')
        _positive(self.fps_den,1,1001,'frame-rate denominator')
        if not 1<=self.fps<=60: raise ValueError('frame rate outside 1..60 fps')
        _positive(self.bitrate_bps,10000,10000000,'video bitrate')

    @property
    def fps(self):
        return Fraction(self.fps_num,self.fps_den)

    @property
    def rgb_bytes(self):
        return self.width*self.height*3

    def pts_ns(self,sequence):
        _time(sequence,'video sequence')
        pts=sequence*NS_PER_SECOND*self.fps_den//self.fps_num
        _time(pts,'video PTS')
        return pts

    def stamp(self,sequence,captured_ns,*,pts_offset_ns=0):
        _time(sequence,'video sequence'); _time(pts_offset_ns,'video PTS offset')
        pts=self.pts_ns(sequence)
        # Independent integer boundaries prevent accumulated frame-period
        # rounding drift at 15 fps, 30000/1001 fps, etc.
        duration=self.pts_ns(sequence+1)-pts
        return FrameStamp(sequence,pts_offset_ns+pts,duration,captured_ns)


@dataclass(frozen=True,slots=True)
class PCM16Frame:
    config: AudioConfig
    stamp: FrameStamp
    pcm: bytes

    def __post_init__(self):
        if (not isinstance(self.config,AudioConfig) or not isinstance(self.stamp,FrameStamp)
                or self.stamp.duration_ns!=self.config.duration_ns
                or not isinstance(self.pcm,bytes) or len(self.pcm)!=self.config.pcm_bytes):
            raise ValueError('expected one exact interleaved little-endian PCM16 frame')


@dataclass(frozen=True,slots=True)
class RGB24Frame:
    config: VideoConfig
    stamp: FrameStamp
    rgb: bytes

    def __post_init__(self):
        if (not isinstance(self.config,VideoConfig) or not isinstance(self.stamp,FrameStamp)
                or not isinstance(self.rgb,bytes) or len(self.rgb)!=self.config.rgb_bytes):
            raise ValueError('expected exact packed top-down RGB24 frame')
        # A source may use a nonzero PTS offset or actual frame duration;
        # bounds protect buffering while allowing variable-rate input.
        if not 1<=self.stamp.duration_ns<=NS_PER_SECOND:
            raise ValueError('invalid video frame duration')


@dataclass(frozen=True,slots=True)
class EncodedFrame:
    """Complete codec access unit, not a MAC SDU or wire packet."""
    kind: MediaKind
    codec: MediaCodec
    config: AudioConfig|VideoConfig
    stamp: FrameStamp
    payload: bytes
    keyframe: bool=False

    def __post_init__(self):
        if not isinstance(self.kind,MediaKind) or not isinstance(self.codec,MediaCodec):
            raise ValueError('invalid encoded media kind or codec')
        if not isinstance(self.stamp,FrameStamp) or type(self.keyframe) is not bool:
            raise ValueError('invalid encoded frame metadata')
        if not isinstance(self.payload,bytes) or not 1<=len(self.payload)<=MAX_ENCODED_UNIT_BYTES:
            raise ValueError('invalid or oversized encoded access unit')
        if self.kind==MediaKind.AUDIO:
            if (self.codec!=MediaCodec.OPUS or not isinstance(self.config,AudioConfig)
                    or self.stamp.duration_ns!=self.config.duration_ns or self.keyframe):
                raise ValueError('invalid Opus audio access unit')
        elif (self.codec!=MediaCodec.H264 or not isinstance(self.config,VideoConfig)
                or self.stamp.duration_ns>NS_PER_SECOND):
            raise ValueError('invalid H.264 video access unit')


@dataclass(frozen=True,slots=True)
class MediaSessionConfig:
    audio: AudioConfig|None=AudioConfig()
    video: VideoConfig|None=VideoConfig()
    audio_max_age_ns: int=100_000_000
    video_max_age_ns: int=250_000_000
    max_encoded_unit_bytes: int=MAX_ENCODED_UNIT_BYTES

    def __post_init__(self):
        if self.audio is None and self.video is None: raise ValueError('at least one media track required')
        if self.audio is not None and not isinstance(self.audio,AudioConfig): raise ValueError('invalid audio config')
        if self.video is not None and not isinstance(self.video,VideoConfig): raise ValueError('invalid video config')
        _positive(self.audio_max_age_ns,1,NS_PER_SECOND*10,'audio maximum age')
        _positive(self.video_max_age_ns,1,NS_PER_SECOND*10,'video maximum age')
        _positive(self.max_encoded_unit_bytes,1,MAX_ENCODED_UNIT_BYTES,'encoded unit limit')

    def track_config(self,kind):
        if not isinstance(kind,MediaKind): raise ValueError('invalid media kind')
        return self.audio if kind==MediaKind.AUDIO else self.video

    def max_age_ns(self,kind):
        if not isinstance(kind,MediaKind): raise ValueError('invalid media kind')
        return self.audio_max_age_ns if kind==MediaKind.AUDIO else self.video_max_age_ns


class MediaSessionState(str,Enum):
    NEW='new'
    ACTIVE='active'
    CLOSED='closed'


class FrameDisposition(str,Enum):
    READY='ready'
    DISABLED='track_disabled'
    STALE='stale_frame'
    OUT_OF_ORDER='out_of_order'
    TOO_LARGE='oversized_unit'
    CLOSED='closed'


@dataclass(frozen=True,slots=True)
class FrameAdmission:
    disposition: FrameDisposition
    deadline_ns: int|None=None

    @property
    def ready(self):
        return self.disposition==FrameDisposition.READY


@dataclass(frozen=True,slots=True)
class TrackSnapshot:
    kind: MediaKind
    enabled: bool
    last_sequence: int|None
    ready_frames: int
    disabled_frames: int
    stale_frames: int
    out_of_order_frames: int
    oversized_frames: int
    closed_frames: int


@dataclass(frozen=True,slots=True)
class MediaSessionSnapshot:
    state: MediaSessionState
    observed_ns: int
    started_ns: int|None
    tracks: tuple[TrackSnapshot,...]


class MediaSession:
    """Local frame admission/lifecycle; no capture, encoder or MAC side effects.

    A session starts with all configured transmit tracks disabled. The
    application explicitly enables them. Sequence/PTS history survives
    disable/re-enable so delayed frames cannot revive stale media. Frames
    captured before the current enable transition are not admitted.
    READY means eligible for later packetization, never sent or delivered.
    Serialize calls on a local monotonic clock.
    """
    def __init__(self,config=None):
        if config is not None and not isinstance(config,MediaSessionConfig):
            raise ValueError('expected media session configuration')
        self.config=config if config is not None else MediaSessionConfig()
        self._state=MediaSessionState.NEW
        self._clock=self._started=None
        self._enabled={k:False for k in MediaKind if self.config.track_config(k) is not None}
        self._enabled_since={k:None for k in self._enabled}
        self._last={}
        self._counts={k:{d:0 for d in FrameDisposition} for k in self._enabled}

    def _advance(self,now_ns):
        _time(now_ns,'media clock')
        if self._clock is not None and now_ns<self._clock: raise ValueError('media clock moved backwards')
        self._clock=now_ns

    def start(self,now_ns):
        self._advance(now_ns)
        if self._state!=MediaSessionState.NEW: raise ValueError('media session cannot restart')
        self._state=MediaSessionState.ACTIVE; self._started=now_ns

    def enable(self,kind,enabled,now_ns):
        self._advance(now_ns)
        if self._state!=MediaSessionState.ACTIVE: raise ValueError('media session not active')
        if not isinstance(kind,MediaKind) or kind not in self._enabled or type(enabled) is not bool:
            raise ValueError('invalid or unconfigured media track')
        if enabled!=self._enabled[kind]:
            self._enabled_since[kind]=now_ns if enabled else None
        self._enabled[kind]=enabled

    def close(self,now_ns):
        self._advance(now_ns)
        self._state=MediaSessionState.CLOSED
        for k in self._enabled:
            self._enabled[k]=False; self._enabled_since[k]=None

    def _result(self,kind,disposition,deadline=None):
        if kind in self._counts: self._counts[kind][disposition]+=1
        return FrameAdmission(disposition,deadline)

    def admit(self,frame,now_ns):
        if not isinstance(frame,EncodedFrame): raise ValueError('expected encoded access unit')
        self._advance(now_ns)
        kind=frame.kind
        if self._state!=MediaSessionState.ACTIVE: return self._result(kind,FrameDisposition.CLOSED)
        if self.config.track_config(kind)!=frame.config: raise ValueError('unconfigured or mismatched media format')
        stamp=frame.stamp
        if not self._started<=stamp.captured_ns<=now_ns:
            raise ValueError('frame capture outside active session or in future')
        deadline=min(UINT64_MAX,stamp.captured_ns+self.config.max_age_ns(kind))
        prev=self._last.get(kind)
        if prev is not None and (stamp.sequence<=prev.sequence or stamp.pts_ns<prev.end_pts_ns
                                 or stamp.captured_ns<prev.captured_ns):
            return self._result(kind,FrameDisposition.OUT_OF_ORDER,deadline)
        # Consume valid timeline positions even for disabled/expired frames;
        # a later duplicate cannot become fresh merely by enabling the track.
        self._last[kind]=stamp
        if not self._enabled[kind] or stamp.captured_ns<self._enabled_since[kind]:
            return self._result(kind,FrameDisposition.DISABLED,deadline)
        if now_ns>deadline: return self._result(kind,FrameDisposition.STALE,deadline)
        if len(frame.payload)>self.config.max_encoded_unit_bytes:
            return self._result(kind,FrameDisposition.TOO_LARGE,deadline)
        return self._result(kind,FrameDisposition.READY,deadline)

    def snapshot(self,now_ns):
        self._advance(now_ns)
        tracks=[]
        for k,enabled in self._enabled.items():
            c=self._counts[k]; last=self._last.get(k)
            tracks.append(TrackSnapshot(k,enabled,last.sequence if last else None,
                          c[FrameDisposition.READY],c[FrameDisposition.DISABLED],c[FrameDisposition.STALE],
                          c[FrameDisposition.OUT_OF_ORDER],c[FrameDisposition.TOO_LARGE],c[FrameDisposition.CLOSED]))
        return MediaSessionSnapshot(self._state,now_ns,self._started,tuple(tracks))


@dataclass(frozen=True,slots=True)
class MediaMacBudget:
    """Bound already-packetized SDUs by negotiated PDU geometry.

    The fragment allowance is conservative (one by default); the caller
    may derive a larger budget from the live FlowController window.
    It does not reserve queue capacity or bypass credit/ARQ admission.
    """
    agreed_pdu_bytes: int
    max_sdu_bytes: int=MacLimits().max_sdu_bytes
    max_fragments: int=1

    def __post_init__(self):
        _positive(self.agreed_pdu_bytes,SEQUENCED_OVERHEAD_BYTES+1,MAX_PAYLOAD,'negotiated PDU limit')
        _positive(self.max_sdu_bytes,1,2**32-1,'MAC SDU limit')
        _positive(self.max_fragments,1,65536,'fragment allowance')

    @property
    def fragment_payload_bytes(self):
        return self.agreed_pdu_bytes-SEQUENCED_OVERHEAD_BYTES

    @property
    def max_payload_bytes(self):
        return min(self.max_sdu_bytes,self.fragment_payload_bytes*self.max_fragments)

    def request(self,route,request_id,packetized_payload,submitted_ns):
        """Wrap bytes from a future media packetizer for existing MAC submit."""
        if not isinstance(route,MediaRoute): raise ValueError('invalid media route')
        if not isinstance(packetized_payload,bytes) or not 1<=len(packetized_payload)<=self.max_payload_bytes:
            raise ValueError('packetized media SDU exceeds current MAC budget')
        return ServiceRequest(request_id,route.stream_id,packetized_payload,route.policy,submitted_ns)

    def receive(self,indication):
        """Identify an existing MAC indication without interpreting wire data."""
        if not isinstance(indication,ServiceIndication): raise ValueError('expected MAC service indication')
        return MediaRoute.from_stream(indication.stream_id),indication.payload


RawFrame=PCM16Frame|RGB24Frame
SourceFrame=TypeVar('SourceFrame',covariant=True)
InputFrame=TypeVar('InputFrame',contravariant=True)
OutputFrame=TypeVar('OutputFrame',covariant=True)


class FrameSource(Protocol[SourceFrame]):
    """Opt-in source adapter; None means no currently available frame."""
    def start(self)->None: ...
    def read(self)->SourceFrame|None: ...
    def close(self)->None: ...


class FrameEncoder(Protocol[InputFrame]):
    def encode(self,frame:InputFrame)->tuple[EncodedFrame,...]: ...
    def flush(self)->tuple[EncodedFrame,...]: ...
    def close(self)->None: ...


class FrameDecoder(Protocol[OutputFrame]):
    def decode(self,frame:EncodedFrame)->tuple[OutputFrame,...]: ...
    def flush(self)->tuple[OutputFrame,...]: ...
    def close(self)->None: ...


class FrameSink(Protocol[InputFrame]):
    def start(self)->None: ...
    def write(self,frame:InputFrame)->None: ...
    def close(self)->None: ...
