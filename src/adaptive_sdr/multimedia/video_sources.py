"""Phase 10.9 — opt-in fixed-cadence RGB24 video sources, no webcam.

A single producer owns acquisition. The application reads the newest
available immutable frame; older frames are dropped rather than queued.
No source sends data, records the desktop, or opens an SDR.
"""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path
import threading
import time

import numpy as np

from adaptive_sdr.mac.architecture import UINT64_MAX, _uint
from adaptive_sdr.multimedia.architecture import NS_PER_SECOND, RGB24Frame, VideoConfig
from adaptive_sdr.multimedia.media_timeline import MediaSessionTimeline


class VideoSourceError(RuntimeError):
    """Source opening, acquisition or resource-release failure."""


class VideoSourceState(str, Enum):
    NEW = "new"
    ACTIVE = "active"
    EOF = "eof"
    FAILED = "failed"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class VideoSourceSnapshot:
    state: VideoSourceState
    next_due_ns: int | None
    worker_alive: bool
    queued_frames: int
    produced_frames: int
    delivered_frames: int
    overwritten_frames: int
    expired_frames: int
    skipped_slots: int
    unavailable_slots: int
    decoded_input_frames: int
    timestamp_repairs: int
    decode_budget_hits: int
    error: str | None


_EOF = object()


def _fit_size(width, height, target):
    """Integer aspect-preserving fit, leaving at most one pixel asymmetry."""
    if type(width) is not int or type(height) is not int or min(width,height) < 1:
        raise VideoSourceError("invalid source image dimensions")
    if width*target.height >= height*target.width:
        return target.width, max(1, height*target.width//width)
    return max(1, width*target.height//height), target.height


def _letterbox(rgb, width, height, target):
    if len(rgb) != width*height*3:
        raise VideoSourceError("invalid packed RGB image")
    if (width,height) == (target.width,target.height):
        return bytes(rgb)
    source = np.frombuffer(rgb,dtype=np.uint8).reshape(height,width,3)
    result = np.zeros((target.height,target.width,3),dtype=np.uint8)
    y,x = (target.height-height)//2,(target.width-width)//2
    result[y:y+height,x:x+width,:] = source
    return result.tobytes()


class ScheduledVideoSource:
    """Explicit start; worker default, manual service for deterministic tests.

    Acquisition may block inside a native backend, but read() never waits
    for acquisition. Exactly one latest-frame slot is maintained. The
    source is single-use. No backend resource is opened in __init__.
    """
    def __init__(self, config=None, *, pts_offset_ns=0, timeline=None,
                 max_age_ns=250_000_000, clock=time.monotonic_ns):
        self.config = VideoConfig() if config is None else config
        if not isinstance(self.config, VideoConfig) or not callable(clock):
            raise ValueError("invalid video configuration or clock")
        if timeline is not None and not isinstance(timeline, MediaSessionTimeline):
            raise ValueError("timeline must be a MediaSessionTimeline")
        if timeline is not None and pts_offset_ns != 0:
            raise ValueError("pts_offset_ns cannot be combined with a shared timeline")
        _uint(pts_offset_ns,UINT64_MAX,"video presentation offset")
        if type(max_age_ns) is not int or not 1 <= max_age_ns <= 10*NS_PER_SECOND:
            raise ValueError("invalid local frame age limit")
        self.pts_offset_ns, self.max_age_ns = pts_offset_ns, max_age_ns
        self.timeline = timeline
        self._clock = clock
        self._lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._producer = threading.Lock()
        self._stop = threading.Event()
        self._worker = None
        self._state = VideoSourceState.NEW
        self._anchor = self._last_now = None
        self._next = 0
        self._frame = None
        self._error = None
        self._produced = self._delivered = self._overwritten = 0
        self._expired = self._skipped = self._unavailable = 0
        self._decoded = self._repairs = self._budget_hits = 0

    def _now(self):
        # Called with the short state lock held, even for the consumer.
        now = self._clock()
        _uint(now,UINT64_MAX,"local video clock")
        if self._last_now is not None and now < self._last_now:
            raise VideoSourceError("local video clock moved backwards")
        self._last_now = now
        return now

    def _open(self):
        pass

    def _close(self):
        pass

    def _acquire(self, sequence, relative_pts_ns):
        raise NotImplementedError

    def _due(self):
        if self._state != VideoSourceState.ACTIVE:
            return None
        return self._anchor+self.config.pts_ns(self._next)

    def _fail(self, exc):
        with self._lock:
            if self._state != VideoSourceState.CLOSED:
                self._state = VideoSourceState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            self._frame = None
            self._stop.set()

    def start(self, *, background=True):
        if type(background) is not bool:
            raise ValueError("background must be boolean")
        with self._lifecycle:
            with self._lock:
                if self._state != VideoSourceState.NEW:
                    raise VideoSourceError("video source cannot restart")
            try:
                self._open()
                with self._lock:
                    self._anchor = self._now()
                    self._state = VideoSourceState.ACTIVE
                if background:
                    self._worker = threading.Thread(target=self._run,name="asdr-video-source",daemon=True)
                    self._worker.start()
            except Exception as exc:
                self._fail(exc)
                try:
                    self._close()
                except Exception as cleanup:
                    with self._lock:
                        self._error += f"; cleanup: {cleanup}"
                raise VideoSourceError(self._error) from exc

    def _tick(self):
        # Only the producer lock is held across potentially slow capture.
        # The consumer uses a separate short state/queue lock.
        with self._producer:
            with self._lock:
                if self._state != VideoSourceState.ACTIVE:
                    return
                now = self._now()
                if now < self._due():
                    return
                elapsed = now-self._anchor
                # floor(sequence * denominator / numerator) <= elapsed.
                # The +1 and -1 account for integer ns boundary rounding.
                latest = ((elapsed+1)*self.config.fps_num-1)//(NS_PER_SECOND*self.config.fps_den)
                seq = max(self._next,latest)
                self._skipped += seq-self._next
                self._next = seq+1
                stamp = (self.timeline.stamp_video(seq, now, self.config)
                         if self.timeline is not None else
                         self.config.stamp(seq,now,pts_offset_ns=self.pts_offset_ns))
                relative = self.config.pts_ns(seq)
            rgb = self._acquire(seq,relative)
            with self._lock:
                if self._state != VideoSourceState.ACTIVE:
                    return
                after = self._now()
                if rgb is _EOF:
                    self._state = VideoSourceState.EOF
                    self._stop.set()
                    return
                if rgb is None:
                    self._unavailable += 1
                    return
                frame = RGB24Frame(self.config,stamp,rgb)
                if after-now > self.max_age_ns:
                    self._expired += 1
                    return
                if self._frame is not None:
                    if after-self._frame.stamp.captured_ns > self.max_age_ns:
                        self._expired += 1
                    else:
                        self._overwritten += 1
                self._frame = frame
                self._produced += 1

    def service(self):
        """Manual-clock mode only; acquisition itself may block."""
        if self._worker is not None:
            raise VideoSourceError("background producer owns acquisition")
        with self._lock:
            if self._state != VideoSourceState.ACTIVE:
                if self._state == VideoSourceState.EOF:
                    return
                raise VideoSourceError("video source is not active")
        try:
            self._tick()
        except Exception as exc:
            self._fail(exc)
            raise VideoSourceError(self._error) from exc

    def _run(self):
        try:
            while not self._stop.is_set():
                self._tick()
                with self._lock:
                    due = self._due()
                    if due is None:
                        break
                    now = self._now()
                # A late worker skips elapsed slots on its next tick and
                # never emits a catch-up burst of obsolete frames.
                self._stop.wait(max(100_000,due-now)/NS_PER_SECOND)
        except Exception as exc:
            self._fail(exc)

    def _expire(self, now):
        if self._frame is not None and now-self._frame.stamp.captured_ns > self.max_age_ns:
            self._frame = None
            self._expired += 1

    def read(self):
        """Return and consume the latest ready frame, or None; no capture here."""
        with self._lock:
            if self._state not in (VideoSourceState.ACTIVE,VideoSourceState.EOF):
                return None
            self._expire(self._now())
            result,self._frame = self._frame,None
            if result is not None:
                self._delivered += 1
            return result

    def snapshot(self):
        with self._lock:
            if self._state in (VideoSourceState.ACTIVE,VideoSourceState.EOF):
                self._expire(self._now())
            return VideoSourceSnapshot(self._state,self._due(),bool(self._worker and self._worker.is_alive()),
                int(self._frame is not None),self._produced,self._delivered,self._overwritten,
                self._expired,self._skipped,self._unavailable,self._decoded,self._repairs,
                self._budget_hits,self._error)

    def close(self):
        """Stop delivery, join acquisition, and release any open resource.

        Native capture/decoder calls may block; no unsafe thread termination.
        Failed native resource release may be retried by calling close again.
        """
        with self._lifecycle:
            with self._lock:
                self._state = VideoSourceState.CLOSED
                self._frame = None
                self._stop.set()
            if self._worker is not None and self._worker.ident is not None:
                self._worker.join()
            with self._producer:
                try:
                    self._close()
                except Exception as exc:
                    self._fail(exc)
                    raise VideoSourceError(self._error) from exc


class SyntheticVideoSource(ScheduledVideoSource):
    """Deterministic original moving bars and marker for no-camera testing."""
    def _acquire(self, sequence, relative_pts_ns):
        w,h = self.config.width,self.config.height
        colors = np.array([[32,48,64],[245,205,85],[43,178,163],[92,123,224],
                           [218,91,120],[190,220,122],[235,235,235]],dtype=np.uint8)
        indices = ((np.arange(w,dtype=np.int32)+(sequence*3)%w)%w)*len(colors)//w
        image = np.broadcast_to(colors[indices],(h,w,3)).copy()
        side = max(2,min(w,h)//6)
        x = (sequence*5)%(w-side+1)
        y = (sequence*3)%(h-side+1)
        image[y:y+side,x:x+side,:] = (250,250,250)
        image[y+1:y+side-1,x+1:x+side-1,:] = (15,15,15)
        return image.tobytes()


# Explicit demuxers restrict the input to selected local video containers,
# rather than probing arbitrary URLs, playlists, camera devices or scripts.
_FILE_FORMATS = {".mp4":"mov",".m4v":"mov",".mov":"mov",".avi":"avi",
                 ".mkv":"matroska",".webm":"matroska",".mpg":"mpeg",".mpeg":"mpeg",
                 ".ts":"mpegts",".y4m":"yuv4mpegpipe"}


def _av_open(path, *, format):
    import av
    return av.open(str(path),mode="r",format=format,options={"protocol_whitelist":"file"})


class PrerecordedVideoSource(ScheduledVideoSource):
    """Incremental local-file decoding with source-timestamp frame selection.

    First video track only. Audio is deliberately not decoded. Fixed output
    rate repeats/omits frames as necessary; no interpolation or looping.
    """
    def __init__(self, path, config=None, *, max_decode_per_slot=64,
                 open_factory=None, **kwargs):
        super().__init__(config,**kwargs)
        self.path = Path(path)
        if self.path.suffix.lower() not in _FILE_FORMATS:
            raise ValueError("choose a supported local video file")
        if type(max_decode_per_slot) is not int or not 1 <= max_decode_per_slot <= 256:
            raise ValueError("invalid per-slot decode budget")
        if open_factory is not None and not callable(open_factory):
            raise ValueError("invalid local decoder factory")
        self.max_decode_per_slot = max_decode_per_slot
        self._factory = open_factory or _av_open
        self._container = self._iterator = None
        self._current = self._pending = None
        self._origin = self._last_pts = None
        self._source_eof = False
        self._period = self.config.pts_ns(1)
        self._cached_frame = self._cached_rgb = None

    def _open(self):
        path = self.path.resolve(strict=True)
        if not path.is_file():
            raise VideoSourceError("video source must be a local file")
        self._container = self._factory(path,format=_FILE_FORMATS[self.path.suffix.lower()])
        streams = self._container.streams.video
        if not streams:
            raise VideoSourceError("selected file has no video track")
        try:
            rate = Fraction(streams[0].average_rate)
            if 0 < rate <= 1000:
                self._period = max(1,int(NS_PER_SECOND/rate))
        except (TypeError,ValueError,ZeroDivisionError,OverflowError):
            pass
        self._iterator = iter(self._container.decode(video=0))

    def _decode_next(self):
        try:
            frame = next(self._iterator)
        except StopIteration:
            self._source_eof = True
            return None
        self._decoded += 1
        if (type(frame.width) is not int or type(frame.height) is not int
                or min(frame.width,frame.height)<1 or frame.width*frame.height>7680*4320):
            raise VideoSourceError("decoded source frame exceeds supported dimensions")
        raw = None
        duration = self._period
        try:
            time_base = Fraction(frame.time_base)
            if frame.pts is not None and time_base > 0:
                raw = int(frame.pts*time_base*NS_PER_SECOND)
            d = getattr(frame,"duration",None)
            if d is not None and d>0 and time_base>0:
                duration = max(1,int(d*time_base*NS_PER_SECOND))
        except (ValueError,TypeError,ZeroDivisionError,OverflowError):
            pass
        next_pts = 0 if self._last_pts is None else self._last_pts+self._period
        if raw is None:
            pts = next_pts
            self._repairs += 1
        else:
            if self._origin is None:
                self._origin = raw-next_pts
            pts = raw-self._origin
            if pts < 0 or self._last_pts is not None and pts <= self._last_pts:
                pts = next_pts
                self._repairs += 1
        self._last_pts = pts
        return frame,pts,duration

    def _acquire(self, sequence, relative_pts_ns):
        count = 0
        while True:
            if self._pending is None and not self._source_eof:
                if count >= self.max_decode_per_slot:
                    # An exact presentation match needs no look-ahead:
                    # subsequent normalized timestamps are strictly later.
                    if self._current is not None and self._current[1] == relative_pts_ns:
                        break
                    self._budget_hits += 1
                    return None
                self._pending = self._decode_next()
                count += 1
            if self._pending is None:
                break
            if self._pending[1] > relative_pts_ns:
                break
            self._current,self._pending = self._pending,None
        if self._current is None:
            return _EOF if self._source_eof else None
        frame,pts,duration = self._current
        if self._source_eof and relative_pts_ns >= pts+duration:
            return _EOF
        if frame is not self._cached_frame:
            w,h = _fit_size(frame.width,frame.height,self.config)
            pixels = frame.reformat(width=w,height=h,format="rgb24").to_ndarray()
            if pixels.dtype != np.uint8 or pixels.shape != (h,w,3):
                raise VideoSourceError("decoder returned invalid RGB24 pixels")
            self._cached_rgb = _letterbox(pixels.tobytes(),w,h,self.config)
            self._cached_frame = frame
        return self._cached_rgb

    def _close(self):
        self._iterator = self._current = self._pending = None
        self._cached_frame = self._cached_rgb = None
        if self._container is not None:
            self._container.close()
            self._container = None


def _screen_grabber():
    from PIL import ImageGrab
    return ImageGrab.grab


class ScreenVideoSource(ScheduledVideoSource):
    """Explicit opt-in region capture using Pillow's platform screen backend.

    No default full-screen region, no background capture before start(), and
    no saving or transmitting captured content. User chooses the rectangle.
    """
    def __init__(self, region, config=None, *, grabber=None, **kwargs):
        super().__init__(config,**kwargs)
        if (not isinstance(region,(tuple,list)) or len(region)!=4
                or any(type(v) is not int or not -(2**31)<=v<2**31 for v in region)):
            raise ValueError("screen region must be four integer coordinates")
        x1,y1,x2,y2 = region
        w,h=x2-x1,y2-y1
        if not 1<=w<=7680 or not 1<=h<=4320 or w*h>7680*4320:
            raise ValueError("invalid screen region size")
        if grabber is not None and not callable(grabber):
            raise ValueError("invalid screen capture backend")
        self.region = tuple(region)
        self._grabber = grabber

    def _open(self):
        if self._grabber is None:
            self._grabber = _screen_grabber()

    def _acquire(self, sequence, relative_pts_ns):
        image = self._grabber(bbox=self.region,all_screens=True)
        try:
            size = (self.region[2]-self.region[0],self.region[3]-self.region[1])
            if image.size != size:
                raise VideoSourceError("screen backend returned unexpected region dimensions")
            w,h = _fit_size(*image.size,self.config)
            # Pillow's BILINEAR resampling value; deliberately do not open
            # a display or import ImageGrab when injecting a test source.
            rgb = image.convert("RGB").resize((w,h),resample=2).tobytes()
            return _letterbox(rgb,w,h,self.config)
        finally:
            image.close()
