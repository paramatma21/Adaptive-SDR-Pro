"""Phase 10.15 — thread-safe video playback worker and GUI handoff sink.

The worker polls VideoReceivePipeline on a receiver-local monotonic clock and
hands due RGB24 frames to a bounded latest-frame sink. GUI frameworks should
consume the sink on their own UI thread; this module never creates a window.
"""
from dataclasses import dataclass
from enum import Enum
import threading
import time

from adaptive_sdr.multimedia.architecture import RGB24Frame
from adaptive_sdr.multimedia.video_receive import VideoReceivePipeline


class VideoPlaybackError(RuntimeError):
    """Video playback worker or sink lifecycle failure."""


class VideoPlaybackState(str, Enum):
    NEW = "new"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class VideoSinkSnapshot:
    closed: bool
    has_frame: bool
    written_frames: int
    read_frames: int
    overwritten_frames: int


class LatestFrameVideoSink:
    """Thread-safe one-frame handoff for a GUI or display consumer.

    write() is called by the playback worker. read() should be called by the
    display/UI thread. Slow renderers receive the newest frame, never a
    backlog of stale pictures.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._closed = False
        self._written = self._read = self._overwritten = 0

    def write(self, frame):
        if not isinstance(frame, RGB24Frame):
            raise ValueError("video sink expects RGB24Frame")
        with self._lock:
            if self._closed:
                raise VideoPlaybackError("video sink is closed")
            if self._frame is not None:
                self._overwritten += 1
            self._frame = frame
            self._written += 1

    def read(self):
        """Consume the newest frame, or return None when no frame is ready."""
        with self._lock:
            frame, self._frame = self._frame, None
            if frame is not None:
                self._read += 1
            return frame

    def snapshot(self):
        with self._lock:
            return VideoSinkSnapshot(
                self._closed, self._frame is not None,
                self._written, self._read, self._overwritten,
            )

    def close(self):
        with self._lock:
            self._closed = True
            self._frame = None


@dataclass(frozen=True, slots=True)
class VideoPlaybackSnapshot:
    state: VideoPlaybackState
    worker_alive: bool
    delivered_frames: int
    empty_polls: int
    sink_errors: int
    error: str | None


class VideoPlaybackWorker:
    """Own serialized pipeline access and schedule decoded frames to a sink.

    receive()/notify_loss() may be called by the application's MAC receive
    loop while the worker polls in the background. A short lock serializes
    pipeline calls; sink writes occur outside that lock. The sink should be a
    non-blocking handoff such as LatestFrameVideoSink.

    start(background=False) and service() provide deterministic manual mode.
    The worker is single-use. close() stops and joins the worker before
    closing the decoder pipeline and sink.
    """
    def __init__(
        self,
        pipeline,
        sink,
        *,
        poll_interval_ns=5_000_000,
        clock=time.monotonic_ns,
        defer_sink=False,
    ):
        if not isinstance(pipeline, VideoReceivePipeline):
            raise ValueError("expected VideoReceivePipeline")
        if not callable(getattr(sink, "write", None)) or not callable(getattr(sink, "close", None)):
            raise ValueError("video sink must provide write() and close()")
        if type(poll_interval_ns) is not int or not 1_000_000 <= poll_interval_ns <= 1_000_000_000:
            raise ValueError("video playback poll interval must be 1 ms..1 s")
        if not callable(clock) or type(defer_sink) is not bool:
            raise ValueError("invalid video playback clock or deferred mode")
        self.pipeline, self.sink = pipeline, sink
        self.poll_interval_ns, self._clock = poll_interval_ns, clock
        self.defer_sink = defer_sink
        self._lock = threading.RLock()
        self._lifecycle = threading.Lock()
        self._stop = threading.Event()
        self._worker = None
        self._state = VideoPlaybackState.NEW
        self._delivered = self._empty = self._sink_errors = 0
        self._error = None

    def _fail(self, exc):
        with self._lock:
            if self._state not in (VideoPlaybackState.STOPPING, VideoPlaybackState.STOPPED):
                self._state = VideoPlaybackState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            self._stop.set()

    def start(self, *, background=True):
        if type(background) is not bool:
            raise ValueError("background must be boolean")
        with self._lifecycle:
            with self._lock:
                if self._state != VideoPlaybackState.NEW:
                    raise VideoPlaybackError("video playback worker cannot restart")
                if self.defer_sink and background:
                    raise VideoPlaybackError("deferred video worker must use manual mode")
                self._state = VideoPlaybackState.RUNNING
            if background:
                self._worker = threading.Thread(
                    target=self._run, name="asdr-video-playout", daemon=True
                )
                self._worker.start()

    def receive(self, indication, now_ns=None):
        """Serialize an incoming MAC indication with background playout polls."""
        with self._lock:
            if self._state != VideoPlaybackState.RUNNING:
                raise VideoPlaybackError("video playback worker is not running")
            now = self._clock() if now_ns is None else now_ns
            return self.pipeline.receive(indication, now)

    def notify_loss(self, first_missing_sequence, last_missing_sequence, now_ns=None):
        with self._lock:
            if self._state != VideoPlaybackState.RUNNING:
                raise VideoPlaybackError("video playback worker is not running")
            now = self._clock() if now_ns is None else now_ns
            return self.pipeline.notify_loss(first_missing_sequence, last_missing_sequence, now)

    def _tick(self):
        with self._lock:
            if self._state != VideoPlaybackState.RUNNING:
                return False
            result = self.pipeline.poll(self._clock())
            if result is None or result.frame is None:
                self._empty += 1
                return None if self.defer_sink else True
            frame = result.frame
        if self.defer_sink:
            return frame
        try:
            self.sink.write(frame)
        except Exception as exc:
            with self._lock:
                self._sink_errors += 1
            raise VideoPlaybackError(f"video sink write failed: {exc}") from exc
        with self._lock:
            self._delivered += 1
        return True

    def present(self, frame):
        """Write a frame released by the shared A/V presentation scheduler."""
        if not self.defer_sink:
            raise VideoPlaybackError("deferred sink mode is not enabled")
        if not isinstance(frame, RGB24Frame):
            raise ValueError("expected RGB24Frame")
        with self._lock:
            if self._state != VideoPlaybackState.RUNNING:
                raise VideoPlaybackError("video playback worker is not running")
        try:
            self.sink.write(frame)
        except Exception as exc:
            with self._lock:
                self._sink_errors += 1
            self._fail(exc)
            raise VideoPlaybackError(f"video sink write failed: {exc}") from exc
        with self._lock:
            self._delivered += 1
        return True

    def service(self):
        """Run one poll in manual mode; never waits or starts a thread."""
        if self._worker is not None:
            raise VideoPlaybackError("background playback worker owns polling")
        with self._lock:
            if self._state != VideoPlaybackState.RUNNING:
                raise VideoPlaybackError("video playback worker is not running")
        try:
            return self._tick()
        except Exception as exc:
            self._fail(exc)
            raise VideoPlaybackError(self._error) from exc

    def _run(self):
        try:
            while not self._stop.is_set():
                if not self._tick():
                    break
                self._stop.wait(self.poll_interval_ns / 1_000_000_000)
        except Exception as exc:
            self._fail(exc)

    def snapshot(self):
        with self._lock:
            return VideoPlaybackSnapshot(
                self._state, bool(self._worker and self._worker.is_alive()),
                self._delivered, self._empty, self._sink_errors, self._error,
            )

    def close(self, now_ns=None):
        with self._lifecycle:
            with self._lock:
                if self._state == VideoPlaybackState.STOPPED:
                    return
                self._state = VideoPlaybackState.STOPPING
                self._stop.set()
            if self._worker is not None and self._worker.ident is not None:
                if threading.current_thread() is self._worker:
                    raise VideoPlaybackError("playback worker cannot join itself")
                self._worker.join()
            now = self._clock() if now_ns is None else now_ns
            errors = []
            try:
                self.pipeline.close(now)
            except Exception as exc:
                errors.append(f"pipeline close: {type(exc).__name__}: {exc}")
            try:
                self.sink.close()
            except Exception as exc:
                errors.append(f"sink close: {type(exc).__name__}: {exc}")
            with self._lock:
                if errors:
                    self._state = VideoPlaybackState.FAILED
                    self._error = "; ".join(errors)
                    raise VideoPlaybackError(self._error)
                self._state = VideoPlaybackState.STOPPED

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
