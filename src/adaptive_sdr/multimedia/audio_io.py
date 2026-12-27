"""Explicit, bounded PCM16 audio capture/playback adapters (Phase 10.3).

No device is imported or opened until start(). No audio is recorded to disk,
encoded, transmitted, or looped back automatically. Application calls use a
short queue lock; PortAudio callbacks try that lock without waiting.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import sys
import threading
import time

from adaptive_sdr.multimedia.architecture import AudioConfig, PCM16Frame, UINT64_MAX
from adaptive_sdr.multimedia.media_timeline import MediaSessionTimeline


class AudioIOState(str, Enum):
    NEW = "new"
    STARTING = "starting"
    ACTIVE = "active"
    FAILED = "failed"
    CLOSED = "closed"


class AudioDeviceError(RuntimeError):
    """The selected audio backend could not start or shut down cleanly."""


@dataclass(frozen=True, slots=True)
class AudioIOSnapshot:
    state: AudioIOState
    capacity_frames: int
    queued_frames: int
    callbacks: int
    accepted_frames: int
    delivered_frames: int
    dropped_full: int
    dropped_expired: int
    dropped_contention: int
    invalid_callbacks: int
    device_status_events: int
    silence_callbacks: int
    rejected_order: int
    error: str | None


def _stream_factory(direction):
    # Lazy optional dependency. The AI-only environment can import and test
    # the complete buffer/lifecycle logic without sounddevice or PortAudio.
    import sounddevice as sd
    return sd.RawInputStream if direction == "input" else sd.RawOutputStream


class _AudioIO:
    def __init__(self, config=None, *, device=None, capacity_frames=5,
                 max_age_ns=None, latency="low", stream_factory=None,
                 clock=time.monotonic_ns):
        self.config = AudioConfig() if config is None else config
        if not isinstance(self.config, AudioConfig):
            raise ValueError("expected AudioConfig")
        if type(capacity_frames) is not int or not 1 <= capacity_frames <= 64:
            raise ValueError("capacity_frames must be 1..64")
        if max_age_ns is None:
            max_age_ns = self.config.duration_ns * capacity_frames
        if type(max_age_ns) is not int or not 1 <= max_age_ns <= 5_000_000_000:
            raise ValueError("max_age_ns must be 1..5000000000")
        if device is not None and not (type(device) is int and device >= 0 or
                                       isinstance(device, str) and device.strip()):
            raise ValueError("device must be an index, name, or None for default")
        if latency not in ("low", "high") and not (
                type(latency) in (float, int) and math.isfinite(latency) and latency > 0):
            raise ValueError("invalid PortAudio latency")
        if (stream_factory is not None and not callable(stream_factory)) or not callable(clock):
            raise ValueError("invalid stream factory or clock")
        self.device = device
        self.capacity_frames = capacity_frames
        self.max_age_ns = max_age_ns
        self.latency = latency
        self._factory = stream_factory
        self._clock = clock
        self._queue = deque()
        self._lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._stream = None
        self._state = AudioIOState.NEW
        self._finished = False
        self._error = None
        self._callbacks = self._accepted = self._delivered = 0
        self._full = self._expired = self._contention = self._invalid = 0
        self._status_events = self._silence_callbacks = self._rejected_order = 0

    def _now(self):
        now = self._clock()
        if type(now) is not int or not 0 <= now <= UINT64_MAX:
            raise ValueError("invalid local monotonic clock")
        return now

    def _running(self):
        return self._state in (AudioIOState.STARTING, AudioIOState.ACTIVE) and not self._finished

    def _finished_callback(self):
        # PortAudio owns this thread. Do not acquire application locks here.
        self._finished = True

    def _refresh_locked(self):
        if self._finished and self._state in (AudioIOState.ACTIVE, AudioIOState.STARTING):
            self._state = AudioIOState.FAILED
            self._error = "PortAudio stream became inactive"
            self._queue.clear()

    def _clear_expired_locked(self, now):
        # Queue entries use a local observation/enqueue time, never remote PTS.
        while self._queue and now - self._queue[0][0] > self.max_age_ns:
            self._queue.popleft()
            self._expired += 1

    def _enqueue_locked(self, observed_ns, frame):
        if len(self._queue) == self.capacity_frames:
            self._queue.popleft()
            self._full += 1
        self._queue.append((observed_ns, frame))
        self._accepted += 1

    def start(self):
        """Open the selected device once, only on explicit application request."""
        with self._lifecycle:
            with self._lock:
                if self._state != AudioIOState.NEW:
                    raise AudioDeviceError("audio adapter cannot restart; create a new instance")
                self._state = AudioIOState.STARTING
            stream = None
            try:
                if sys.byteorder != "little":
                    raise AudioDeviceError("PCM16LE adapter requires a little-endian host")
                factory = self._factory if self._factory is not None else _stream_factory(self._direction)
                stream = factory(device=self.device, samplerate=self.config.sample_rate_hz,
                                 channels=self.config.channels, dtype="int16",
                                 blocksize=self.config.samples_per_channel, latency=self.latency,
                                 callback=self._callback, finished_callback=self._finished_callback)
                self._stream = stream
                stream.start()
                with self._lock:
                    self._refresh_locked()
                    if self._state == AudioIOState.FAILED:
                        raise AudioDeviceError(self._error)
                    self._state = AudioIOState.ACTIVE
            except Exception as exc:
                with self._lock:
                    self._state = AudioIOState.FAILED
                    self._error = f"{type(exc).__name__}: {exc}"
                    self._queue.clear()
                cleanup, released = self._dispose(stream)
                self._stream = None if released else stream
                if cleanup:
                    with self._lock:
                        self._error += "; cleanup: " + cleanup
                raise AudioDeviceError(self._error) from exc

    @staticmethod
    def _dispose(stream):
        if stream is None:
            return None, True
        errors = []
        released = False
        # Abort rather than stop: do not drain old speech after a close.
        try:
            stream.abort()
        except Exception as exc:
            errors.append(f"abort: {type(exc).__name__}: {exc}")
        try:
            stream.close()
            released = True
        except Exception as exc:
            errors.append(f"close: {type(exc).__name__}: {exc}")
        return ("; ".join(errors) if errors else None), released

    def close(self):
        """Discard queued data and abort/close the device; safe to call twice."""
        with self._lifecycle:
            with self._lock:
                if self._state == AudioIOState.CLOSED and self._stream is None:
                    return
                self._state = AudioIOState.CLOSED
                self._queue.clear()
            stream = self._stream
            error, released = self._dispose(stream)
            if released:
                self._stream = None
            if error:
                # Preserve a handle if disposal failed, permitting retry.
                with self._lock:
                    self._error = error
                raise AudioDeviceError(error)
            self._stream = None

    def snapshot(self):
        """Approximate live callback counters; exact once callbacks stop."""
        with self._lock:
            self._refresh_locked()
            return AudioIOSnapshot(self._state, self.capacity_frames, len(self._queue),
                                   self._callbacks, self._accepted, self._delivered,
                                   self._full, self._expired, self._contention,
                                   self._invalid, self._status_events, self._silence_callbacks,
                                   self._rejected_order, self._error)


class AudioCapture(_AudioIO):
    """RawInputStream -> exact PCM16Frame; read() never waits for a frame."""
    _direction = "input"

    def __init__(self, config=None, *, pts_offset_ns=0, timeline=None, **kwargs):
        super().__init__(config, **kwargs)
        if timeline is not None and not isinstance(timeline, MediaSessionTimeline):
            raise ValueError("timeline must be a MediaSessionTimeline")
        if timeline is not None and pts_offset_ns != 0:
            raise ValueError("pts_offset_ns cannot be combined with a shared timeline")
        if type(pts_offset_ns) is not int or not 0 <= pts_offset_ns <= UINT64_MAX:
            raise ValueError("invalid PTS offset")
        self.pts_offset_ns = pts_offset_ns
        self.timeline = timeline
        self._sequence = 0
        self._last_capture_ns = None

    def _capture_stamp_ns(self, now, timing):
        # PortAudio currentTime/ADC time share a clock, not our monotonic
        # epoch. Use their difference when valid, and at least one frame
        # duration so a block is not mistaken for newly captured speech.
        age = self.config.duration_ns
        try:
            current = float(timing.currentTime)
            adc = float(timing.inputBufferAdcTime)
            delta = current - adc
            if adc > 0 and math.isfinite(delta) and 0 <= delta:
                age = max(age, int(delta * 1_000_000_000))
        except (AttributeError, ValueError, TypeError, OverflowError):
            pass
        return max(0, now - age)

    def _callback(self, indata, frames, timing, status):
        if not self._running():
            return
        self._callbacks += 1
        sequence = self._sequence
        self._sequence += 1
        if status:
            self._status_events += 1
        if not self._lock.acquire(blocking=False):
            self._contention += 1
            return
        try:
            if not self._running():
                return
            if frames != self.config.samples_per_channel or len(indata) != self.config.pcm_bytes:
                self._invalid += 1
                return
            now = self._now()
            captured = self._capture_stamp_ns(now, timing)
            if self._last_capture_ns is not None and captured < self._last_capture_ns:
                self._invalid += 1
                return
            self._last_capture_ns = captured
            self._clear_expired_locked(now)
            if now - captured > self.max_age_ns:
                self._expired += 1
                return
            stamp = (self.timeline.stamp_audio(sequence, captured, self.config)
                     if self.timeline is not None else
                     self.config.stamp(sequence, captured, pts_offset_ns=self.pts_offset_ns))
            frame = PCM16Frame(self.config, stamp, bytes(indata))
            self._enqueue_locked(captured, frame)
        except Exception:
            self._invalid += 1
        finally:
            self._lock.release()

    def read(self):
        with self._lock:
            self._refresh_locked()
            if self._state != AudioIOState.ACTIVE:
                return None
            self._clear_expired_locked(self._now())
            if not self._queue:
                return None
            self._delivered += 1
            return self._queue.popleft()[1]


class AudioPlayback(_AudioIO):
    """PCM16Frame -> RawOutputStream; write() never waits for speaker space."""
    _direction = "output"

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self._silence = bytes(self.config.pcm_bytes)
        self._last_stamp = None

    def flush(self, *, reset_order=False):
        """Discard queued PCM atomically; optionally start a new media timeline.

        This cannot retract a buffer already handed to PortAudio. The caller
        must serialize new writes with any talk-spurt change.
        """
        with self._lock:
            count = len(self._queue)
            self._queue.clear()
            if reset_order:
                self._last_stamp = None
            return count

    def _clear_expired_locked(self, now):
        # Explicit playout deadlines can differ from enqueue age. A later
        # entry may expire first, so inspect the whole bounded queue.
        for entry in tuple(self._queue):
            observed, _, valid_until = entry
            if now - observed > self.max_age_ns or (valid_until is not None and now >= valid_until):
                self._queue.remove(entry)
                self._expired += 1

    def write(self, frame):
        """Preserve the existing FrameSink contract for untimed PCM."""
        self._write(frame, None)

    def write_timed(self, frame, *, valid_until_ns):
        """Queue PCM with an exclusive deadline in the local clock domain.

        Return False if the deadline has already passed, otherwise True.
        """
        if type(valid_until_ns) is not int or not 0 <= valid_until_ns <= UINT64_MAX:
            raise ValueError("invalid playback deadline")
        return self._write(frame, valid_until_ns)

    def _write(self, frame, valid_until_ns):
        if not isinstance(frame, PCM16Frame) or frame.config != self.config:
            raise ValueError("playback frame does not match the configured PCM format")
        with self._lock:
            self._refresh_locked()
            if self._state != AudioIOState.ACTIVE:
                raise AudioDeviceError("playback is not active")
            stamp = frame.stamp
            if self._last_stamp is not None and (stamp.sequence <= self._last_stamp.sequence or
                                                  stamp.pts_ns < self._last_stamp.end_pts_ns):
                self._rejected_order += 1
                raise ValueError("duplicate or out-of-order playback frame")
            now = self._now()
            self._clear_expired_locked(now)
            if valid_until_ns is not None and now >= valid_until_ns:
                self._expired += 1
                return False
            self._last_stamp = stamp
            if len(self._queue) == self.capacity_frames:
                self._queue.popleft()
                self._full += 1
            self._queue.append((now, frame, valid_until_ns))
            self._accepted += 1
            return True

    def _zero(self, view):
        for start in range(0, len(view), len(self._silence)):
            size = min(len(self._silence), len(view)-start)
            view[start:start+size] = self._silence[:size]

    def _callback(self, outdata, frames, timing, status):
        # Always initialize the native output buffer, even during shutdown,
        # queue starvation, a mismatched callback size or lock contention.
        self._callbacks += 1
        if status:
            self._status_events += 1
        try:
            view = memoryview(outdata).cast("B")
            self._zero(view)
        except Exception:
            self._invalid += 1
            return
        if not self._running():
            self._silence_callbacks += 1
            return
        if frames != self.config.samples_per_channel or len(view) != self.config.pcm_bytes:
            self._invalid += 1
            self._silence_callbacks += 1
            return
        if not self._lock.acquire(blocking=False):
            self._contention += 1
            self._silence_callbacks += 1
            return
        try:
            if self._running():
                self._clear_expired_locked(self._now())
                if self._queue:
                    _, frame, _ = self._queue.popleft()
                    view[:] = frame.pcm
                    self._delivered += 1
                    return
            self._silence_callbacks += 1
        except Exception:
            self._invalid += 1
            self._zero(view)
            self._silence_callbacks += 1
        finally:
            self._lock.release()
