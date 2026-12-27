"""Phase 10.8: local bounded jitter-to-PortAudio playout scheduler.

The scheduler owns one playback adapter and exclusive use of its jitter
buffer. The application owns the decoder, MAC and PTT controller; all
access to the controller/receiver must share the scheduler's serialization.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import threading
import time

from adaptive_sdr.mac.architecture import UINT64_MAX, _uint
from adaptive_sdr.multimedia.audio_io import AudioPlayback, AudioIOState, AudioDeviceError, AudioIOSnapshot
from adaptive_sdr.multimedia.audio_jitter import AudioJitterBuffer, JitterState, PlayoutFrame, PlayoutKind, JitterSnapshot
from adaptive_sdr.multimedia.ptt import FloorToken


class PlayoutState(str, Enum):
    NEW = "new"
    RUNNING = "running"
    FAILED = "failed"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class PlayoutConfig:
    queue_frames: int = 2
    max_poll_ns: int = 5_000_000

    def __post_init__(self):
        if type(self.queue_frames) is not int or not 1 <= self.queue_frames <= 4:
            raise ValueError("playout queue must hold 1..4 frames")
        if type(self.max_poll_ns) is not int or not 100_000 <= self.max_poll_ns <= 20_000_000:
            raise ValueError("playout poll interval must be 0.1..20 ms")


@dataclass(frozen=True, slots=True)
class PlayoutSnapshot:
    state: PlayoutState
    worker_alive: bool
    receive_token: FloorToken | None
    ticks: int
    queued_decoded: int
    queued_concealed: int
    queued_silence: int
    rejected_outputs: int
    flushed_frames: int
    max_wakeup_lateness_ns: int
    error: str | None
    jitter: JitterSnapshot | None
    playback: AudioIOSnapshot


class AudioPlayoutScheduler:
    """Run a dedicated worker or explicitly service one deadline at a time.

    The caller uses serialized() for *all* other calls touching the shared
    PTT controller (including TX, controls and timer polling). Sample the
    receiver clock only after acquiring that lock. No callback touches the
    controller or decoder. Do not call jitter/receiver methods concurrently.
    """
    def __init__(self, jitter, config=None, *, device=None, latency="low",
                 stream_factory=None, clock=time.monotonic_ns, defer_playback=False):
        if not isinstance(jitter, AudioJitterBuffer):
            raise ValueError("expected an AudioJitterBuffer")
        self.config = PlayoutConfig() if config is None else config
        if (not isinstance(self.config, PlayoutConfig) or not callable(clock)
                or type(defer_playback) is not bool):
            raise ValueError("invalid playout configuration, clock, or deferred mode")
        self.jitter = jitter
        self.receiver = jitter.receiver
        self.controller = jitter.controller
        self.period = jitter.period
        self._clock = clock
        self.defer_playback = defer_playback
        self._poll_ns = min(self.period, self.config.max_poll_ns)
        self.playback = AudioPlayback(jitter.audio, device=device, latency=latency,
                                      capacity_frames=self.config.queue_frames,
                                      max_age_ns=self.period, stream_factory=stream_factory, clock=clock)
        self._condition = threading.Condition(threading.RLock())
        self._lifecycle = threading.Lock()
        self._state = PlayoutState.NEW
        self._worker = None
        self._token = None
        self._ticks = self._rejected = self._flushed = self._lateness = 0
        self._queued = {kind: 0 for kind in PlayoutKind}
        self._error = None
        self._last_jitter = None

    def _now(self):
        now = self._clock()
        _uint(now, UINT64_MAX, "receiver playout clock")
        return now

    def _check_running(self):
        if self._state != PlayoutState.RUNNING:
            raise AudioDeviceError("playout scheduler is not running")

    def _sync(self, now):
        token = self.controller.snapshot(now).receive_token
        if token != self._token:
            self._flushed += self.playback.flush(reset_order=True)
            self._token = token
        self._last_jitter = self.jitter.snapshot(now)
        if self._last_jitter.state == JitterState.CLOSED:
            raise AudioDeviceError("jitter buffer closed unexpectedly")
        return self._last_jitter

    @contextmanager
    def serialized(self):
        """Yield current local clock for external controller/MAC operations.

        A control change is reflected in playback before releasing the lock.
        Keep the body short and do not start/close the scheduler inside it.
        This does not consume control messages or generate MAC request IDs.
        """
        with self._condition:
            self._check_running()
            try:
                yield self._now()
            finally:
                try:
                    self._sync(self._now())
                except Exception as exc:
                    self._fail(exc)
                    raise
                finally:
                    self._condition.notify_all()

    def _fail(self, exc):
        # Called only with the condition held. Stop admission, clear queued
        # speech and abort the device; retain diagnostics and retryable close.
        self._state = PlayoutState.FAILED
        self._error = f"{type(exc).__name__}: {exc}"
        self._token = None
        self._flushed += self.playback.flush(reset_order=True)
        try:
            self.playback.close()
        except Exception as cleanup:
            self._error += f"; playback cleanup: {cleanup}"
        try:
            self.jitter.close(self._now())
            self._last_jitter = self.jitter.snapshot(self._now())
        except Exception as cleanup:
            self._error += f"; jitter cleanup: {cleanup}"
        self._condition.notify_all()

    def start(self, *, background=True):
        """Explicitly open speaker and optionally start one persistent worker."""
        if type(background) is not bool:
            raise ValueError("background must be boolean")
        with self._lifecycle, self._condition:
            if self._state != PlayoutState.NEW:
                raise AudioDeviceError("scheduler cannot restart")
            if self.defer_playback and background:
                raise AudioDeviceError("deferred audio playout must use manual mode")
            try:
                self._sync(self._now())
                self.playback.start()
                self._state = PlayoutState.RUNNING
                if background:
                    self._worker = threading.Thread(target=self._run, name="asdr-audio-playout", daemon=True)
                    self._worker.start()
            except Exception as exc:
                self._fail(exc)
                raise AudioDeviceError(self._error) from exc

    def receive(self, indication):
        """Run validated MAC indication through VoiceReceiver and jitter buffer.

        Returns (VoiceRxResult, JitterAdmission-or-None). Wake the worker
        when an arrival can change its next deadline.
        """
        with self._condition:
            self._check_running()
            try:
                now = self._now()
                self._sync(now)
                result = self.receiver.receive(indication, now)
                admission = self.jitter.push(result.unit, now) if result.accepted else None
                self._last_jitter = self.jitter.snapshot(now)
                return result, admission
            except Exception as exc:
                self._fail(exc)
                raise
            finally:
                self._condition.notify_all()

    def push(self, unit):
        """Alternative for already accepted ReceivedVoice; same clock/lock."""
        with self._condition:
            self._check_running()
            try:
                now = self._now()
                self._sync(now)
                admission = self.jitter.push(unit, now)
                self._last_jitter = self.jitter.snapshot(now)
                return admission
            except Exception as exc:
                self._fail(exc)
                raise
            finally:
                self._condition.notify_all()

    def _tick(self):
        now = self._now()
        before = self._sync(now)
        device = self.playback.snapshot()
        if device.state != AudioIOState.ACTIVE:
            raise AudioDeviceError(device.error or "speaker became inactive")
        self._ticks += 1
        if before.next_due_ns is not None and now >= before.next_due_ns:
            self._lateness = max(self._lateness, now-before.next_due_ns)
        output = self.jitter.poll(now)
        # Decode may be slow; sample time again before queue submission.
        after = self._now()
        self._sync(after)
        if output is None:
            return None
        deadline = self.controller.receive_deadline_ns(output.token, after)
        if deadline is None or not self.jitter.eligible(output, after):
            self._rejected += 1
            return None
        expires = min(deadline, UINT64_MAX, output.due_ns+self.period)
        if self.defer_playback:
            return output
        if not self.playback.write_timed(output.frame, valid_until_ns=expires):
            self._rejected += 1
            return None
        self._queued[output.kind] += 1
        return output

    def present(self, output, now_ns=None):
        """Present one deferred frame after shared A/V scheduling.

        The shared scheduler owns staleness/lateness decisions. This final
        gate rechecks the active receive token and grant before speaker queueing.
        """
        if not self.defer_playback:
            raise AudioDeviceError("deferred playback mode is not enabled")
        if not isinstance(output, PlayoutFrame):
            raise ValueError("expected a deferred PlayoutFrame")
        with self._condition:
            self._check_running()
            now = self._now() if now_ns is None else now_ns
            self._sync(now)
            if (output.session_id != self.controller.session_id
                    or output.token != self._token
                    or not self.controller.receive_allowed(output.token, now)):
                self._rejected += 1
                return False
            deadline = self.controller.receive_deadline_ns(output.token, now)
            if deadline is None:
                self._rejected += 1
                return False
            expires = min(deadline, UINT64_MAX, now + self.period)
            if not self.playback.write_timed(output.frame, valid_until_ns=expires):
                self._rejected += 1
                return False
            self._queued[output.kind] += 1
            return True

    def service(self):
        """Manual deterministic mode: service one slot, never wait or catch up."""
        with self._condition:
            self._check_running()
            if self._worker is not None:
                raise AudioDeviceError("background worker owns playout scheduling")
            try:
                return self._tick()
            except Exception as exc:
                self._fail(exc)
                raise

    def _run(self):
        with self._condition:
            while self._state == PlayoutState.RUNNING:
                try:
                    self._tick()
                    now = self._now()
                    due = self._last_jitter.next_due_ns
                    wait_ns = self._poll_ns if due is None else min(self._poll_ns, due-now)
                    # Never busy spin on a rebuffered deadline that stays due.
                    self._condition.wait(max(100_000, wait_ns)/1_000_000_000)
                except Exception as exc:
                    self._fail(exc)
                    break

    def snapshot(self):
        with self._condition:
            if self._state == PlayoutState.RUNNING:
                try:
                    self._sync(self._now())
                    device = self.playback.snapshot()
                    if device.state != AudioIOState.ACTIVE:
                        raise AudioDeviceError(device.error or "speaker became inactive")
                except Exception as exc:
                    self._fail(exc)
            return PlayoutSnapshot(
                self._state, bool(self._worker and self._worker.is_alive()), self._token,
                self._ticks, self._queued[PlayoutKind.DECODED], self._queued[PlayoutKind.CONCEALED],
                self._queued[PlayoutKind.SILENCE], self._rejected, self._flushed,
                self._lateness, self._error, self._last_jitter, self.playback.snapshot())

    def close(self):
        """Stop admission, flush/abort output, close jitter and join worker.

        The application closes the externally owned decoder only afterwards.
        No PTT control or MAC connection is closed implicitly.
        """
        with self._lifecycle:
            with self._condition:
                self._state = PlayoutState.CLOSED
                self._token = None
                self._flushed += self.playback.flush(reset_order=True)
                errors = []
                try:
                    self.playback.close()
                except Exception as exc:
                    errors.append(str(exc))
                try:
                    self.jitter.close(self._now())
                    self._last_jitter = self.jitter.snapshot(self._now())
                except Exception as exc:
                    errors.append(str(exc))
                self._condition.notify_all()
                worker = self._worker
            if worker is not None and worker.ident is not None:
                worker.join()
            if errors:
                self._error = "; ".join(errors)
                raise AudioDeviceError(self._error)
