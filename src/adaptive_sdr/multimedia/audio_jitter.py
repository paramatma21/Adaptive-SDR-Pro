"""Phase 10.7: bounded adaptive voice jitter buffer and timed Opus PLC.

The receiver's local monotonic clock drives playout. Sender PTS differences
are useful for cadence, but sender capture timestamps are never compared
with the receiver clock. No audio device or radio is opened.
"""
from collections import Counter
from dataclasses import dataclass
from enum import Enum
import math

from adaptive_sdr.mac.architecture import UINT64_MAX, _uint
from adaptive_sdr.multimedia.architecture import FrameStamp, PCM16Frame
from adaptive_sdr.multimedia.opus_codec import OpusError
from adaptive_sdr.multimedia.ptt import FloorToken
from adaptive_sdr.multimedia.voice_transport import ReceivedVoice, VoiceReceiver


@dataclass(frozen=True, slots=True)
class JitterConfig:
    min_delay_frames: int = 1
    initial_delay_frames: int = 2
    max_delay_frames: int = 4
    capacity_frames: int = 16
    max_consecutive_missing: int = 3
    stable_frames: int = 20

    def __post_init__(self):
        for value in (self.min_delay_frames, self.initial_delay_frames, self.max_delay_frames,
                      self.capacity_frames, self.max_consecutive_missing, self.stable_frames):
            if type(value) is not int:
                raise ValueError("jitter frame counts must be integers")
        if not 1 <= self.min_delay_frames <= self.initial_delay_frames <= self.max_delay_frames <= 32:
            raise ValueError("invalid jitter delay bounds")
        if not self.max_delay_frames <= self.capacity_frames <= 256:
            raise ValueError("invalid jitter capacity")
        if not 0 <= self.max_consecutive_missing <= 16 or not 1 <= self.stable_frames <= 1024:
            raise ValueError("invalid loss/stability limits")


class JitterState(str, Enum):
    IDLE = "idle"
    BUFFERING = "buffering"
    PLAYING = "playing"
    CLOSED = "closed"


class JitterAdmission(str, Enum):
    ACCEPTED = "accepted"
    INELIGIBLE = "inactive_or_expired"
    DUPLICATE = "duplicate"
    LATE = "already_played"
    OVERFLOW = "outside_buffer_window"
    TIMELINE = "invalid_presentation_timeline"
    CLOSED = "closed"


class PlayoutKind(str, Enum):
    DECODED = "decoded"
    CONCEALED = "opus_plc"
    SILENCE = "silence"


@dataclass(frozen=True, slots=True)
class PlayoutFrame:
    session_id: bytes
    token: FloorToken
    frame: PCM16Frame
    kind: PlayoutKind
    due_ns: int
    observed_ns: int

    def __post_init__(self):
        if (not isinstance(self.session_id, bytes) or len(self.session_id) != 16
                or not isinstance(self.token, FloorToken) or not isinstance(self.frame, PCM16Frame)
                or not isinstance(self.kind, PlayoutKind)):
            raise ValueError("invalid jitter playout frame")
        _uint(self.due_ns, UINT64_MAX, "local playout deadline")
        _uint(self.observed_ns, UINT64_MAX, "local playout observation")
        if self.observed_ns < self.due_ns:
            raise ValueError("playout before scheduled deadline")

    @property
    def synthetic(self):
        return self.kind != PlayoutKind.DECODED


@dataclass(frozen=True, slots=True)
class JitterSnapshot:
    state: JitterState
    token: FloorToken | None
    queued_frames: int
    expected_sequence: int | None
    next_due_ns: int | None
    jitter_ns: float
    target_delay_frames: int
    applied_delay_frames: int
    effective_max_delay_frames: int
    admissions: tuple[tuple[JitterAdmission, int], ...]
    decoded_frames: int
    concealed_frames: int
    silence_frames: int
    expired_frames: int
    decode_errors: int
    delay_increases: int
    skipped_slots: int
    rebufferings: int
    flushed_frames: int


class AudioJitterBuffer:
    """One exclusive receiver-side decoder, one active PTT talk spurt.

    Push accepted MAC voice units immediately and poll at local playout
    deadlines. At most one PCM frame is emitted per poll. The caller must
    serialize operations and must not also use decode_immediate with the
    same decoder. Decoder/device lifecycle remains with the application.
    """
    def __init__(self, receiver, decoder, config=None):
        if not isinstance(receiver, VoiceReceiver):
            raise ValueError("expected a VoiceReceiver")
        self.config = JitterConfig() if config is None else config
        if not isinstance(self.config, JitterConfig):
            raise ValueError("invalid jitter configuration")
        if not all(callable(getattr(decoder, method, None)) for method in ("reset", "decode", "conceal")):
            raise ValueError("expected an Opus-compatible decoder")
        self.receiver, self.decoder = receiver, decoder
        self.controller = receiver.controller
        self.audio = self.controller.audio
        if getattr(decoder, "config", self.audio) != self.audio:
            raise ValueError("decoder format differs from the voice receiver")
        self.period = self.audio.duration_ns
        self._max = min(self.config.max_delay_frames, receiver.max_receive_age_ns // self.period)
        if self._max < self.config.min_delay_frames:
            raise ValueError("receiver age limit cannot accommodate minimum jitter delay")
        self._initial = min(self._max, self.config.initial_delay_frames)
        self._min = self.config.min_delay_frames
        self._state = JitterState.IDLE
        self._now = None
        self._token = self._offset = self._consumed = None
        self._expected = self._due = None
        self._frames = {}
        self._applied = 0
        self._jitter = 0.0
        self._observations = 0
        self._prev_arrival = self._prev_pts = self._prev_seq = None
        self._penalty = self._min
        self._target = self._initial
        self._stable = self._missing = 0
        self._decoder_ready = False
        self._admissions = Counter()
        self._decoded = self._concealed = self._silence = self._expired = 0
        self._errors = self._increases = self._skipped = self._rebufferings = self._flushed = 0

    def _advance(self, now_ns):
        _uint(now_ns, UINT64_MAX, "local jitter clock")
        if self._now is not None and now_ns < self._now:
            raise ValueError("jitter clock moved backwards")
        self.controller.transmit_token(now_ns)
        self._now = now_ns

    def _reset_decoder(self):
        self._decoder_ready = False
        self.decoder.reset()

    def _clear_timing(self):
        self._flushed += len(self._frames)
        self._frames.clear()
        self._expected = self._due = None
        self._applied = self._missing = self._stable = 0
        self._state = JitterState.IDLE
        self._reset_decoder()

    def _sync_floor(self):
        if self._token is not None and not self.controller.receive_allowed(self._token, self._now):
            self._clear_timing()
            self._token = self._offset = self._consumed = None
            self._prev_arrival = self._prev_pts = self._prev_seq = None

    def _new_token(self, unit, offset):
        self._clear_timing()
        self._token = unit.token
        self._offset = offset
        self._consumed = None
        # Keep the bounded jitter estimate across talk spurts of this same
        # session, but never compare intervals between distinct spurts.
        self._prev_arrival = self._prev_pts = self._prev_seq = None

    def _target_update(self):
        base = self._initial if self._observations < 4 else self._min
        calculated = self._min + math.ceil(4*self._jitter/self.period)
        self._target = min(self._max, max(base, calculated, self._penalty))

    def _observe(self, unit):
        s = unit.frame.stamp
        if self._prev_seq is None:
            self._prev_seq, self._prev_pts, self._prev_arrival = s.sequence, s.pts_ns, unit.received_ns
        elif s.sequence > self._prev_seq and unit.received_ns >= self._prev_arrival:
            # RFC3550-style interval EWMA, bounded against large gaps or
            # pathological timestamps. No subtraction of absolute epochs.
            deviation = abs((unit.received_ns-self._prev_arrival) - (s.pts_ns-self._prev_pts))
            deviation = min(deviation, self.config.capacity_frames*self.period)
            self._jitter += (deviation-self._jitter)/16
            self._observations += 1
            self._prev_seq, self._prev_pts, self._prev_arrival = s.sequence, s.pts_ns, unit.received_ns
        self._target_update()

    def _prune(self):
        for seq, unit in tuple(self._frames.items()):
            if self._now-unit.received_ns > self.receiver.max_receive_age_ns:
                del self._frames[seq]
                self._expired += 1

    def _start(self, unit):
        self._state = JitterState.BUFFERING
        self._applied = self._target
        self._expected = unit.frame.stamp.sequence
        # If processing was delayed but the frame is still fresh, do not
        # add a fresh full prebuffer interval on top of its existing age.
        self._due = min(UINT64_MAX, max(self._now, unit.received_ns+self._applied*self.period))
        self._missing = self._stable = 0

    def _result(self, disposition):
        self._admissions[disposition] += 1
        return disposition

    def push(self, unit, now_ns):
        """Admit an already validated voice unit; never decode on arrival."""
        self._advance(now_ns)
        if self._state == JitterState.CLOSED:
            return self._result(JitterAdmission.CLOSED)
        self._sync_floor()
        if not self.receiver.eligible(unit, now_ns):
            return self._result(JitterAdmission.INELIGIBLE)
        stamp = unit.frame.stamp
        seq = stamp.sequence
        offset = stamp.pts_ns-seq*self.period
        if offset < 0 or stamp.duration_ns != self.period:
            return self._result(JitterAdmission.TIMELINE)
        if unit.token != self._token:
            self._new_token(unit, offset)
        elif offset != self._offset:
            return self._result(JitterAdmission.TIMELINE)
        self._prune()
        if self._consumed is not None and seq <= self._consumed:
            return self._result(JitterAdmission.LATE)
        if seq in self._frames:
            return self._result(JitterAdmission.DUPLICATE)
        if self._expected is not None and seq < self._expected:
            if (self._state == JitterState.BUFFERING and
                    self._expected-seq < self.config.capacity_frames and
                    max(self._frames, default=self._expected)-seq < self.config.capacity_frames):
                # A preceding packet arrived during prebuffer. Preserve the
                # original local start time and move the first sequence back.
                self._expected = seq
            else:
                return self._result(JitterAdmission.LATE)
        if self._expected is not None and seq-self._expected >= self.config.capacity_frames:
            if self._frames:
                return self._result(JitterAdmission.OVERFLOW)
            # Large forward jump with no useful near-term audio: re-anchor
            # instead of generating a long run of imaginary PCM frames.
            self._skipped += seq-self._expected
            self._consumed = seq-1
            self._expected = self._due = None
            self._rebufferings += 1
            self._reset_decoder()
        if len(self._frames) >= self.config.capacity_frames:
            return self._result(JitterAdmission.OVERFLOW)
        self._observe(unit)
        self._frames[seq] = unit
        if self._expected is None:
            self._start(unit)
        return self._result(JitterAdmission.ACCEPTED)

    def _rebuffer(self):
        self._rebufferings += 1
        self._reset_decoder()
        self._missing = self._stable = 0
        if not self._frames:
            self._state = JitterState.IDLE
            self._expected = self._due = None
            self._applied = 0
            return
        seq = min(self._frames)
        if self._expected is not None and seq > self._expected:
            self._skipped += seq-self._expected
            self._consumed = seq-1
        self._start(self._frames[seq])

    def _skip_late_slots(self):
        slots = (self._now-self._due)//self.period
        if slots <= 0:
            return
        # A slow consumer skips past elapsed slots in bounded arithmetic;
        # never burst old speech to catch up. Reset Opus on discontinuity.
        target = self._expected+slots
        maximum = min(UINT64_MAX, (UINT64_MAX-self._offset-self.period)//self.period)
        if target > maximum:
            self._skipped += max(0, maximum-self._expected+1)
            self._consumed = maximum
            self._clear_timing()
            return
        self._skipped += slots
        self._consumed = target-1
        self._expected = target
        self._due += slots*self.period
        for seq in tuple(self._frames):
            if seq < target:
                del self._frames[seq]
                self._flushed += 1
        # Elapsed slots count toward prolonged loss too. A caller polling
        # slowly must not keep generating concealment indefinitely.
        self._missing = min(self.config.max_consecutive_missing, self._missing+slots)
        self._stable = 0
        self._reset_decoder()
        if slots >= self.config.capacity_frames and not self._frames:
            self._rebuffer()

    def _extend(self, frames):
        # Do not make a currently schedulable buffered frame expire merely
        # to reach the estimated target. Ignore frames whose original slot
        # already misses the local receive-age limit.
        frames = min(frames, self._max-self._applied, (UINT64_MAX-self._due)//self.period)
        for seq, unit in self._frames.items():
            original_due = self._due+(seq-self._expected)*self.period
            expiry = unit.received_ns+self.receiver.max_receive_age_ns
            if self._now <= expiry and original_due <= expiry:
                frames = min(frames, (expiry-original_due)//self.period)
        if frames <= 0:
            return False
        self._due += frames*self.period
        self._applied += frames
        self._increases += frames
        return True

    def _silence_frame(self, stamp):
        return PCM16Frame(self.audio, stamp, bytes(self.audio.pcm_bytes))

    def _checked(self, output, stamp):
        if (not isinstance(output, tuple) or len(output) != 1 or not isinstance(output[0], PCM16Frame)
                or output[0].config != self.audio or output[0].stamp != stamp):
            raise OpusError("decoder did not return the scheduled PCM frame")
        return output[0]

    def _decode(self, unit):
        stamp = unit.frame.stamp
        try:
            frame = self._checked(self.decoder.decode(unit.frame), stamp)
        except (OpusError, ValueError):
            self._errors += 1
            self._reset_decoder()
            # Malformed compressed speech is not a reason to reuse old
            # decoder state. Keep cadence with an explicitly synthetic frame.
            missing = FrameStamp(stamp.sequence, stamp.pts_ns, self.period, 0)
            self._silence += 1
            self._missing += 1
            self._stable = 0
            return self._silence_frame(missing), PlayoutKind.SILENCE
        self._decoder_ready = True
        self._decoded += 1
        self._missing = 0
        self._stable += 1
        if self._stable >= self.config.stable_frames:
            self._penalty = max(self._min, self._penalty-1)
            self._stable = 0
            self._target_update()
        return frame, PlayoutKind.DECODED

    def _conceal(self, stamp):
        self._missing += 1
        self._stable = 0
        if self._decoder_ready:
            try:
                frame = self._checked(self.decoder.conceal(stamp), stamp)
                self._concealed += 1
                return frame, PlayoutKind.CONCEALED
            except (OpusError, ValueError):
                self._errors += 1
                self._reset_decoder()
        self._silence += 1
        return self._silence_frame(stamp), PlayoutKind.SILENCE

    def poll(self, now_ns):
        """Emit at most one scheduled PCM frame, or None if no frame is due."""
        self._advance(now_ns)
        if self._state == JitterState.CLOSED:
            return None
        self._sync_floor()
        self._prune()
        if self._due is None or now_ns < self._due:
            return None
        if self._state == JitterState.BUFFERING and self._target > self._applied:
            self._extend(self._target-self._applied)
            if now_ns < self._due:
                return None
        self._skip_late_slots()
        if self._due is None or now_ns < self._due:
            return None
        self._state = JitterState.PLAYING
        unit = self._frames.get(self._expected)
        if unit is None:
            if self._missing >= self.config.max_consecutive_missing:
                self._rebuffer()
                return None
            if self._applied < self._max and self._due < UINT64_MAX:
                # One-frame deferral on an underrun, bounded by effective
                # maximum. This can insert device-side silence; it does not
                # duplicate or invent a media sequence position.
                self._penalty = max(self._penalty, self._applied+1)
                self._target_update()
                if self._extend(1):
                    return None
            self._penalty = max(self._penalty, self._applied)
            self._target_update()
        seq, due = self._expected, self._due
        pts = self._offset+seq*self.period
        if pts+self.period > UINT64_MAX:
            self._clear_timing()
            return None
        if unit is not None and self.receiver.eligible(unit, now_ns):
            self._frames.pop(seq)
            frame, kind = self._decode(unit)
        else:
            if unit is not None:
                self._frames.pop(seq)
                self._expired += 1
            # Source capture time is unknown for synthetic speech (zero
            # sentinel); playout timing is explicitly receiver-local.
            frame, kind = self._conceal(FrameStamp(seq, pts, self.period, 0))
        self._consumed = seq
        if seq == UINT64_MAX or pts+2*self.period > UINT64_MAX or due+self.period > UINT64_MAX:
            output = PlayoutFrame(self.controller.session_id, self._token, frame, kind, due, now_ns)
            self._clear_timing()
            return output
        self._expected = seq+1
        self._due = due+self.period
        return PlayoutFrame(self.controller.session_id, self._token, frame, kind, due, now_ns)

    def eligible(self, frame, now_ns):
        """Recheck a scheduled PCM frame before handing it to a local sink."""
        self._advance(now_ns)
        if self._state == JitterState.CLOSED:
            return False
        self._sync_floor()
        return (isinstance(frame, PlayoutFrame) and frame.session_id == self.controller.session_id
                and frame.token == self._token and frame.frame.config == self.audio
                and 0 <= now_ns-frame.observed_ns < self.period
                and 0 <= now_ns-frame.due_ns < self.period
                and self.controller.receive_allowed(frame.token, now_ns))

    def snapshot(self, now_ns):
        self._advance(now_ns)
        if self._state != JitterState.CLOSED:
            self._sync_floor()
            self._prune()
        return JitterSnapshot(self._state, self._token, len(self._frames), self._expected, self._due,
                              self._jitter, self._target, self._applied, self._max,
                              tuple((d,self._admissions[d]) for d in JitterAdmission), self._decoded,
                              self._concealed, self._silence, self._expired, self._errors,
                              self._increases, self._skipped, self._rebufferings, self._flushed)

    def close(self, now_ns):
        self._advance(now_ns)
        if self._state != JitterState.CLOSED:
            self._clear_timing()
            self._token = self._offset = self._consumed = None
            self._state = JitterState.CLOSED
