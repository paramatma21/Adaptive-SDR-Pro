"""Phase 10.5: session-bound two-peer push-to-talk floor control.

The existing MAC initiator arbitrates the floor. The controller emits
reliable application control SDUs, not RF commands. Speech uses a
talk-spurt token and the Phase 10 media gate. Serialize all calls.
"""
from dataclasses import dataclass
from enum import Enum, IntEnum
import struct

from adaptive_sdr.mac.architecture import ServiceIndication, UINT64_MAX, _uint
from adaptive_sdr.mac.connection import ConnectionSession
from adaptive_sdr.mac.packet import validate_unicast
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, PCM16Frame, EncodedFrame, MediaKind, MediaCodec, MediaRoute,
    MediaSession, MediaSessionConfig, MediaMacBudget,
)

_WIRE = struct.Struct("!4sBBH16sIIIQ")
PTT_CONTROL_BYTES = _WIRE.size


class ControlKind(IntEnum):
    REQUEST = 1
    GRANT = 2
    READY = 3
    DENY = 4
    RELEASE = 5
    RELEASE_ACK = 6
    REVOKE = 7


@dataclass(frozen=True, slots=True)
class FloorToken:
    owner: int
    serial: int

    def __post_init__(self):
        validate_unicast(self.owner)
        _uint(self.serial, UINT64_MAX, "talk-spurt ID")
        if not self.serial:
            raise ValueError("zero talk-spurt ID")


@dataclass(frozen=True, slots=True)
class PttControl:
    kind: ControlKind
    session_id: bytes
    sender: int
    recipient: int
    token: FloorToken

    def __post_init__(self):
        if not isinstance(self.kind, ControlKind):
            raise ValueError("invalid PTT control kind")
        if not isinstance(self.session_id, bytes) or len(self.session_id) != 16:
            raise ValueError("invalid PTT session ID")
        validate_unicast(self.sender)
        validate_unicast(self.recipient)
        if (self.sender == self.recipient or not isinstance(self.token, FloorToken)
                or self.token.owner not in (self.sender, self.recipient)):
            raise ValueError("invalid PTT addressing")

    def encode(self):
        return _WIRE.pack(b"APTT", 1, int(self.kind), 0, self.session_id,
                          self.sender, self.recipient, self.token.owner, self.token.serial)

    @classmethod
    def decode(cls, payload):
        if not isinstance(payload, bytes) or len(payload) != PTT_CONTROL_BYTES:
            raise ValueError("invalid PTT control size")
        magic, version, kind, reserved, sid, src, dst, owner, serial = _WIRE.unpack(payload)
        if magic != b"APTT" or version != 1 or reserved:
            raise ValueError("unsupported PTT control format")
        return cls(ControlKind(kind), sid, src, dst, FloorToken(owner, serial))

    def request(self, budget, request_id, submitted_ns):
        if not isinstance(budget, MediaMacBudget):
            raise ValueError("expected MAC media budget")
        return budget.request(MediaRoute.CONTROL, request_id, self.encode(), submitted_ns)


@dataclass(frozen=True, slots=True)
class PttConfig:
    request_timeout_ns: int = 2_000_000_000
    talk_timeout_ns: int = 30_000_000_000
    retry_interval_ns: int = 250_000_000
    max_retries: int = 8

    def __post_init__(self):
        for name in ("request_timeout_ns", "talk_timeout_ns", "retry_interval_ns"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 3600_000_000_000:
                raise ValueError("invalid " + name)
        if self.retry_interval_ns > self.request_timeout_ns:
            raise ValueError("retry interval exceeds request timeout")
        if type(self.max_retries) is not int or not 1 <= self.max_retries <= 64:
            raise ValueError("invalid PTT retry count")


class PttState(str, Enum):
    IDLE = "idle"
    REQUESTING = "requesting"
    TRANSMITTING = "transmitting"
    RECEIVING = "receiving"
    BUSY = "busy"
    RELEASING = "releasing"
    REVOKING = "revoking"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class PttSnapshot:
    state: PttState
    held: bool
    transmit_allowed: bool
    transmit_token: FloorToken | None
    receive_token: FloorToken | None
    pending_token: FloorToken | None
    release_wait: FloorToken | None
    reserved_floor: FloorToken | None
    ignored_controls: int
    denied_requests: int
    request_timeouts: int
    talk_timeouts: int


@dataclass(frozen=True, slots=True)
class PttAudioUnit:
    """Local talk-spurt metadata; NOT an audio wire packet.

    deadline_ns is the sender's local admission deadline. Never compare it
    with a peer clock. Later media packetization must preserve the token.
    """
    token: FloorToken
    frame: EncodedFrame
    deadline_ns: int

    def __post_init__(self):
        if (not isinstance(self.token, FloorToken) or not isinstance(self.frame, EncodedFrame)
                or self.frame.kind != MediaKind.AUDIO or self.frame.codec != MediaCodec.OPUS):
            raise ValueError("expected a token-bound Opus frame")
        _uint(self.deadline_ns, UINT64_MAX, "local audio deadline")


@dataclass(slots=True)
class _Retry:
    message: PttControl
    next_ns: int
    remaining: int


class PttController:
    """Exactly one controller per endpoint of an established MAC session.

    No grant can be created by the follower. Coordinator remote reservations
    are only freed by a matching RELEASE, never by a timeout alone. A failed
    link must close both old controllers before creating a new MAC session.
    """
    def __init__(self, session, local_address, now_ns, audio=None, config=None):
        if not isinstance(session, ConnectionSession):
            raise ValueError("expected established MAC session parameters")
        if local_address not in (session.initiator_address, session.responder_address):
            raise ValueError("address is not in MAC session")
        validate_unicast(local_address)
        self.config = PttConfig() if config is None else config
        self.audio = AudioConfig() if audio is None else audio
        if not isinstance(self.config, PttConfig) or not isinstance(self.audio, AudioConfig):
            raise ValueError("invalid PTT configuration")
        _uint(now_ns, UINT64_MAX, "PTT clock")
        self.local_address = local_address
        self.coordinator = local_address == session.initiator_address
        self.peer_address = session.responder_address if self.coordinator else session.initiator_address
        self.session_id = bytes.fromhex(session.session_id)
        self.media = MediaSession(MediaSessionConfig(audio=self.audio, video=None))
        self.media.start(now_ns)
        self._now = now_ns
        self._held = self._closed = False
        self._serial = self._peer_seen = 0
        self._floor = self._peer_token = self._pending = self._tx = self._release_wait = None
        self._pending_until = self._tx_start = self._tx_until = self._remote_until = None
        self._revoking = False
        self._pending_retry = self._remote_retry = self._release_retry = None
        self._last_frame = None
        self._ignored = self._denied = self._request_timeouts = self._talk_timeouts = 0

    def _advance(self, now):
        _uint(now, UINT64_MAX, "PTT clock")
        if now < self._now:
            raise ValueError("PTT clock moved backwards")
        self._now = now

    def _after(self, interval):
        return min(UINT64_MAX, self._now + interval)

    def _message(self, kind, token):
        return PttControl(kind, self.session_id, self.local_address, self.peer_address, token)

    def _retry(self, message):
        return _Retry(message, self._after(self.config.retry_interval_ns), self.config.max_retries)

    def _repeat(self, retry, output):
        if retry is not None and retry.remaining and self._now >= retry.next_ns:
            output.append(retry.message)
            retry.remaining -= 1
            retry.next_ns = self._after(self.config.retry_interval_ns)

    def _new_token(self):
        if self._serial == UINT64_MAX:
            raise ValueError("talk-spurt ID exhausted; establish a new session")
        self._serial += 1
        return FloorToken(self.local_address, self._serial)

    def _clear_pending(self):
        self._pending = self._pending_until = self._pending_retry = None

    def _enable(self, token):
        self._clear_pending()
        self._tx = token
        self._tx_start = self._now
        self._tx_until = self._after(self.config.talk_timeout_ns)
        self.media.enable(MediaKind.AUDIO, True, self._now)

    def _disable(self):
        if self._tx is not None:
            self.media.enable(MediaKind.AUDIO, False, self._now)
        self._tx = self._tx_start = self._tx_until = None

    def _start_release(self, token, output):
        # This endpoint only releases its own requested/granted token.
        self._disable()
        self._clear_pending()
        if self.coordinator and self._floor == token:
            self._floor = None
        self._release_wait = token
        message = self._message(ControlKind.RELEASE, token)
        self._release_retry = self._retry(message)
        output.append(message)

    def _tick(self, output):
        if self._closed:
            return
        if self._pending is not None and self._now >= self._pending_until:
            self._request_timeouts += 1
            self._start_release(self._pending, output)
        if self._tx is not None and self._now >= self._tx_until:
            self._talk_timeouts += 1
            self._start_release(self._tx, output)
        if self.coordinator and self._peer_token is not None and not self._revoking and self._now >= self._remote_until:
            # A timeout is NOT proof the peer has stopped transmitting.
            self._talk_timeouts += 1
            self._revoking = True
            msg = self._message(ControlKind.REVOKE, self._peer_token)
            self._remote_retry = self._retry(msg)
            output.append(msg)
        self._repeat(self._pending_retry, output)
        self._repeat(self._remote_retry, output)
        self._repeat(self._release_retry, output)

    def poll(self, now_ns):
        self._advance(now_ns)
        output = []
        self._tick(output)
        return tuple(dict.fromkeys(output))

    def press(self, now_ns):
        """One request per press; denial requires release and a fresh press."""
        self._advance(now_ns)
        output = []
        self._tick(output)
        if self._closed or self._held:
            return tuple(dict.fromkeys(output))
        self._held = True
        if self._release_wait is not None or (self.coordinator and self._floor is not None):
            self._denied += 1
            return tuple(dict.fromkeys(output))
        token = self._new_token()
        self._pending = token
        self._pending_until = self._after(self.config.request_timeout_ns)
        if self.coordinator:
            self._floor = token
            kind = ControlKind.GRANT  # peer READY before local speech
        else:
            kind = ControlKind.REQUEST
        msg = self._message(kind, token)
        self._pending_retry = self._retry(msg)
        output.append(msg)
        return tuple(dict.fromkeys(output))

    def release(self, now_ns):
        self._advance(now_ns)
        output = []
        self._tick(output)
        self._held = False
        token = self._tx or self._pending
        if token is not None:
            self._start_release(token, output)
        return tuple(dict.fromkeys(output))

    def _valid_from_peer(self, msg):
        if (not isinstance(msg, PttControl) or msg.session_id != self.session_id
                or msg.sender != self.peer_address or msg.recipient != self.local_address):
            return False
        owner = msg.token.owner
        if self.coordinator:
            return ((msg.kind in (ControlKind.REQUEST, ControlKind.RELEASE) and owner == self.peer_address)
                    or (msg.kind == ControlKind.READY and owner in (self.peer_address, self.local_address))
                    or (msg.kind == ControlKind.RELEASE_ACK and owner == self.local_address))
        return ((msg.kind == ControlKind.GRANT and owner in (self.peer_address, self.local_address))
                or (msg.kind in (ControlKind.DENY, ControlKind.REVOKE, ControlKind.RELEASE_ACK)
                    and owner == self.local_address)
                or (msg.kind == ControlKind.RELEASE and owner == self.peer_address))

    def _coordinator_receive(self, msg, out):
        token, kind = msg.token, msg.kind
        if kind == ControlKind.REQUEST:
            if token == self._peer_token:
                out.append(self._message(ControlKind.REVOKE if self._revoking else ControlKind.GRANT, token))
                return
            if token.serial <= self._peer_seen:
                out.append(self._message(ControlKind.DENY, token))
                return
            self._peer_seen = token.serial
            if self._floor is not None:
                self._denied += 1
                out.append(self._message(ControlKind.DENY, token))
                return
            self._floor = self._peer_token = token
            self._remote_until = self._after(self.config.talk_timeout_ns)
            grant = self._message(ControlKind.GRANT, token)
            self._remote_retry = self._retry(grant)
            out.append(grant)
        elif kind == ControlKind.READY:
            if token == self._pending and self._held:
                self._enable(token)
            elif token == self._peer_token and not self._revoking:
                self._remote_retry = None
            else:
                self._ignored += 1
        elif kind == ControlKind.RELEASE:
            # Cancellation may overtake a request. High-water marking prevents
            # a delayed request from resurrecting an already released grant.
            self._peer_seen = max(self._peer_seen, token.serial)
            if token == self._peer_token:
                self._floor = self._peer_token = self._remote_until = self._remote_retry = None
                self._revoking = False
            out.append(self._message(ControlKind.RELEASE_ACK, token))

    def _follower_receive(self, msg, out):
        token, kind = msg.token, msg.kind
        if kind == ControlKind.GRANT and token.owner == self.local_address:
            if token == self._tx:
                out.append(self._message(ControlKind.READY, token))
            elif token == self._pending and self._held:
                self._peer_token = self._remote_until = None
                self._enable(token)
                out.append(self._message(ControlKind.READY, token))
            else:
                # A grant arriving after cancellation cannot activate speech.
                out.append(self._message(ControlKind.RELEASE, token))
        elif kind == ControlKind.GRANT:
            if token == self._peer_token:
                out.append(self._message(ControlKind.READY, token))
            elif token.serial > self._peer_seen and self._tx is None:
                self._peer_seen = token.serial
                self._peer_token = token
                self._remote_until = self._after(self.config.talk_timeout_ns)
                # Local pending request and coordinator grant may cross.
                # Cancel the pending request; the coordinator has priority.
                if self._pending is not None:
                    self._start_release(self._pending, out)
                out.append(self._message(ControlKind.READY, token))
            else:
                self._ignored += 1
        elif kind == ControlKind.DENY:
            if token == self._pending:
                self._denied += 1
                self._clear_pending()
            else:
                self._ignored += 1
        elif kind == ControlKind.RELEASE:
            self._peer_seen = max(self._peer_seen, token.serial)
            if self._peer_token is not None and self._peer_token.serial <= token.serial:
                self._peer_token = self._remote_until = None
            out.append(self._message(ControlKind.RELEASE_ACK, token))
        elif kind == ControlKind.REVOKE:
            if token == self._tx or token == self._pending:
                self._start_release(token, out)
            else:
                out.append(self._message(ControlKind.RELEASE, token))

    def receive(self, msg, now_ns):
        self._advance(now_ns)
        out = []
        self._tick(out)
        if self._closed or not self._valid_from_peer(msg):
            self._ignored += 1
            return tuple(dict.fromkeys(out))
        if msg.kind == ControlKind.RELEASE_ACK:
            if msg.token == self._release_wait:
                self._release_wait = self._release_retry = None
            else:
                self._ignored += 1
        elif self.coordinator:
            self._coordinator_receive(msg, out)
        else:
            self._follower_receive(msg, out)
        return tuple(dict.fromkeys(out))

    def on_indication(self, indication, now_ns):
        """Consume a validated MAC stream-3 application indication."""
        self._advance(now_ns)
        if (not isinstance(indication, ServiceIndication)
                or indication.stream_id != MediaRoute.CONTROL.stream_id
                or indication.received_ns > now_ns):
            self._ignored += 1
            return self.poll(now_ns)
        try:
            msg = PttControl.decode(indication.payload)
        except ValueError:
            self._ignored += 1
            return self.poll(now_ns)
        return self.receive(msg, now_ns)

    def _can_tx(self):
        return (not self._closed and self._held and self._tx is not None
                and self._now < self._tx_until)

    def transmit_token(self, now_ns):
        self._advance(now_ns)
        return self._tx if self._can_tx() else None

    def transmit_deadline_ns(self, now_ns):
        """Exclusive local end of the current transmit grant, if active."""
        self._advance(now_ns)
        return self._tx_until if self._can_tx() else None

    def _can_rx(self, token):
        return (not self._closed and token is not None and token == self._peer_token
                and not self._can_tx() and not self._revoking
                and self._remote_until is not None and self._now < self._remote_until)

    def receive_allowed(self, token, now_ns):
        self._advance(now_ns)
        return isinstance(token, FloorToken) and self._can_rx(token)

    def receive_deadline_ns(self, token, now_ns):
        """Exclusive local end of this active receive grant, if permitted."""
        return self._remote_until if self.receive_allowed(token, now_ns) else None

    def _stamp_allowed(self, stamp):
        if not self._can_tx() or not self._tx_start <= stamp.captured_ns <= self._now:
            return False
        if self._now - stamp.captured_ns > self.media.config.audio_max_age_ns:
            return False
        prev = self._last_frame
        return prev is None or (stamp.sequence > prev.sequence and stamp.pts_ns >= prev.end_pts_ns
                                and stamp.captured_ns >= prev.captured_ns)

    def raw_allowed(self, frame, now_ns):
        self._advance(now_ns)
        if not isinstance(frame, PCM16Frame) or frame.config != self.audio:
            raise ValueError("expected configured PCM frame")
        return self._stamp_allowed(frame.stamp)

    def admit(self, frame, now_ns):
        self._advance(now_ns)
        if (not isinstance(frame, EncodedFrame) or frame.kind != MediaKind.AUDIO
                or frame.codec != MediaCodec.OPUS or frame.config != self.audio):
            raise ValueError("expected configured Opus frame")
        if not self._stamp_allowed(frame.stamp):
            return None
        result = self.media.admit(frame, now_ns)
        if not result.ready:
            return None
        self._last_frame = frame.stamp
        return PttAudioUnit(self._tx, frame, result.deadline_ns)

    def eligible(self, unit, now_ns):
        """Recheck a local unit before future packetization/submission."""
        self._advance(now_ns)
        return (isinstance(unit, PttAudioUnit) and self._can_tx() and unit.token == self._tx
                and unit.frame.config == self.audio and self._tx_start <= unit.frame.stamp.captured_ns
                <= now_ns <= unit.deadline_ns
                and now_ns - unit.frame.stamp.captured_ns <= self.media.config.audio_max_age_ns)

    def snapshot(self, now_ns):
        self._advance(now_ns)
        rx = self._peer_token if self._can_rx(self._peer_token) else None
        tx = self._tx if self._can_tx() else None
        if self._closed:
            state = PttState.CLOSED
        elif tx is not None:
            state = PttState.TRANSMITTING
        elif self._revoking or (self.coordinator and self._peer_token is not None and rx is None):
            state = PttState.REVOKING
        elif self._release_wait is not None:
            state = PttState.RELEASING
        elif self._pending is not None:
            state = PttState.REQUESTING
        elif rx is not None:
            state = PttState.RECEIVING
        elif self._held:
            state = PttState.BUSY
        else:
            state = PttState.IDLE
        return PttSnapshot(state, self._held, tx is not None, tx, rx, self._pending,
                           self._release_wait, self._floor, self._ignored, self._denied,
                           self._request_timeouts, self._talk_timeouts)

    def close(self, now_ns):
        """Fail closed locally; emit final release/revoke controls (no retries after close)."""
        self._advance(now_ns)
        if self._closed:
            return ()
        out = []
        token = self._tx or self._pending or self._release_wait
        if token is not None:
            out.append(self._message(ControlKind.RELEASE, token))
        if self.coordinator and self._peer_token is not None:
            out.append(self._message(ControlKind.REVOKE, self._peer_token))
        self._disable()
        self._clear_pending()
        self._held = False
        self._closed = True
        self._peer_token = self._floor = self._release_wait = None
        self._remote_retry = self._release_retry = None
        self.media.close(now_ns)
        return tuple(dict.fromkeys(out))


class PttVoiceCodec:
    """Gate PCM before encoding and token-check before decoding.

    Inject persistent OpusEncoder/OpusDecoder (or test doubles with the
    same encode/decode/reset methods). Does not start capture or playback.
    """
    def __init__(self, controller, encoder, decoder):
        if not isinstance(controller, PttController):
            raise ValueError("expected PTT controller")
        self.controller = controller
        self.encoder, self.decoder = encoder, decoder
        self._tx_token = self._rx_token = None

    def encode(self, frame, now_ns):
        if not self.controller.raw_allowed(frame, now_ns):
            return None
        token = self.controller.transmit_token(now_ns)
        if token != self._tx_token:
            self.encoder.reset()
            self._tx_token = token
        packet, = self.encoder.encode(frame)
        if packet.stamp != frame.stamp:
            raise ValueError("encoder changed logical PCM frame timestamp")
        return self.controller.admit(packet, now_ns)

    def decode(self, unit, now_ns):
        if not isinstance(unit, PttAudioUnit):
            raise ValueError("expected configured token-bound Opus frame")
        return self.decode_received(unit.token, unit.frame, now_ns)

    def decode_received(self, token, frame, now_ns):
        """Decode received audio after the transport's local receive-age check.

        The sender deadline is not a receiver-clock deadline. The receiver
        supplies the token and encoded frame without inventing one.
        """
        if (not isinstance(token, FloorToken) or not isinstance(frame, EncodedFrame)
                or frame.kind != MediaKind.AUDIO or frame.codec != MediaCodec.OPUS
                or frame.config != self.controller.audio):
            raise ValueError("expected configured token-bound Opus frame")
        if not self.controller.receive_allowed(token, now_ns):
            return ()
        if token != self._rx_token:
            self.decoder.reset()
            self._rx_token = token
        return self.decoder.decode(frame)
