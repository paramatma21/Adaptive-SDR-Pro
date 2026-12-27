"""Phase 10.11 — explicit H.264 loss recovery and IDR feedback.

This is a local receive/controller layer. It does not send a control packet;
the returned KeyframeRequest is intended for the later MAC control path.
Transport/reassembly must call notify_loss when it knows a video frame was
lost. Source sequence gaps alone are deliberately not treated as packet loss.
"""
from dataclasses import dataclass
from enum import Enum

from adaptive_sdr.multimedia.architecture import (
    VideoConfig, RGB24Frame, EncodedFrame, MediaKind, MediaCodec,
)
from adaptive_sdr.multimedia.h264_codec import (
    H264Options, H264Decoder, H264Error, inspect_access_unit,
)

_UINT64_MAX = 2**64-1


def _uint(value, label):
    if type(value) is not int or not 0 <= value <= _UINT64_MAX:
        raise ValueError("invalid " + label)


class RecoveryError(RuntimeError):
    """Video recovery controller lifecycle or decoder error."""


class RecoveryState(str, Enum):
    WAITING_FOR_IDR = "waiting_for_idr"
    DECODING = "decoding"
    CLOSED = "closed"


class RecoveryReason(str, Enum):
    STARTUP = "startup"
    PACKET_LOSS = "packet_loss"
    CORRUPT_ACCESS_UNIT = "corrupt_access_unit"
    DECODER_ERROR = "decoder_error"
    MANUAL = "manual"
    OUT_OF_ORDER = "out_of_order"


class RecoveryDisposition(str, Enum):
    ACCEPTED = "accepted"
    DECODED = "decoded"
    RECOVERED = "recovered"
    DROPPED = "dropped"


@dataclass(frozen=True, slots=True)
class KeyframeRequest:
    """Serializable local control intent; not yet an on-air MAC message."""
    request_id: int
    requested_ns: int
    last_good_sequence: int | None
    observed_sequence: int | None
    reason: RecoveryReason

    def __post_init__(self):
        _uint(self.request_id, "keyframe request ID")
        if self.request_id == 0:
            raise ValueError("keyframe request ID must be positive")
        _uint(self.requested_ns, "keyframe request time")
        if self.last_good_sequence is not None:
            _uint(self.last_good_sequence, "last good video sequence")
        if self.observed_sequence is not None:
            _uint(self.observed_sequence, "observed video sequence")
        if not isinstance(self.reason, RecoveryReason):
            raise ValueError("invalid keyframe request reason")

    @property
    def stream_id(self):
        return 2

    def to_dict(self):
        return {
            "request_id": self.request_id,
            "requested_ns": self.requested_ns,
            "last_good_sequence": self.last_good_sequence,
            "observed_sequence": self.observed_sequence,
            "reason": self.reason.value,
        }

    @classmethod
    def from_dict(cls, value):
        keys = {"request_id", "requested_ns", "last_good_sequence",
                "observed_sequence", "reason"}
        if not isinstance(value, dict) or set(value) != keys:
            raise ValueError("invalid keyframe request fields")
        try:
            reason = RecoveryReason(value["reason"])
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid keyframe request reason") from exc
        return cls(value["request_id"], value["requested_ns"],
                   value["last_good_sequence"], value["observed_sequence"], reason)


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    disposition: RecoveryDisposition
    state: RecoveryState
    frames: tuple[RGB24Frame, ...] = ()
    request: KeyframeRequest | None = None
    reason: RecoveryReason | None = None


@dataclass(frozen=True, slots=True)
class RecoverySnapshot:
    state: RecoveryState
    decoded_frames: int
    dropped_frames: int
    loss_events: int
    lost_frames: int
    corrupt_access_units: int
    decoder_errors: int
    keyframes_received: int
    keyframe_requests: int
    suppressed_requests: int
    last_good_sequence: int | None
    last_seen_sequence: int | None
    last_request_ns: int | None
    last_reason: RecoveryReason | None
    last_error: str | None


class VideoRecoveryReceiver:
    """Wait for an IDR after explicitly reported loss or invalid video data.

    Calls must be serialized. A sequence gap by itself is not considered
    packet loss because a live source may intentionally skip capture slots.
    """

    def __init__(self, config=None, options=None, *,
                 decoder_factory=None, request_interval_ns=500_000_000):
        self.config = VideoConfig() if config is None else config
        self.options = H264Options() if options is None else options
        if not isinstance(self.config, VideoConfig) or not isinstance(self.options, H264Options):
            raise ValueError("expected VideoConfig and H264Options")
        if decoder_factory is not None and not callable(decoder_factory):
            raise ValueError("invalid decoder factory")
        if type(request_interval_ns) is not int or not 0 <= request_interval_ns <= 60_000_000_000:
            raise ValueError("invalid keyframe request interval")
        self._factory = decoder_factory or H264Decoder
        self.request_interval_ns = request_interval_ns
        self._decoder = None
        self._state = RecoveryState.WAITING_FOR_IDR
        self._clock = None
        self._last_seen = self._last_good = self._last_request_ns = None
        self._request_id = 0
        self._decoded = self._dropped = self._loss_events = self._lost = 0
        self._corrupt = self._decoder_errors = self._keyframes = 0
        self._requests = self._suppressed = 0
        self._last_reason = self._last_error = None

    @property
    def state(self):
        return self._state

    def _advance(self, now_ns):
        _uint(now_ns, "recovery clock")
        if self._clock is not None and now_ns < self._clock:
            raise ValueError("recovery clock moved backwards")
        self._clock = now_ns

    def _make_request(self, now_ns, reason, observed_sequence=None):
        if (self._last_request_ns is not None
                and now_ns - self._last_request_ns < self.request_interval_ns):
            self._suppressed += 1
            return None
        if self._request_id >= _UINT64_MAX:
            raise RecoveryError("keyframe request ID exhausted")
        self._request_id += 1
        request = KeyframeRequest(
            self._request_id, now_ns, self._last_good, observed_sequence, reason
        )
        self._last_request_ns = now_ns
        self._requests += 1
        return request

    def _close_decoder(self):
        decoder, self._decoder = self._decoder, None
        if decoder is not None:
            try:
                decoder.close()
            except Exception as exc:
                self._last_error = f"decoder cleanup: {type(exc).__name__}: {exc}"

    def _recover(self, reason, now_ns, observed_sequence=None):
        self._close_decoder()
        self._state = RecoveryState.WAITING_FOR_IDR
        self._last_reason = reason
        request = self._make_request(now_ns, reason, observed_sequence)
        return request

    def notify_loss(self, first_missing_sequence, last_missing_sequence, now_ns):
        """Report a transport/reassembly loss range before the next video unit."""
        self._advance(now_ns)
        if self._state == RecoveryState.CLOSED:
            raise RecoveryError("video recovery receiver is closed")
        _uint(first_missing_sequence, "first missing sequence")
        _uint(last_missing_sequence, "last missing sequence")
        if first_missing_sequence > last_missing_sequence:
            raise ValueError("invalid missing sequence range")
        self._loss_events += 1
        self._lost += last_missing_sequence - first_missing_sequence + 1
        if self._last_seen is None or last_missing_sequence > self._last_seen:
            self._last_seen = last_missing_sequence
        return self._recover(RecoveryReason.PACKET_LOSS, now_ns, last_missing_sequence)

    def request_keyframe(self, now_ns):
        """Request a clean refresh without declaring the current decoder lost."""
        self._advance(now_ns)
        if self._state == RecoveryState.CLOSED:
            raise RecoveryError("video recovery receiver is closed")
        return self._make_request(now_ns, RecoveryReason.MANUAL, self._last_seen)

    def _result(self, disposition, frames=(), request=None, reason=None):
        return RecoveryResult(disposition, self._state, tuple(frames), request, reason)

    def decode(self, frame, now_ns):
        """Accept one completed H.264 access unit and return decoded RGB frames."""
        self._advance(now_ns)
        if self._state == RecoveryState.CLOSED:
            raise RecoveryError("video recovery receiver is closed")
        if (not isinstance(frame, EncodedFrame) or frame.kind != MediaKind.VIDEO
                or frame.codec != MediaCodec.H264 or frame.config != self.config):
            raise ValueError("expected a matching H.264 video access unit")
        sequence = frame.stamp.sequence
        if self._last_seen is not None and sequence <= self._last_seen:
            self._dropped += 1
            return self._result(RecoveryDisposition.DROPPED, reason=RecoveryReason.OUT_OF_ORDER)
        self._last_seen = sequence
        try:
            info = inspect_access_unit(frame.payload, max_bytes=self.options.max_access_unit_bytes)
            if info.keyframe != frame.keyframe:
                raise H264Error("received keyframe flag disagrees with IDR slices")
        except H264Error as exc:
            self._corrupt += 1
            self._dropped += 1
            request = self._recover(RecoveryReason.CORRUPT_ACCESS_UNIT, now_ns, sequence)
            self._last_error = str(exc)
            return self._result(RecoveryDisposition.DROPPED, request=request,
                                reason=RecoveryReason.CORRUPT_ACCESS_UNIT)

        was_waiting = self._state == RecoveryState.WAITING_FOR_IDR
        if was_waiting and not info.keyframe:
            self._dropped += 1
            reason = self._last_reason or RecoveryReason.STARTUP
            request = self._make_request(now_ns, reason, sequence)
            return self._result(RecoveryDisposition.DROPPED, request=request, reason=reason)

        if was_waiting:
            try:
                self._decoder = self._factory(self.config, self.options)
            except Exception as exc:
                self._decoder_errors += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                request = self._recover(RecoveryReason.DECODER_ERROR, now_ns, sequence)
                return self._result(RecoveryDisposition.DROPPED, request=request,
                                    reason=RecoveryReason.DECODER_ERROR)

        try:
            frames = tuple(self._decoder.decode(frame))
            if any(not isinstance(item, RGB24Frame) or item.config != self.config
                   for item in frames):
                raise H264Error("decoder returned an invalid RGB24 frame")
        except Exception as exc:
            self._decoder_errors += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            request = self._recover(RecoveryReason.DECODER_ERROR, now_ns, sequence)
            return self._result(RecoveryDisposition.DROPPED, request=request,
                                reason=RecoveryReason.DECODER_ERROR)

        if info.keyframe:
            self._keyframes += 1
        self._state = RecoveryState.DECODING
        self._last_good = sequence
        self._decoded += len(frames)
        if was_waiting:
            self._last_reason = None
            return self._result(RecoveryDisposition.RECOVERED, frames)
        return self._result(RecoveryDisposition.DECODED if frames else RecoveryDisposition.ACCEPTED,
                            frames)

    def snapshot(self):
        return RecoverySnapshot(
            self._state, self._decoded, self._dropped, self._loss_events, self._lost,
            self._corrupt, self._decoder_errors, self._keyframes, self._requests,
            self._suppressed, self._last_good, self._last_seen, self._last_request_ns,
            self._last_reason, self._last_error,
        )

    def close(self):
        if self._state == RecoveryState.CLOSED:
            return
        self._close_decoder()
        self._state = RecoveryState.CLOSED

    def __enter__(self):
        if self._state == RecoveryState.CLOSED:
            raise RecoveryError("video recovery receiver is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class KeyframeRequestResponder:
    """Deduplicate remote requests and force one encoder IDR per new request ID.

    Reset the responder when a new peer/media session starts. Wire validation
    and peer authorization belong to the future MAC control-plane integration.
    """
    def __init__(self, encoder):
        if not callable(getattr(encoder, "request_keyframe", None)):
            raise ValueError("encoder must support request_keyframe()")
        self.encoder = encoder
        self.last_request_id = 0

    def handle(self, request):
        if not isinstance(request, KeyframeRequest):
            raise ValueError("expected KeyframeRequest")
        if request.request_id <= self.last_request_id:
            return False
        self.encoder.request_keyframe()
        self.last_request_id = request.request_id
        return True

    def reset_session(self):
        self.last_request_id = 0
