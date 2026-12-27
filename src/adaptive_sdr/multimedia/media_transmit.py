"""Coordinated multimedia transmit session.

This application-side owner connects capture/encoding to the existing
packetization, MAC admission, and TX lease lifecycle. It stops at the
prepared-burst boundary: the caller remains responsible for final timed PHY
submission and reporting the local transport result.
"""
from dataclasses import dataclass
from enum import Enum
import time

from adaptive_sdr.mac.architecture import UINT64_MAX
from adaptive_sdr.multimedia.media_encoding import (
    EncodedMediaBatch, MediaEncodingSession,
)
from adaptive_sdr.multimedia.media_mac import (
    MediaMacSubmission, MediaMacSubmissionCoordinator,
)


class MediaTransmitState(str, Enum):
    NEW = "new"
    RUNNING = "running"
    FAILED = "failed"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class MediaTransmitResult:
    encoded: EncodedMediaBatch
    submission: MediaMacSubmission
    now_ns: int


@dataclass(frozen=True, slots=True)
class MediaTransmitSnapshot:
    state: MediaTransmitState
    service_calls: int
    encoded_audio_frames: int
    encoded_video_frames: int
    accepted_sdus: int
    rejected_sdus: int
    error: str | None


class MediaTransmitSession:
    """Own one sender pipeline from coordinated capture through MAC leasing.

    The encoding session owns capture sources and codecs. The MAC coordinator
    owns packetization, PTT-gated audio admission, shared queue submission and
    lease lifecycle. This wrapper serializes those operations and exposes
    prepared leases to the application PHY owner; it never sends IQ itself.
    """

    def __init__(self, encoding_session, mac_coordinator, *, clock=time.monotonic_ns):
        if not isinstance(encoding_session, MediaEncodingSession):
            raise ValueError("expected coordinated media encoding session")
        if not isinstance(mac_coordinator, MediaMacSubmissionCoordinator):
            raise ValueError("expected multimedia MAC submission coordinator")
        if not callable(clock):
            raise ValueError("clock must be callable")
        self.encoding = encoding_session
        self.mac = mac_coordinator
        self._clock = clock
        self._state = MediaTransmitState.NEW
        self._last_now = None
        self._service_calls = 0
        self._audio_frames = self._video_frames = 0
        self._accepted = self._rejected = 0
        self._error = None

    def _now(self, value=None):
        now = self._clock() if value is None else value
        if type(now) is not int or not 0 <= now <= UINT64_MAX:
            raise ValueError("invalid sender monotonic clock")
        if self._last_now is not None and now < self._last_now:
            raise ValueError("sender monotonic clock moved backwards")
        self._last_now = now
        return now

    def start(self):
        if self._state is not MediaTransmitState.NEW:
            raise RuntimeError("multimedia transmit session is single-use")
        try:
            self.encoding.start()
            self._state = MediaTransmitState.RUNNING
            return self.snapshot()
        except Exception as exc:
            self._state = MediaTransmitState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            try:
                self.encoding.close()
            except Exception:
                pass
            raise RuntimeError(self._error) from exc

    def service(self, now_ns=None):
        """Capture, encode, packetize and submit one available media batch."""
        if self._state is not MediaTransmitState.RUNNING:
            raise RuntimeError("multimedia transmit session is not running")
        now = self._now(now_ns)
        try:
            encoded = self.encoding.service()
            if not isinstance(encoded, EncodedMediaBatch):
                raise RuntimeError("encoding session returned an invalid media batch")
            submission = self.mac.submit(encoded, now)
            if not isinstance(submission, MediaMacSubmission):
                raise RuntimeError("MAC coordinator returned an invalid submission")
            self._service_calls += 1
            self._audio_frames += len(encoded.audio)
            self._video_frames += len(encoded.video)
            self._accepted += submission.accepted_count
            self._rejected += submission.rejected_count
            return MediaTransmitResult(encoded, submission, now)
        except Exception as exc:
            self._state = MediaTransmitState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            raise

    def prepare_next(self, phy_sequence, now_ns=None):
        """Maintain MAC state and return the next prepared burst lease."""
        if self._state is not MediaTransmitState.RUNNING:
            raise RuntimeError("multimedia transmit session is not running")
        now = self._now(now_ns)
        try:
            return self.mac.prepare_next(phy_sequence, now)
        except Exception as exc:
            self._state = MediaTransmitState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            raise

    def eligible(self, lease_id, actual_start_ns):
        """Run the mandatory final PTT/deadline lease check before PHY TX."""
        if self._state is not MediaTransmitState.RUNNING:
            raise RuntimeError("multimedia transmit session is not running")
        self._now(actual_start_ns)
        return self.mac.eligible(lease_id, actual_start_ns)

    def complete(self, lease_id, result):
        """Complete the local TX lease with the actual PHY transport result."""
        if self._state is not MediaTransmitState.RUNNING:
            raise RuntimeError("multimedia transmit session is not running")
        return self.mac.complete(lease_id, result)

    def snapshot(self):
        return MediaTransmitSnapshot(
            self._state, self._service_calls, self._audio_frames,
            self._video_frames, self._accepted, self._rejected, self._error,
        )

    def close(self):
        if self._state is MediaTransmitState.CLOSED:
            return
        try:
            self.encoding.close()
        except Exception as exc:
            self._state = MediaTransmitState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            raise
        self._state = MediaTransmitState.CLOSED

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


    def can_reconfigure(self, now_ns):
        """Return true only after locally queued and tracked media has drained."""
        return self.mac.is_idle(now_ns)
