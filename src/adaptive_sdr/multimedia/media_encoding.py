"""Phase 10.20 — coordinated audio/video capture-to-codec session.

The session consumes MediaCaptureBatch objects and encodes each available
track with its persistent Opus/H.264 encoder. It does not packetize, submit
MAC traffic, open an SDR, or create a GUI.
"""
from dataclasses import dataclass
from enum import Enum

from adaptive_sdr.multimedia.architecture import (
    EncodedFrame, MediaCodec, MediaKind, PCM16Frame, RGB24Frame,
)


class MediaEncodingSessionState(str, Enum):
    NEW = "new"
    RUNNING = "running"
    FAILED = "failed"
    DRAINED = "drained"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class EncodedMediaBatch:
    audio: tuple[EncodedFrame, ...]
    video: tuple[EncodedFrame, ...]
    captured_at_ns: int | None


@dataclass(frozen=True, slots=True)
class MediaEncodingSessionSnapshot:
    state: MediaEncodingSessionState
    raw_audio_frames: int
    raw_video_frames: int
    encoded_audio_frames: int
    encoded_video_frames: int
    error: str | None


class MediaEncodingSession:
    """Coordinate one shared-timeline capture session and its two encoders.

    Audio/video encoders must be constructed for the exact configurations
    used by the capture sources. Codec instances and the capture session are
    owned by this wrapper and are closed together.
    """

    def __init__(self, capture_session, opus_encoder, h264_encoder):
        audio_source = getattr(capture_session, "audio", None)
        video_source = getattr(capture_session, "video", None)
        if audio_source is None or video_source is None:
            raise ValueError("expected a coordinated media capture session")
        if getattr(opus_encoder, "config", None) != getattr(audio_source, "config", None):
            raise ValueError("Opus encoder configuration must match audio capture")
        if getattr(h264_encoder, "config", None) != getattr(video_source, "config", None):
            raise ValueError("H.264 encoder configuration must match video capture")
        for encoder in (opus_encoder, h264_encoder):
            if not all(callable(getattr(encoder, name, None))
                       for name in ("encode", "flush", "close")):
                raise ValueError("encoders must provide encode, flush and close")
        if not all(callable(getattr(capture_session, name, None))
                   for name in ("start", "service", "close")):
            raise ValueError("capture session must provide start, service and close")
        self.capture = capture_session
        self.audio_encoder = opus_encoder
        self.video_encoder = h264_encoder
        self._state = MediaEncodingSessionState.NEW
        self._raw_audio = self._raw_video = 0
        self._encoded_audio = self._encoded_video = 0
        self._error = None

    @staticmethod
    def _validate_output(output, kind, codec, config):
        if not isinstance(output, tuple):
            raise RuntimeError("codec output must be a tuple of encoded frames")
        for frame in output:
            if (not isinstance(frame, EncodedFrame) or frame.kind is not kind
                    or frame.codec is not codec or frame.config != config):
                raise RuntimeError("codec returned an invalid or mismatched encoded frame")
        return output

    def start(self):
        if self._state is not MediaEncodingSessionState.NEW:
            raise RuntimeError("media encoding session is single-use")
        try:
            self.capture.start()
            self._state = MediaEncodingSessionState.RUNNING
            return self.snapshot()
        except Exception as exc:
            self._state = MediaEncodingSessionState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            for resource in (self.capture, self.video_encoder, self.audio_encoder):
                try:
                    resource.close()
                except Exception:
                    pass
            raise RuntimeError(self._error) from exc

    def service(self):
        if self._state is not MediaEncodingSessionState.RUNNING:
            raise RuntimeError("media encoding session is not running")
        try:
            batch = self.capture.service()
            audio_output = ()
            video_output = ()
            if batch.audio is not None:
                if not isinstance(batch.audio, PCM16Frame):
                    raise RuntimeError("capture returned an invalid PCM16 frame")
                audio_output = self._validate_output(
                    self.audio_encoder.encode(batch.audio),
                    MediaKind.AUDIO, MediaCodec.OPUS, self.audio_encoder.config,
                )
                self._raw_audio += 1
                self._encoded_audio += len(audio_output)
            if batch.video is not None:
                if not isinstance(batch.video, RGB24Frame):
                    raise RuntimeError("capture returned an invalid RGB24 frame")
                video_output = self._validate_output(
                    self.video_encoder.encode(batch.video),
                    MediaKind.VIDEO, MediaCodec.H264, self.video_encoder.config,
                )
                self._raw_video += 1
                self._encoded_video += len(video_output)
            return EncodedMediaBatch(audio_output, video_output, batch.captured_at_ns)
        except Exception as exc:
            self._state = MediaEncodingSessionState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            raise

    def flush(self):
        """Stop capture and drain codec output without transmitting it."""
        if self._state is not MediaEncodingSessionState.RUNNING:
            raise RuntimeError("media encoding session is not running")
        try:
            self.capture.close()
            audio_tail = self._validate_output(
                self.audio_encoder.flush(), MediaKind.AUDIO, MediaCodec.OPUS,
                self.audio_encoder.config,
            )
            video_tail = self._validate_output(
                self.video_encoder.flush(), MediaKind.VIDEO, MediaCodec.H264,
                self.video_encoder.config,
            )
            self._encoded_audio += len(audio_tail)
            self._encoded_video += len(video_tail)
            self._state = MediaEncodingSessionState.DRAINED
            return EncodedMediaBatch(audio_tail, video_tail, None)
        except Exception as exc:
            self._state = MediaEncodingSessionState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            raise

    def snapshot(self):
        return MediaEncodingSessionSnapshot(
            self._state, self._raw_audio, self._raw_video,
            self._encoded_audio, self._encoded_video, self._error,
        )

    def close(self):
        if self._state is MediaEncodingSessionState.CLOSED:
            return
        errors = []
        for label, resource in (
            ("capture", self.capture),
            ("H.264 encoder", self.video_encoder),
            ("Opus encoder", self.audio_encoder),
        ):
            try:
                resource.close()
            except Exception as exc:
                errors.append(f"{label} close: {type(exc).__name__}: {exc}")
        self._state = MediaEncodingSessionState.CLOSED
        if errors:
            self._error = "; ".join(errors)
            raise RuntimeError(self._error)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
