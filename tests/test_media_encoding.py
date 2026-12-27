import pytest

from adaptive_sdr.multimedia.architecture import (
    AudioConfig, EncodedFrame, FrameStamp, MediaCodec, MediaKind,
    PCM16Frame, RGB24Frame, VideoConfig,
)
from adaptive_sdr.multimedia.media_capture import MediaCaptureBatch
from adaptive_sdr.multimedia.media_encoding import (
    MediaEncodingSession, MediaEncodingSessionState,
)


class FakeCapture:
    def __init__(self, audio_config, video_config, batches=()):
        self.audio = type("Source", (), {"config": audio_config})()
        self.video = type("Source", (), {"config": video_config})()
        self.batches = list(batches)
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def service(self):
        if self.batches:
            return self.batches.pop(0)
        return MediaCaptureBatch(None, None, 123)

    def close(self):
        self.closed = True


class FakeEncoder:
    def __init__(self, config, kind, codec, *, delayed=False, fail=False):
        self.config = config
        self.kind = kind
        self.codec = codec
        self.delayed = delayed
        self.fail = fail
        self.pending = []
        self.closed = False
        self.flush_calls = 0

    def _frame(self, raw):
        return EncodedFrame(
            self.kind, self.codec, self.config, raw.stamp, b"encoded",
            keyframe=(self.kind is MediaKind.VIDEO),
        )

    def encode(self, raw):
        if self.fail:
            raise RuntimeError("encoder failed")
        frame = self._frame(raw)
        if self.delayed:
            self.pending.append(frame)
            return ()
        return (frame,)

    def flush(self):
        self.flush_calls += 1
        result = tuple(self.pending)
        self.pending.clear()
        return result

    def close(self):
        self.closed = True


def make_batch(audio=True, video=True):
    ac, vc = AudioConfig(), VideoConfig(16, 16)
    af = PCM16Frame(ac, FrameStamp(0, 0, ac.duration_ns, 100), bytes(ac.pcm_bytes)) if audio else None
    vf = RGB24Frame(vc, FrameStamp(0, 0, vc.pts_ns(1), 100), bytes(vc.rgb_bytes)) if video else None
    return ac, vc, MediaCaptureBatch(af, vf, 123)


def build(*, delayed_video=False, fail_audio=False, batches=None):
    ac, vc, first = make_batch()
    capture = FakeCapture(ac, vc, [first] if batches is None else batches)
    audio = FakeEncoder(ac, MediaKind.AUDIO, MediaCodec.OPUS, fail=fail_audio)
    video = FakeEncoder(vc, MediaKind.VIDEO, MediaCodec.H264, delayed=delayed_video)
    return MediaEncodingSession(capture, audio, video), capture, audio, video


def test_encodes_both_tracks_from_one_capture_batch():
    session, capture, audio, video = build()
    session.start()
    result = session.service()
    assert capture.started
    assert len(result.audio) == len(result.video) == 1
    assert result.audio[0].stamp.pts_ns == result.video[0].stamp.pts_ns
    snap = session.snapshot()
    assert (snap.raw_audio_frames, snap.raw_video_frames) == (1, 1)
    assert (snap.encoded_audio_frames, snap.encoded_video_frames) == (1, 1)
    session.close()
    assert capture.closed and audio.closed and video.closed


def test_video_encoder_can_buffer_until_flush_without_fabricating_output():
    session, _, _, video = build(delayed_video=True)
    session.start()
    result = session.service()
    assert result.audio and result.video == ()
    tail = session.flush()
    assert tail.audio == () and len(tail.video) == 1
    assert tail.captured_at_ns is None
    assert video.flush_calls == 1
    assert session.snapshot().state is MediaEncodingSessionState.DRAINED
    session.close()


def test_missing_track_is_independently_optional():
    ac, vc, batch = make_batch(audio=False, video=True)
    session, _, _, _ = build(batches=[batch])
    session.start()
    result = session.service()
    assert result.audio == () and len(result.video) == 1
    session.close()


def test_encoder_configuration_must_match_capture_source():
    ac, vc, _ = make_batch()
    capture = FakeCapture(ac, vc)
    wrong = FakeEncoder(AudioConfig(48000, 1, 40, 24000),
                       MediaKind.AUDIO, MediaCodec.OPUS)
    video = FakeEncoder(vc, MediaKind.VIDEO, MediaCodec.H264)
    with pytest.raises(ValueError, match="Opus encoder configuration"):
        MediaEncodingSession(capture, wrong, video)


def test_encoder_failure_marks_session_failed():
    session, _, _, _ = build(fail_audio=True)
    session.start()
    with pytest.raises(RuntimeError, match="encoder failed"):
        session.service()
    assert session.snapshot().state is MediaEncodingSessionState.FAILED
    session.close()


def test_startup_failure_closes_codecs():
    class BrokenCapture(FakeCapture):
        def start(self):
            raise RuntimeError("capture failed")
    ac, vc, _ = make_batch()
    capture = BrokenCapture(ac, vc)
    audio = FakeEncoder(ac, MediaKind.AUDIO, MediaCodec.OPUS)
    video = FakeEncoder(vc, MediaKind.VIDEO, MediaCodec.H264)
    session = MediaEncodingSession(capture, audio, video)
    with pytest.raises(RuntimeError, match="capture failed"):
        session.start()
    assert capture.closed and audio.closed and video.closed
    assert session.snapshot().state is MediaEncodingSessionState.FAILED


def test_session_is_single_use_and_close_is_idempotent():
    session, _, _, _ = build()
    session.start()
    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="single-use"):
        session.start()
