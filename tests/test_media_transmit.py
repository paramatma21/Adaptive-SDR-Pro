import pytest

from adaptive_sdr.mac.architecture import PhyTxResult
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, EncodedFrame, FrameStamp, MediaCodec, MediaKind,
    PCM16Frame, RGB24Frame, VideoConfig,
)
from adaptive_sdr.multimedia.media_capture import MediaCaptureBatch
from adaptive_sdr.multimedia.media_encoding import MediaEncodingSession
from adaptive_sdr.multimedia.media_transmit import (
    MediaTransmitSession, MediaTransmitState,
)
from test_media_mac import coordinator as make_mac


class Clock:
    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


class FakeCapture:
    def __init__(self, audio_config, video_config, batch):
        self.audio = type("Source", (), {"config": audio_config})()
        self.video = type("Source", (), {"config": video_config})()
        self.batch = batch
        self.closed = False
        self.started = False

    def start(self):
        self.started = True

    def service(self):
        batch, self.batch = self.batch, MediaCaptureBatch(None, None, self.batch.captured_at_ns)
        return batch

    def close(self):
        self.closed = True


class FakeEncoder:
    def __init__(self, config, kind, codec, *, fail=False):
        self.config, self.kind, self.codec = config, kind, codec
        self.fail = fail
        self.closed = False

    def encode(self, frame):
        if self.fail:
            raise RuntimeError("encode failed")
        return (EncodedFrame(
            self.kind, self.codec, self.config, frame.stamp,
            b"opus-payload" if self.kind is MediaKind.AUDIO else b"h264-access-unit",
            self.kind is MediaKind.VIDEO,
        ),)

    def flush(self):
        return ()

    def close(self):
        self.closed = True


def build(*, include_audio=True, include_video=True, fail_audio=False):
    mac, tx, flows, now = make_mac()
    audio_config, video_config = AudioConfig(), VideoConfig(16, 16)
    audio = None
    video = None
    if include_audio:
        stamp = audio_config.stamp(0, now)
        audio = PCM16Frame(audio_config, stamp, bytes(audio_config.pcm_bytes))
    if include_video:
        stamp = video_config.stamp(0, now)
        video = RGB24Frame(video_config, stamp, bytes(video_config.rgb_bytes))
    capture = FakeCapture(
        audio_config, video_config, MediaCaptureBatch(audio, video, now),
    )
    audio_encoder = FakeEncoder(
        audio_config, MediaKind.AUDIO, MediaCodec.OPUS, fail=fail_audio,
    )
    video_encoder = FakeEncoder(video_config, MediaKind.VIDEO, MediaCodec.H264)
    encoding = MediaEncodingSession(capture, audio_encoder, video_encoder)
    clock = Clock(now)
    session = MediaTransmitSession(encoding, mac, clock=clock)
    return session, capture, audio_encoder, video_encoder, mac, tx, now, clock


def test_one_service_connects_capture_encoding_packetization_and_mac_admission():
    session, capture, audio_encoder, video_encoder, mac, tx, now, clock = build()
    session.start()
    result = session.service()

    assert capture.started
    assert len(result.encoded.audio) == 1
    assert len(result.encoded.video) == 1
    assert result.submission.packetized.request_count > 0
    assert result.submission.accepted_count == result.submission.packetized.request_count
    snapshot = session.snapshot()
    assert snapshot.state is MediaTransmitState.RUNNING
    assert snapshot.service_calls == 1
    assert snapshot.encoded_audio_frames == snapshot.encoded_video_frames == 1
    assert snapshot.accepted_sdus == result.submission.accepted_count

    session.close()
    assert capture.closed and audio_encoder.closed and video_encoder.closed
    assert session.snapshot().state is MediaTransmitState.CLOSED


def test_empty_capture_batch_is_a_valid_noop_submission():
    session, *_rest, now, clock = build(include_audio=False, include_video=False)
    session.start()
    result = session.service()
    assert result.encoded.audio == result.encoded.video == ()
    assert result.submission.requests == ()
    assert result.submission.all_accepted
    session.close()


def test_prepared_lease_is_exposed_for_phy_owner_without_transmitting():
    session, *_rest, mac, tx, now, clock = build(include_audio=False)
    session.start()
    submitted = session.service()
    video_ids = {
        packet_id
        for item in submitted.submission.requests
        for packet_id in item.packet_ids
    }
    lease = session.prepare_next(1, now)
    assert lease is not None
    assert lease.record.packet.packet_id in video_ids

    burst = lease.adaptive.burst
    reservation = burst.reservation
    assert session.eligible(lease.lease_id, reservation.start_ns)
    session.complete(
        lease.lease_id,
        PhyTxResult(burst.phy_sequence, True, reservation.end_ns),
    )
    assert tx.queue.snapshot(reservation.end_ns).active is None
    session.close()


def test_clock_cannot_move_backwards():
    session, *_rest, now, clock = build()
    session.start()
    session.service(now)
    with pytest.raises(ValueError, match="moved backwards"):
        session.prepare_next(1, now - 1)
    session.close()


def test_encoder_failure_marks_transmit_session_failed():
    session, capture, audio_encoder, video_encoder, *_ = build(fail_audio=True)
    session.start()
    with pytest.raises(RuntimeError, match="encode failed"):
        session.service()
    assert session.snapshot().state is MediaTransmitState.FAILED
    session.close()
    assert capture.closed and audio_encoder.closed and video_encoder.closed


def test_session_is_single_use_and_close_is_idempotent():
    session, *_ = build()
    session.start()
    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="single-use"):
        session.start()
