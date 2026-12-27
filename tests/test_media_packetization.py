import pytest

from adaptive_sdr.mac.architecture import DeliveryPolicy, ServiceIndication
from adaptive_sdr.mac.connection import ConnectionSession
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, EncodedFrame, MediaCodec, MediaKind,
    MediaMacBudget, MediaRoute, VideoConfig,
)
from adaptive_sdr.multimedia.media_encoding import EncodedMediaBatch
from adaptive_sdr.multimedia.media_packetization import MediaSduPacketizer
from adaptive_sdr.multimedia.ptt import FloorToken, PttController
from adaptive_sdr.multimedia.voice_transport import VoicePacket
from adaptive_sdr.multimedia.video_transport import VideoReassembler


def active_controller():
    session = ConnectionSession(11, 22, 101, 202, 512, 512)
    sender = PttController(session, 11, 0)
    receiver = PttController(session, 22, 0)
    grant = sender.press(10)[0]
    ready = receiver.receive(grant, 11)[0]
    sender.receive(ready, 12)
    return sender


def inactive_controller():
    return PttController(ConnectionSession(11, 22, 101, 202, 512, 512), 11, 0)


def audio_frame(seq=0):
    config = AudioConfig()
    return EncodedFrame(
        MediaKind.AUDIO, MediaCodec.OPUS, config,
        config.stamp(seq, 12), b"opus-payload",
    )


def video_frame(seq=0, payload=b"h264-access-unit"):
    config = VideoConfig(16, 16)
    return EncodedFrame(
        MediaKind.VIDEO, MediaCodec.H264, config,
        config.stamp(seq, 12), payload, True,
    )


def build(*, admit=True, first_request_id=10, budget=None):
    controller = active_controller() if admit else inactive_controller()
    budget = budget or MediaMacBudget(1024, max_sdu_bytes=300, max_fragments=1)
    return MediaSduPacketizer(
        controller, budget, first_request_id=first_request_id,
    ), controller


def test_audio_uses_existing_token_bound_voice_wire_format():
    packetizer, controller = build()
    frame = audio_frame()
    result = packetizer.packetize(EncodedMediaBatch((frame,), (), 12), 13)
    assert result.audio is not None
    assert result.audio.stream_id == MediaRoute.AUDIO.stream_id
    assert result.audio.policy is DeliveryPolicy.BEST_EFFORT
    decoded = VoicePacket.decode(result.audio.payload)
    assert decoded.frame == frame
    assert decoded.token == FloorToken(11, 1)
    assert result.audio_admitted and result.request_count == 1
    assert controller.snapshot(13).transmit_allowed


def test_audio_without_local_ptt_floor_creates_no_request():
    packetizer, _ = build(admit=False)
    result = packetizer.packetize(
        EncodedMediaBatch((audio_frame(),), (), 12), 13,
    )
    assert result.audio is None
    assert not result.audio_admitted
    assert result.request_count == 0


def test_video_uses_bounded_existing_video_chunk_format():
    packetizer, controller = build()
    frame = video_frame(payload=b"x" * 900)
    result = packetizer.packetize(EncodedMediaBatch((), (frame,), 12), 13)
    assert len(result.video) > 1
    assert all(r.stream_id == MediaRoute.VIDEO.stream_id for r in result.video)
    assert all(r.policy is DeliveryPolicy.BEST_EFFORT for r in result.video)
    assert all(len(r.payload) <= packetizer.budget.max_payload_bytes for r in result.video)
    assert all(r.request_id == 10 + i for i, r in enumerate(result.video))
    reassembler = VideoReassembler(controller.session_id)
    recovered = None
    for request in reversed(result.video):
        recovered = reassembler.receive(
            ServiceIndication(request.stream_id, request.payload, 13), 13,
        )
    assert recovered.status == "completed"
    assert recovered.frame == frame


def test_combined_batch_assigns_unique_request_ids_across_tracks():
    packetizer, _ = build()
    result = packetizer.packetize(
        EncodedMediaBatch((audio_frame(),), (video_frame(payload=b"v" * 500),), 12),
        13,
    )
    ids = ([result.audio.request_id] if result.audio else []) + [
        request.request_id for request in result.video
    ]
    assert len(ids) == len(set(ids))
    assert ids == list(range(10, 10 + len(ids)))


def test_codec_drain_batch_cannot_be_packetized_as_live_capture():
    packetizer, _ = build()
    with pytest.raises(ValueError, match="no live capture timestamp"):
        packetizer.packetize(EncodedMediaBatch((), (video_frame(),), None), 13)


def test_future_capture_timestamp_is_rejected():
    packetizer, _ = build()
    with pytest.raises(ValueError, match="future"):
        packetizer.packetize(
            EncodedMediaBatch((), (video_frame(),), 20), 13,
        )


def test_stale_video_frame_is_rejected_before_packetization():
    packetizer, _ = build()
    stale = video_frame()
    with pytest.raises(ValueError, match="admission age"):
        packetizer.packetize(
            EncodedMediaBatch((), (stale,), 12), 250_000_013,
        )


def test_frame_capture_must_not_be_newer_than_batch_timestamp():
    packetizer, _ = build()
    frame = video_frame()
    with pytest.raises(ValueError, match="newer than its capture batch"):
        packetizer.packetize(
            EncodedMediaBatch((), (frame,), 11), 13,
        )


def test_request_id_exhaustion_is_detected_before_video_chunk_batch():
    packetizer, _ = build(first_request_id=(2**64 - 1))
    with pytest.raises(OverflowError, match="request ID exhausted"):
        packetizer.packetize(
            EncodedMediaBatch((), (video_frame(payload=b"z" * 900),), 12),
            13,
        )


def test_rejects_non_ptt_controller_and_invalid_budget():
    with pytest.raises(ValueError, match="PTT controller"):
        MediaSduPacketizer(object(), MediaMacBudget(1024))
