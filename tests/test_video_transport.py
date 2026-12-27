import hashlib
import pytest

from adaptive_sdr.mac.architecture import ServiceIndication
from adaptive_sdr.multimedia.architecture import (
    EncodedFrame, FrameStamp, MediaCodec, MediaKind, VideoConfig, MediaRoute,
)
from adaptive_sdr.multimedia.video_transport import (
    VIDEO_HEADER_BYTES, VideoPacketizer, VideoPacketizerConfig,
    VideoReassembler, VideoReassemblyConfig,
)


SESSION = bytes.fromhex("00112233445566778899aabbccddeeff")


def frame(payload=b"x" * 5000, seq=4, keyframe=True):
    config = VideoConfig(320, 240, 15, 1, 200000)
    stamp = FrameStamp(seq, config.pts_ns(seq), 1_000_000_000 // 15, 10_000_000)
    return EncodedFrame(MediaKind.VIDEO, MediaCodec.H264, config, stamp, payload, keyframe)


def indications(chunks, now=20_000_000):
    return [ServiceIndication(MediaRoute.VIDEO.stream_id, p, now) for p in chunks]


def test_packetize_and_reassemble_out_of_order_exactly():
    original = frame()
    chunks = VideoPacketizer(SESSION, VideoPacketizerConfig(700)).packetize(original)
    assert len(chunks) > 1
    assert all(len(p) <= 700 for p in chunks)
    rx = VideoReassembler(SESSION)
    results = [rx.receive(x, 20_000_000) for x in reversed(indications(chunks))]
    complete = [r.frame for r in results if r.frame is not None]
    assert complete == [original]
    assert rx.snapshot()["inflight_bytes"] == 0


def test_single_sdu_frame():
    original = frame(b"short")
    chunks = VideoPacketizer(SESSION, VideoPacketizerConfig(1000)).packetize(original)
    result = VideoReassembler(SESSION).receive(indications(chunks)[0], 20_000_000)
    assert result.frame == original


def test_duplicate_chunk_is_ignored():
    chunks = VideoPacketizer(SESSION, VideoPacketizerConfig(700)).packetize(frame())
    rx = VideoReassembler(SESSION)
    indication = indications(chunks)[0]
    assert rx.receive(indication, 20_000_000).status == "accepted"
    assert rx.receive(indication, 20_000_000).status == "duplicate"


def test_corrupt_chunk_crc_rejected():
    chunks = VideoPacketizer(SESSION, VideoPacketizerConfig(700)).packetize(frame())
    bad = bytearray(chunks[0])
    bad[-1] ^= 0x01
    result = VideoReassembler(SESSION).receive(ServiceIndication(2, bytes(bad), 20_000_000), 20_000_000)
    assert result.status == "malformed"


def test_foreign_session_rejected():
    chunks = VideoPacketizer(SESSION, VideoPacketizerConfig(700)).packetize(frame())
    assert VideoReassembler(b"z" * 16).receive(indications(chunks)[0], 20_000_000).status == "foreign"


def test_expired_partial_frame_released():
    chunks = VideoPacketizer(SESSION, VideoPacketizerConfig(700)).packetize(frame())
    rx = VideoReassembler(SESSION, VideoReassemblyConfig(max_age_ns=100))
    assert rx.receive(indications(chunks)[0], 20_000_000).status == "accepted"
    rx.receive(ServiceIndication(2, b"bad", 20_000_200), 20_000_200)
    assert rx.snapshot()["inflight_frames"] == 0
    assert rx.snapshot()["counters"]["expired"] == 1


def test_inflight_capacity_is_bounded():
    chunks = VideoPacketizer(SESSION, VideoPacketizerConfig(700)).packetize(frame())
    rx = VideoReassembler(SESSION, VideoReassemblyConfig(max_inflight_frames=1))
    assert rx.receive(indications(chunks)[0], 20_000_000).status == "accepted"
    other = VideoPacketizer(SESSION, VideoPacketizerConfig(700)).packetize(frame(seq=5))
    assert rx.receive(indications(other)[0], 20_000_000).status == "capacity"


def test_packetizer_rejects_wrong_media_type():
    with pytest.raises((ValueError, TypeError)):
        VideoPacketizer(SESSION).packetize(None)


def test_packetizer_rejects_invalid_session():
    with pytest.raises(ValueError):
        VideoPacketizer(b"short")


def test_receiver_rejects_wrong_stream():
    rx = VideoReassembler(SESSION)
    assert rx.receive(ServiceIndication(1, b"not-video", 20_000_000), 20_000_000).status == "wrong_stream"


def test_receiver_rejects_backwards_clock():
    rx = VideoReassembler(SESSION)
    rx.receive(ServiceIndication(2, b"bad", 20_000_000), 20_000_000)
    with pytest.raises(ValueError):
        rx.receive(ServiceIndication(2, b"bad", 19_000_000), 19_000_000)
