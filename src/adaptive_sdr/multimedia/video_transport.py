"""Phase 10.12: bounded H.264 access-unit packetization and reassembly.

Each chunk is one VIDEO-stream MAC SDU. The existing MAC remains responsible
for PDU fragmentation, sequencing, ARQ and delivery indications.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import struct
import zlib

from adaptive_sdr.mac.architecture import ServiceIndication
from adaptive_sdr.multimedia.architecture import (
    EncodedFrame, MediaKind, MediaCodec, VideoConfig, MediaRoute,
    MAX_ENCODED_UNIT_BYTES,
)

_MAGIC = b"AVVD"
_VERSION = 1
# magic, version, flags, session, seq, pts, duration, captured,
# width, height, fps_num, fps_den, bitrate, total, index, count, chunk_len,
# frame digest, chunk CRC32
_HEADER = struct.Struct("!4sBB16sQQQQHHIIIIIHHI32sI")
VIDEO_HEADER_BYTES = _HEADER.size
MAX_VIDEO_CHUNKS = 4096


class VideoPacketError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class VideoPacketizerConfig:
    max_sdu_bytes: int
    max_access_unit_bytes: int = MAX_ENCODED_UNIT_BYTES
    max_chunks: int = MAX_VIDEO_CHUNKS

    def __post_init__(self):
        if type(self.max_sdu_bytes) is not int or self.max_sdu_bytes <= VIDEO_HEADER_BYTES:
            raise ValueError("MAC SDU budget cannot carry a video chunk")
        if type(self.max_access_unit_bytes) is not int or not 1 <= self.max_access_unit_bytes <= MAX_ENCODED_UNIT_BYTES:
            raise ValueError("invalid access-unit limit")
        if type(self.max_chunks) is not int or not 1 <= self.max_chunks <= MAX_VIDEO_CHUNKS:
            raise ValueError("invalid video chunk limit")

    @property
    def chunk_bytes(self):
        return self.max_sdu_bytes - VIDEO_HEADER_BYTES


class VideoPacketizer:
    def __init__(self, session_id, config=None):
        if not isinstance(session_id, bytes) or len(session_id) != 16:
            raise ValueError("session ID must be 16 bytes")
        self.session_id = session_id
        self.config = config if config is not None else VideoPacketizerConfig(1024)
        if not isinstance(self.config, VideoPacketizerConfig):
            raise ValueError("invalid packetizer configuration")

    def packetize(self, frame):
        if (not isinstance(frame, EncodedFrame) or frame.kind != MediaKind.VIDEO
                or frame.codec != MediaCodec.H264 or not isinstance(frame.config, VideoConfig)):
            raise VideoPacketError("expected one H.264 video access unit")
        c, s, data = frame.config, frame.stamp, frame.payload
        if len(data) > self.config.max_access_unit_bytes:
            raise VideoPacketError("H.264 access unit exceeds configured bound")
        chunk_size = self.config.chunk_bytes
        count = math.ceil(len(data) / chunk_size)
        if not 1 <= count <= self.config.max_chunks:
            raise VideoPacketError("video access unit needs too many MAC SDUs")
        digest = hashlib.sha256(data).digest()
        packets = []
        for index in range(count):
            chunk = data[index * chunk_size:(index + 1) * chunk_size]
            header = _HEADER.pack(
                _MAGIC, _VERSION, int(frame.keyframe), self.session_id,
                s.sequence, s.pts_ns, s.duration_ns, s.captured_ns,
                c.width, c.height, c.fps_num, c.fps_den, c.bitrate_bps,
                len(data), index, count, len(chunk), digest, zlib.crc32(chunk) & 0xffffffff,
            )
            packets.append(header + chunk)
        return tuple(packets)


@dataclass(frozen=True, slots=True)
class VideoReassemblyConfig:
    max_access_unit_bytes: int = MAX_ENCODED_UNIT_BYTES
    max_chunks: int = MAX_VIDEO_CHUNKS
    max_inflight_frames: int = 8
    max_inflight_bytes: int = 16 * 1024 * 1024
    max_age_ns: int = 500_000_000

    def __post_init__(self):
        for value, low, high, label in (
            (self.max_access_unit_bytes, 1, MAX_ENCODED_UNIT_BYTES, "access-unit limit"),
            (self.max_chunks, 1, MAX_VIDEO_CHUNKS, "chunk limit"),
            (self.max_inflight_frames, 1, 256, "inflight frame limit"),
            (self.max_inflight_bytes, 1, 256 * 1024 * 1024, "inflight byte limit"),
            (self.max_age_ns, 1, 10_000_000_000, "reassembly age"),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError("invalid " + label)


@dataclass(frozen=True, slots=True)
class VideoReassemblyResult:
    status: str
    frame: EncodedFrame | None = None
    sequence: int | None = None


@dataclass(slots=True)
class _Assembly:
    metadata: tuple
    total: int
    count: int
    digest: bytes
    created_ns: int
    chunks: dict
    received_bytes: int = 0


class VideoReassembler:
    """Single-session bounded receiver; serialize calls with MAC indications."""
    def __init__(self, session_id, config=None):
        if not isinstance(session_id, bytes) or len(session_id) != 16:
            raise ValueError("session ID must be 16 bytes")
        self.session_id = session_id
        self.config = config if config is not None else VideoReassemblyConfig()
        if not isinstance(self.config, VideoReassemblyConfig):
            raise ValueError("invalid reassembly configuration")
        self._frames = OrderedDict()
        self._bytes = 0
        self._clock = None
        self._counts = {"accepted": 0, "completed": 0, "duplicate": 0,
                        "malformed": 0, "foreign": 0, "expired": 0,
                        "capacity": 0, "corrupt": 0}

    def _drop(self, sequence):
        old = self._frames.pop(sequence, None)
        if old is not None:
            self._bytes -= old.received_bytes

    def _expire(self, now_ns):
        for seq, item in list(self._frames.items()):
            if now_ns - item.created_ns > self.config.max_age_ns:
                self._drop(seq)
                self._counts["expired"] += 1

    def receive(self, indication, now_ns):
        if type(now_ns) is not int or now_ns < 0 or (self._clock is not None and now_ns < self._clock):
            raise ValueError("invalid or backwards reassembly clock")
        self._clock = now_ns
        self._expire(now_ns)
        if not isinstance(indication, ServiceIndication) or indication.stream_id != MediaRoute.VIDEO.stream_id:
            return self._result("wrong_stream")
        body = indication.payload
        if not isinstance(body, bytes) or len(body) <= VIDEO_HEADER_BYTES:
            return self._result("malformed")
        try:
            (magic, version, flags, session, seq, pts, duration, captured,
             width, height, fps_num, fps_den, bitrate, total, index, count,
             chunk_len, digest, crc) = _HEADER.unpack_from(body)
            chunk = body[VIDEO_HEADER_BYTES:]
            if (magic != _MAGIC or version != _VERSION or flags not in (0, 1)
                    or chunk_len != len(chunk) or not chunk or zlib.crc32(chunk) & 0xffffffff != crc):
                raise VideoPacketError("invalid video chunk header or CRC")
            if session != self.session_id:
                self._counts["foreign"] += 1
                return VideoReassemblyResult("foreign", sequence=seq)
            if (not 1 <= total <= self.config.max_access_unit_bytes
                    or not 1 <= count <= self.config.max_chunks or not 0 <= index < count
                    or count > total or chunk_len > total
                    or width % 2 or height % 2 or width < 16 or height < 16
                    or width > 1920 or height > 1920 or width * height > 1920 * 1080
                    or fps_num < 1 or fps_den < 1 or duration < 1):
                raise VideoPacketError("video chunk metadata outside limits")
            video = VideoConfig(width, height, fps_num, fps_den, bitrate)
            if total > count * (len(chunk) if index == count - 1 else len(chunk)):
                # Chunk geometry is verified again when all chunks arrive.
                pass
            metadata = (flags, pts, duration, captured, video)
        except (ValueError, struct.error, OverflowError):
            self._counts["malformed"] += 1
            return VideoReassemblyResult("malformed")

        item = self._frames.get(seq)
        if item is None:
            if len(self._frames) >= self.config.max_inflight_frames:
                self._counts["capacity"] += 1
                return VideoReassemblyResult("capacity", sequence=seq)
            item = _Assembly(metadata, total, count, digest, now_ns, {})
            self._frames[seq] = item
        elif (item.metadata != metadata or item.total != total or item.count != count
              or item.digest != digest):
            self._drop(seq)
            self._counts["corrupt"] += 1
            return VideoReassemblyResult("corrupt", sequence=seq)

        old = item.chunks.get(index)
        if old is not None:
            if old == chunk:
                self._counts["duplicate"] += 1
                return VideoReassemblyResult("duplicate", sequence=seq)
            self._drop(seq)
            self._counts["corrupt"] += 1
            return VideoReassemblyResult("corrupt", sequence=seq)
        if self._bytes + len(chunk) > self.config.max_inflight_bytes or item.received_bytes + len(chunk) > total:
            self._drop(seq)
            self._counts["capacity"] += 1
            return VideoReassemblyResult("capacity", sequence=seq)
        item.chunks[index] = chunk
        item.received_bytes += len(chunk)
        self._bytes += len(chunk)
        self._counts["accepted"] += 1
        if len(item.chunks) != count:
            return VideoReassemblyResult("accepted", sequence=seq)

        data = b"".join(item.chunks[i] for i in range(count))
        self._drop(seq)
        if len(data) != total or hashlib.sha256(data).digest() != digest:
            self._counts["corrupt"] += 1
            return VideoReassemblyResult("corrupt", sequence=seq)
        flags, pts, duration, captured, video = metadata
        try:
            from adaptive_sdr.multimedia.architecture import FrameStamp
            stamp = FrameStamp(seq, pts, duration, captured)
            frame = EncodedFrame(MediaKind.VIDEO, MediaCodec.H264, video, stamp, data, bool(flags))
        except ValueError:
            self._counts["malformed"] += 1
            return VideoReassemblyResult("malformed", sequence=seq)
        self._counts["completed"] += 1
        return VideoReassemblyResult("completed", frame, seq)

    def _result(self, status):
        self._counts[status] = self._counts.get(status, 0) + 1
        return VideoReassemblyResult(status)

    def snapshot(self):
        return {"inflight_frames": len(self._frames), "inflight_bytes": self._bytes,
                "counters": dict(self._counts)}
