from threading import Event

import pytest

from adaptive_sdr.desktop.services.video import VideoCommunicationService
from adaptive_sdr.multimedia.architecture import (
    EncodedFrame, MediaCodec, MediaKind, RGB24Frame, VideoConfig,
)


CFG = VideoConfig(width=32, height=24, fps_num=15, bitrate_bps=200000)


def raw_frame(sequence=0):
    stamp = CFG.stamp(sequence, 1_000_000_000 + sequence * CFG.pts_ns(1))
    return RGB24Frame(CFG, stamp, bytes([sequence % 256]) * CFG.rgb_bytes)


def encoded_frame(sequence=0):
    stamp = CFG.stamp(sequence, 1_000_000_000 + sequence * CFG.pts_ns(1))
    return EncodedFrame(MediaKind.VIDEO, MediaCodec.H264, CFG, stamp,
                        b"encoded-video-access-unit", True)


class FakeSource:
    config = CFG

    def __init__(self, frames=()):
        self.frames = list(frames)
        self.started = []
        self.closed = 0
        self.services = 0

    def start(self, *, background=True):
        self.started.append(background)

    def service(self):
        self.services += 1

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def close(self):
        self.closed += 1


class FakeEncoder:
    config = CFG

    def __init__(self, output=()):
        self.output = tuple(output)
        self.inputs = []
        self.closed = 0

    def encode(self, frame):
        self.inputs.append(frame)
        return self.output

    def flush(self):
        return ()

    def close(self):
        self.closed += 1


class FakeSink:
    def __init__(self):
        self.frames = []

    def read(self):
        return self.frames.pop(0) if self.frames else None


class FakePlayback:
    def __init__(self, fail_start=False):
        self.sink = FakeSink()
        self.fail_start = fail_start
        self.started = []
        self.received = []
        self.closed = 0
        self.played = 0

    def start(self, *, background=True):
        self.started.append(background)
        if self.fail_start:
            raise OSError("playback unavailable")

    def receive(self, indication, now_ns=None):
        self.received.append((indication, now_ns))
        return "accepted"

    def service(self):
        self.played += 1
        return True

    def close(self):
        self.closed += 1


def make_service(frames=(raw_frame(),), units=(encoded_frame(),), playback=None):
    source = FakeSource(frames)
    encoder = FakeEncoder(units)
    playback = playback or FakePlayback()
    sent = []
    service = VideoCommunicationService(source, encoder, sent.append, playback)
    return service, source, encoder, playback, sent


def test_start_is_explicit_and_starts_capture_and_playout():
    service, source, _, playback, _ = make_service()
    assert source.started == playback.started == []
    snapshot = service.start(source_background=False, playback_background=False)
    assert snapshot.active
    assert source.started == playback.started == [False]


def test_manual_capture_encodes_and_delegates_access_unit_to_existing_mac_path():
    service, source, encoder, _, sent = make_service()
    service.start(source_background=False, playback_background=False)
    assert service.transmit_once() == 1
    assert source.services == 1
    assert encoder.inputs == [raw_frame()]
    assert sent == [encoded_frame()]
    assert service.snapshot().transmitted_access_units == 1


def test_empty_capture_does_not_call_encoder_or_transmit():
    service, _, encoder, _, sent = make_service(frames=())
    service.start(source_background=False, playback_background=False)
    assert service.transmit_once() == 0
    assert encoder.inputs == sent == []
    assert service.snapshot().empty_capture_polls == 1


def test_receive_indication_delegates_to_existing_video_playback_worker():
    service, _, _, playback, _ = make_service()
    service.start(source_background=False, playback_background=False)
    assert service.receive_indication("mac-indication", 123) == "accepted"
    assert playback.received == [("mac-indication", 123)]
    assert service.snapshot().received_indications == 1


def test_playout_and_latest_frame_sink_are_exposed_to_ui_thread():
    service, _, _, playback, _ = make_service()
    service.start(source_background=False, playback_background=False)
    playback.sink.frames.append(raw_frame(1))
    assert service.read_display_frame() == raw_frame(1)
    assert service.snapshot().displayed_frames == 1
    assert service.service_playout() is True


def test_start_failure_rolls_back_source_and_encoder():
    playback = FakePlayback(fail_start=True)
    service, source, encoder, _, _ = make_service(playback=playback)
    with pytest.raises(OSError, match="playback unavailable"):
        service.start()
    assert source.closed == encoder.closed == playback.closed == 1
    assert not service.snapshot().active


def test_invalid_source_frame_is_rejected():
    service, source, _, _, _ = make_service(frames=(b"not-rgb",))
    service.start(source_background=False, playback_background=False)
    with pytest.raises(RuntimeError, match="invalid or mismatched"):
        service.transmit_once()
    assert service.snapshot().errors == 1


def test_close_is_idempotent_and_closes_all_resources():
    service, source, encoder, playback, _ = make_service()
    service.start(source_background=False, playback_background=False)
    service.close()
    service.close()
    assert source.closed == encoder.closed == playback.closed == 1
    assert not service.snapshot().active


def test_operations_require_active_service():
    service, _, _, _, _ = make_service()
    with pytest.raises(RuntimeError, match="not active"):
        service.transmit_once()
    with pytest.raises(RuntimeError, match="not active"):
        service.receive_indication("mac-indication")

def test_mac_video_admission_failure_is_not_counted_as_transmitted():
    source = FakeSource((raw_frame(),))
    encoder = FakeEncoder((encoded_frame(),))
    playback = FakePlayback()
    service = VideoCommunicationService(
        source, encoder, lambda _unit: False, playback
    )
    service.start(source_background=False, playback_background=False)

    with pytest.raises(BufferError, match="rejected by the MAC"):
        service.transmit_once()

    snapshot = service.snapshot()
    assert snapshot.transmitted_access_units == 0
    assert snapshot.errors == 1



def test_background_video_transmitter_runs_at_configured_frame_period_and_stops():
    ready = Event()
    source = FakeSource((raw_frame(0), raw_frame(1), raw_frame(2)))
    encoder = FakeEncoder((encoded_frame(),))
    playback = FakePlayback()
    sent = []

    def transmit(unit):
        sent.append(unit)
        if len(sent) >= 3:
            ready.set()
        return True

    service = VideoCommunicationService(source, encoder, transmit, playback)
    service.start(
        source_background=True,
        playback_background=False,
        transmit_background=True,
    )

    assert ready.wait(2.0)
    assert service.background_transmit_active
    service.close()

    assert len(sent) == 3
    assert not service.background_transmit_active
    assert source.closed == encoder.closed == playback.closed == 1
