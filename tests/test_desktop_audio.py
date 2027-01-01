from dataclasses import dataclass
from threading import Event

import pytest

from adaptive_sdr.desktop.services.audio import AudioCommunicationService


class FakeAudioDevice:
    def __init__(self, frames=()):
        self.frames = list(frames)
        self.started = 0
        self.closed = 0
        self.written = []

    def start(self):
        self.started += 1

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def write(self, frame):
        self.written.append(frame)
        return True

    def close(self):
        self.closed += 1


def make_service(captured=(b"pcm",), received=(b"remote-pcm",), transmit=None):
    capture = FakeAudioDevice(captured)
    playback = FakeAudioDevice()
    sent = []
    service = AudioCommunicationService(
        capture, playback,
        transmit or (lambda frame: sent.append(frame) or "accepted"),
        lambda: received,
    )
    return service, capture, playback, sent


def test_start_opens_capture_and_playback_only_on_explicit_request():
    service, capture, playback, _ = make_service()
    assert capture.started == playback.started == 0
    snapshot = service.start()
    assert snapshot.active
    assert capture.started == playback.started == 1


def test_capture_poll_delegates_frame_to_existing_voice_transmit_path():
    service, _, _, sent = make_service()
    service.start()
    assert service.capture_once() == "accepted"
    assert sent == [b"pcm"]
    assert service.snapshot().transmitted_frames == 1


def test_empty_capture_poll_does_not_call_transmit():
    service, _, _, sent = make_service(captured=())
    service.start()
    assert service.capture_once() is None
    assert sent == []
    assert service.snapshot().empty_capture_polls == 1


def test_receive_poll_writes_decoded_frames_to_playback():
    service, _, playback, _ = make_service(received=(b"a", b"b"))
    service.start()
    assert service.receive_once() == 2
    assert playback.written == [b"a", b"b"]
    assert service.snapshot().played_frames == 2


def test_start_failure_rolls_back_capture():
    capture = FakeAudioDevice()
    class FailedPlayback(FakeAudioDevice):
        def start(self):
            raise OSError("device unavailable")
    playback = FailedPlayback()
    service = AudioCommunicationService(capture, playback, lambda frame: None, lambda: ())
    with pytest.raises(OSError, match="device unavailable"):
        service.start()
    assert capture.closed == 1
    assert not service.snapshot().active


def test_close_is_idempotent_and_stops_both_devices():
    service, capture, playback, _ = make_service()
    service.start()
    service.close()
    service.close()
    assert capture.closed == playback.closed == 1
    assert not service.snapshot().active


def test_polling_requires_active_service():
    service, _, _, _ = make_service()
    with pytest.raises(RuntimeError, match="not active"):
        service.capture_once()
    with pytest.raises(RuntimeError, match="not active"):
        service.receive_once()



def test_background_audio_worker_polls_at_frame_cadence_and_stops_cleanly():
    capture = FakeAudioDevice((b"one", b"two", b"three"))
    playback = FakeAudioDevice()
    sent = []
    ready = Event()

    def transmit(frame):
        sent.append(frame)
        if len(sent) >= 3:
            ready.set()
        return True

    service = AudioCommunicationService(capture, playback, transmit, lambda: ())
    service.start(background=True)

    assert ready.wait(1.0)
    assert service.background_active
    service.close()

    assert sent == [b"one", b"two", b"three"]
    assert not service.background_active
    assert capture.closed == playback.closed == 1
