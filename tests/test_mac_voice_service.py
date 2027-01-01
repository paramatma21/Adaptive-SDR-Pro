from pathlib import Path
from types import SimpleNamespace

from adaptive_sdr.desktop.services.mac import MacCommunicationService
from adaptive_sdr.desktop.services.voice import MacVoiceService
from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.runtime import MacNodeRuntime, UhdMacRuntime
from adaptive_sdr.mac.tdd import TddPlan, TddScheduledPort
from adaptive_sdr.multimedia.architecture import AudioConfig, FrameStamp, MediaCodec, MediaKind, EncodedFrame, PCM16Frame


MODEL = CompactModel.load(
    Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
)


def _pair():
    a = ConnectionEndpoint(11, 22, ConnectionRole.INITIATOR, nonce_factory=lambda: 111)
    b = ConnectionEndpoint(22, 11, ConnectionRole.RESPONDER, nonce_factory=lambda: 222)
    request = a.start(0)
    response = b.on_packet(request, 1)
    confirm = a.on_packet(response, 2)
    ready = b.on_packet(confirm, 3)
    a.on_packet(ready, 4)
    return a


class _Clock:
    def __init__(self):
        self.value = 10_000_000

    def hardware_time_ns(self):
        self.value += 1_000_000
        return self.value


class _Runtime(UhdMacRuntime):
    def __init__(self, node):
        self.node = node
        self.radio_endpoint = SimpleNamespace(session=_Clock())
        self.closed = False

    def service_once(self):
        return {"transmitted": False, "delivered": ()}

    def close(self):
        self.closed = True
        self.node.close()


class _Encoder:
    def __init__(self, config):
        self.config = config
        self.closed = False

    def reset(self):
        pass

    def encode(self, frame):
        encoded = EncodedFrame(
            MediaKind.AUDIO, MediaCodec.OPUS, self.config,
            frame.stamp, b"opus-frame",
        )
        return (encoded,)

    def close(self):
        self.closed = True


class _Decoder:
    def __init__(self, config):
        self.config = config
        self.closed = False

    def reset(self):
        pass

    def decode(self, frame):
        return (PCM16Frame(self.config, frame.stamp, bytes(self.config.pcm_bytes)),)

    def conceal(self, stamp):
        return PCM16Frame(self.config, stamp, bytes(self.config.pcm_bytes))

    def close(self):
        self.closed = True


class _Capture:
    def __init__(self):
        self.started = self.closed = False

    def start(self):
        self.started = True

    def read(self):
        return None

    def close(self):
        self.closed = True


class _Playback:
    def __init__(self):
        self.started = self.closed = False

    def start(self):
        self.started = True

    def write(self, frame):
        return True

    def close(self):
        self.closed = True


def test_mac_voice_service_attaches_ptt_opus_jitter_without_opening_devices():
    connection = _pair()
    port = TddScheduledPort(
        TddPlan(), ConnectionRole.INITIATOR, 11, 22, connection.limits
    )
    node = MacNodeRuntime(connection, port, MODEL)
    runtime = _Runtime(node)
    mac = MacCommunicationService(runtime)
    config = AudioConfig()
    encoder, decoder = _Encoder(config), _Decoder(config)
    capture, playback = _Capture(), _Playback()
    voice = MacVoiceService(
        mac, audio_config=config, encoder=encoder, decoder=decoder,
        capture=capture, playback=playback,
    )

    assert node._voice_transmitter is voice.transmitter
    assert not capture.started and not playback.started
    assert voice.snapshot().active

    mac.start()
    voice.audio_service.start()
    assert capture.started and playback.started
    assert voice.audio_service.capture_once() is None
    assert voice.audio_service.receive_once() == 0

    voice.close()
    assert capture.closed and playback.closed
    assert encoder.closed and decoder.closed
    assert node._voice_transmitter is None
    mac.close()
    assert runtime.closed
