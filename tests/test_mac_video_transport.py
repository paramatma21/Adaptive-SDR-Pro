from pathlib import Path
from types import SimpleNamespace

from adaptive_sdr.desktop.services.mac import MacCommunicationService
from adaptive_sdr.desktop.services.mac_video import MacVideoTransport
from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.runtime import MacNodeRuntime, UhdMacRuntime
from adaptive_sdr.mac.tdd import TddPlan, TddScheduledPort
from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.multimedia.architecture import EncodedFrame, FrameStamp, MediaCodec, MediaKind, VideoConfig
from adaptive_sdr.multimedia.video_recovery import KeyframeRequest, RecoveryReason


MODEL = CompactModel.load(
    Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
)


def _node():
    a = ConnectionEndpoint(11, 22, ConnectionRole.INITIATOR, nonce_factory=lambda: 111)
    b = ConnectionEndpoint(22, 11, ConnectionRole.RESPONDER, nonce_factory=lambda: 222)
    request = a.start(0)
    response = b.on_packet(request, 1)
    confirm = a.on_packet(response, 2)
    ready = b.on_packet(confirm, 3)
    a.on_packet(ready, 4)
    port = TddScheduledPort(TddPlan(), ConnectionRole.INITIATOR, 11, 22, a.limits)
    return MacNodeRuntime(a, port, MODEL)


class _Runtime(UhdMacRuntime):
    def __init__(self, node):
        self.node = node
        self.radio_endpoint = SimpleNamespace(
            session=SimpleNamespace(hardware_time_ns=lambda: 12345)
        )

    def close(self):
        self.node.close()


class _Playback:
    def __init__(self):
        self.received = []

    def receive(self, indication, now_ns):
        self.received.append((indication, now_ns))


def test_h264_access_units_are_packetized_as_best_effort_mac_video_sdus():
    mac = MacCommunicationService(_Runtime(_node()))
    submitted = []
    mac.submit = lambda payload, *, stream_id, policy: (
        submitted.append((payload, stream_id, policy)) or SimpleNamespace(accepted=True)
    )
    playback = _Playback()
    transport = MacVideoTransport(mac, playback_worker=playback)

    config = VideoConfig()
    frame = EncodedFrame(
        MediaKind.VIDEO, MediaCodec.H264, config,
        FrameStamp(0, 0, config.duration_ns, 0),
        b"encoded-h264-access-unit" * 400,
        keyframe=True,
    )

    assert transport.transmit_access_unit(frame)
    assert len(submitted) > 1
    assert all(stream == 2 for _, stream, _ in submitted)
    assert all(policy == DeliveryPolicy.BEST_EFFORT for _, _, policy in submitted)
    assert transport.snapshot().transmitted_frames == 1

    indication = SimpleNamespace(stream_id=2, payload=b"video-chunk")
    transport._on_delivery(indication)
    assert playback.received == [(indication, 12345)]

    transport.close()
    mac.close()


def test_h264_transport_bounds_incoming_indication_queue():
    mac = MacCommunicationService(_Runtime(_node()))
    transport = MacVideoTransport(mac, receive_queue_limit=1)
    first = SimpleNamespace(stream_id=2, payload=b"first")
    second = SimpleNamespace(stream_id=2, payload=b"second")

    transport._on_delivery(first)
    transport._on_delivery(second)

    assert transport.receive_indications() == (second,)
    assert transport.snapshot().dropped_indications == 1
    transport.close()
    mac.close()



def test_h264_keyframe_recovery_uses_reliable_mac_control_stream():
    mac = MacCommunicationService(_Runtime(_node()))
    submitted = []
    mac.submit = lambda payload, *, stream_id, policy: (
        submitted.append((payload, stream_id, policy)) or SimpleNamespace(accepted=True)
    )
    playback = _Playback()
    requests = []
    transport = MacVideoTransport(
        mac, playback_worker=playback,
        on_keyframe_request=requests.append,
    )
    request = KeyframeRequest(
        7, 123, 4, 5, RecoveryReason.PACKET_LOSS
    )

    transport._send_keyframe_request(request)

    payload, stream_id, policy = submitted[-1]
    assert payload.startswith(b"AVKR\\x01")
    assert stream_id == 3
    assert policy == DeliveryPolicy.RELIABLE
    assert transport.snapshot().keyframe_requests_sent == 1

    indication = SimpleNamespace(
        stream_id=3,
        payload=payload,
    )
    transport._on_delivery(indication)
    assert requests == [request]
    assert transport.snapshot().keyframe_requests_received == 1
    transport.close()
    mac.close()
