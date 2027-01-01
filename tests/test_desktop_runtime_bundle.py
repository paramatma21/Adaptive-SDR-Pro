from adaptive_sdr.desktop.runtime import DesktopRuntimeBundle
from adaptive_sdr.desktop.application import DesktopServices


class FakeRuntime:
    def update_receiver_feedback(self, received, **kwargs):
        return True

    def update_latest_feedback(self, now_ns):
        return None

    def prepare(self, packet, phy_sequence, now_ns, *, retry=False):
        return None

    def snapshot(self):
        return {}

    def close(self):
        pass


class FakeService:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_desktop_runtime_bundle_composes_optional_services_without_opening_hardware():
    audio = FakeService()
    video = FakeService()
    transfer = FakeService()
    mac = FakeService()
    bundle = DesktopRuntimeBundle(
        ai_runtime=FakeRuntime(),
        ai_feedback_provider=lambda: None,
        audio_service=audio,
        video_service=video,
        transfer_service=transfer,
        submit_transfer_packets=lambda packets: len(packets),
        mac_service=mac,
    )

    services = bundle.build_services()

    assert services.ai is not None
    assert services.audio is audio
    assert services.video is video
    assert services.transfer is transfer
    assert services.mac is mac
    assert services.submit_transfer_packets(()) == 0
    services.close()
    assert audio.closed and video.closed and transfer.closed and mac.closed



def test_desktop_services_closes_voice_and_video_transport_before_mac():
    voice = FakeService()
    video_transport = FakeService()
    mac = FakeService()
    services = DesktopServices.create(
        voice=voice, video_transport=video_transport, mac=mac
    )

    services.close()

    assert voice.closed
    assert video_transport.closed
    assert mac.closed
