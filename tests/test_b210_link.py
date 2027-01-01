import numpy as np
import pytest

from adaptive_sdr.hardware.b210_link import (
    B210EndpointProfile,
    TwoB210LinkProfile,
    TwoB210LinkService,
)
from adaptive_sdr.hardware.config import RadioConfig


def endpoint(label, serial, rx_mhz, tx_mhz):
    radio = RadioConfig(
        frequency_hz=rx_mhz * 1e6,
        sample_rate=1e6,
        gain_db=18.0,
        channels=(0, 1),
        serial=serial,
        tx_frequency_hz=tx_mhz * 1e6,
        tx_sample_rate=1e6,
        tx_gain_db=18.0,
    )
    return B210EndpointProfile(label, serial, radio)


def pair():
    return TwoB210LinkProfile(
        endpoint("Endpoint A", "serial-a", 2460, 2450),
        endpoint("Endpoint B", "serial-b", 2450, 2460),
    )


def unpinned_pair():
    return TwoB210LinkProfile(
        endpoint("Endpoint A", None, 2460, 2450),
        endpoint("Endpoint B", None, 2450, 2460),
    )


class FakeBackend:
    def __init__(self):
        self.opened = None
        self.closed = False

    def readback(self):
        return {"rx": {0: {"frequency_hz": 2460e6}}}

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, backend, config):
        self.backend = backend
        self.config = config
        self.max_block = 64
        self.opened = False
        self.closed = False
        self.active = None
        self.sent = []
        self.received = np.ones((2, 4), dtype=np.complex64)

    def open(self):
        self.opened = True
        self.backend.opened = self.config

    def close(self):
        self.closed = True
        self.backend.close()
        self.opened = False
        self.active = None

    def start_tx(self):
        assert self.opened and self.active is None
        self.active = "tx"

    def stop_tx(self):
        assert self.active == "tx"
        self.active = None

    def send(self, samples, *, timeout=0.1):
        assert self.active == "tx"
        self.sent.append((samples.copy(), timeout))
        return samples.shape[1]

    def start_rx(self):
        assert self.opened and self.active is None
        self.active = "rx"

    def stop_rx(self):
        assert self.active == "rx"
        self.active = None

    def receive(self, count, *, timeout=0.1):
        assert self.active == "rx"
        return self.received[:, :count].copy()


def make_service(discovered=None, profile=None):
    backends = []
    sessions = []

    def backend_factory():
        backend = FakeBackend()
        backends.append(backend)
        return backend

    def session_factory(backend, config):
        session = FakeSession(backend, config)
        sessions.append(session)
        return session

    service = TwoB210LinkService(
        profile or pair(),
        discover_fn=lambda: discovered or [
            "type=b200,serial=serial-a",
            "type=b200,serial=serial-b",
        ],
        backend_factory=backend_factory,
        session_factory=session_factory,
    )
    return service, backends, sessions


def test_pair_profile_checks_distinct_serials_and_complementary_frequencies():
    profile = pair()
    assert profile.endpoint_a.serial != profile.endpoint_b.serial
    assert profile.endpoint_a.tx_frequency_hz == profile.endpoint_b.radio.frequency_hz
    assert profile.endpoint_b.tx_frequency_hz == profile.endpoint_a.radio.frequency_hz


def test_pair_profile_allows_dynamic_serial_selection():
    profile = unpinned_pair()
    assert profile.endpoint_a.serial is None
    assert profile.endpoint_b.serial is None


def test_pair_profile_rejects_same_serial_and_frequency_mismatch():
    a = endpoint("A", "same", 2460, 2450)
    b = endpoint("B", "same", 2450, 2460)
    with pytest.raises(ValueError, match="different"):
        TwoB210LinkProfile(a, b)

    bad_b = endpoint("B", "other", 2451, 2460)
    with pytest.raises(ValueError, match="endpoint A TX"):
        TwoB210LinkProfile(a, bad_b)


def test_pair_profile_rejects_channel_and_sample_rate_mismatch():
    a = endpoint("A", "a", 2460, 2450)
    b_radio = RadioConfig(
        frequency_hz=2450e6, sample_rate=2e6, channels=(0, 1),
        tx_frequency_hz=2460e6, tx_sample_rate=2e6,
    )
    with pytest.raises(ValueError, match="sample rate"):
        TwoB210LinkProfile(a, B210EndpointProfile("B", "b", b_radio))
    b_single = B210EndpointProfile(
        "B", "b", RadioConfig(2450e6, sample_rate=1e6, channels=(0,),
                              tx_frequency_hz=2460e6, tx_sample_rate=1e6)
    )
    with pytest.raises(ValueError, match="channel mapping"):
        TwoB210LinkProfile(a, b_single)


def test_open_local_binds_only_selected_device_and_does_not_start_streams():
    service, backends, sessions = make_service()
    state = service.open_local("serial-a")
    assert state.connected
    assert state.local_label == "Endpoint A"
    assert state.local_serial == "serial-a"
    assert state.peer_serial == "serial-b"
    assert state.active_direction is None
    assert sessions[0].config.serial == "serial-a"
    assert sessions[0].config.channels == (0, 1)
    assert sessions[0].active is None
    service.close()
    assert sessions[0].closed and backends[0].closed


def test_dynamic_device_discovery_selects_any_serial_for_requested_endpoint():
    service, _, sessions = make_service(
        discovered=["type=b200,serial=detected-device-123"],
        profile=unpinned_pair(),
    )
    state = service.open_local(endpoint="B")
    assert state.local_label == "Endpoint B"
    assert state.local_serial == "detected-device-123"
    assert state.peer_serial is None
    assert sessions[0].config.serial == "detected-device-123"
    service.close()


def test_multiple_dynamic_devices_require_explicit_local_serial():
    service, _, _ = make_service(
        discovered=[
            "type=b200,serial=first-device",
            "type=b200,serial=second-device",
        ],
        profile=unpinned_pair(),
    )
    with pytest.raises(ValueError, match="multiple USRPs"):
        service.open_local(endpoint="A")


def test_local_serial_must_be_discovered_and_endpoint_must_match():
    service, _, sessions = make_service()
    with pytest.raises(ValueError, match="not match"):
        service.open_local("serial-b", endpoint="A")
    missing_service, _, _ = make_service(discovered=["type=b200,serial=serial-b"])
    with pytest.raises(LookupError, match="was not discovered"):
        missing_service.open_local("serial-a")
    assert sessions == []


def test_bidirectional_tdd_stream_lifecycle_and_readback():
    service, _, sessions = make_service()
    service.open_local("serial-b")
    assert service.readback()["rx"][0]["frequency_hz"] == 2460e6

    service.start_tx()
    assert service.snapshot.active_direction == "tx"
    with pytest.raises(RuntimeError, match="already"):
        service.start_rx()
    block = np.ones((2, 8), dtype=np.complex64)
    assert service.send(block) == 8
    service.stop_tx()
    assert service.snapshot.active_direction is None

    service.start_rx()
    received = service.receive(4)
    np.testing.assert_array_equal(received, np.ones((2, 4), dtype=np.complex64))
    service.stop_rx()
    assert service.snapshot.active_direction is None
    service.close()


def test_send_receive_require_matching_active_direction_and_close_is_idempotent():
    service, _, sessions = make_service()
    service.open_local("serial-a")
    with pytest.raises(RuntimeError, match="TX stream"):
        service.send(np.ones((2, 2), dtype=np.complex64))
    with pytest.raises(RuntimeError, match="RX stream"):
        service.receive(2)
    session = sessions[0]
    service.close()
    service.close()
    assert session.closed
    assert not service.snapshot.connected


def test_failed_open_does_not_publish_connected_endpoint():
    class FailedSession(FakeSession):
        def open(self):
            raise RuntimeError("UHD device busy")

    def factory(backend, config):
        return FailedSession(backend, config)

    service = TwoB210LinkService(
        pair(),
        discover_fn=lambda: ["type=b200,serial=serial-a"],
        backend_factory=FakeBackend,
        session_factory=factory,
    )
    with pytest.raises(RuntimeError, match="busy"):
        service.open_local("serial-a")
    assert not service.snapshot.connected
