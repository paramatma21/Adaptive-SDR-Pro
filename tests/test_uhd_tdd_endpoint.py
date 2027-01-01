import numpy as np

from adaptive_sdr.hardware import RadioConfig, RadioSession, UhdBurstTransport, UhdTddRadioEndpoint
from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.connection import ConnectionRole
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.tdd import TddPlan, TddScheduledPort


class FakeTimedBackend:
    def __init__(self):
        self.config = None
        self.tx_active = False
        self.timed_tx = []
        self.timed_rx = []

    def open(self, config):
        self.config = config

    def close(self):
        self.config = None
        self.tx_active = False

    def get_time_now_ns(self):
        return 0

    def start_tx(self):
        self.tx_active = True

    def stop_tx(self):
        self.tx_active = False

    def send_at(self, samples, device_time_s, timeout):
        assert self.tx_active
        count = min(1024, samples.shape[1])
        self.timed_tx.append((device_time_s, count))
        return count

    def receive_at(self, count, device_time_s, timeout):
        self.timed_rx.append((device_time_s, count))
        return np.zeros((1, count), dtype=np.complex64)


def _radio_session(backend):
    return RadioSession(
        backend,
        RadioConfig(
            frequency_hz=915e6, sample_rate=4e6, gain_db=0,
            channels=(0,), serial="TEST-DEVICE",
        ),
    )


def _packet():
    return MacPacket(
        source=11, destination=22, packet_id=91, stream_id=1,
        kind=PacketKind.DATA, policy=DeliveryPolicy.RELIABLE,
        payload=b"timed UHD TDD endpoint test",
    )


def test_uhd_tdd_endpoint_submits_scheduled_mac_phy_burst_with_hardware_time():
    backend = FakeTimedBackend()
    session = _radio_session(backend).open()
    port = TddScheduledPort(TddPlan(), ConnectionRole.INITIATOR, 11, 22)
    transport = UhdBurstTransport(session)
    endpoint = UhdTddRadioEndpoint(
        port, session, transport, noise_variance=1e-3
    )

    result = endpoint.send_packet(
        _packet(), phy_sequence=1, modulation="BPSK", coding="repetition"
    )

    assert result.burst.reservation.start_ns == 0
    assert result.transport_report["hardware_timed"] is True
    assert backend.timed_tx
    assert backend.timed_tx[0][0] == 0.0
    assert not backend.tx_active
    session.close()


def test_uhd_tdd_endpoint_schedules_rx_in_a_future_peer_slot():
    backend = FakeTimedBackend()
    session = _radio_session(backend).open()
    port = TddScheduledPort(TddPlan(), ConnectionRole.RESPONDER, 22, 11)
    transport = UhdBurstTransport(session)
    endpoint = UhdTddRadioEndpoint(
        port, session, transport, noise_variance=1e-3, minimum_lead_ns=2_000_000
    )

    result = endpoint.receive_peer_slot()

    assert result.transport_report["hardware_timed"] is True
    assert backend.timed_rx[0][0] == 0.022
    assert result.result.slot.start_ns == 22_000_000
    session.close()
