import numpy as np
import pytest

from adaptive_sdr.hardware import RadioConfig, RadioSession, UhdBurstTransport, UhdTddRadioEndpoint
from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.connection import ConnectionRole
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.tdd import TddPlan, TddScheduledPort
from adaptive_sdr.security import SecureChannel, SecureTddScheduledPort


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
    assert result.iq.shape == (result.result.accepted[0].phy.header.payload_length,) if result.result.accepted else result.iq.ndim == 1
    session.close()


def test_external_timebase_setup_requires_reference_lock_before_pps_reset():
    class ReferenceBackend:
        def __init__(self, locked):
            self.locked = locked
            self.configured = False
            self.reset = False

        def configure_external_timebase(self):
            self.configured = True

        def wait_for_external_reference(self, timeout):
            return self.locked

        def set_time_next_pps(self, seconds):
            self.reset = True

    config = RadioConfig(
        frequency_hz=915e6, sample_rate=4e6, gain_db=0,
        channels=(0,), serial="TEST-DEVICE",
    )
    unlocked = ReferenceBackend(False)
    with pytest.raises(RuntimeError, match="not locked"):
        UhdTddRadioEndpoint.prepare_external_timebase(RadioSession(unlocked, config))
    assert unlocked.configured
    assert not unlocked.reset

    locked = ReferenceBackend(True)
    UhdTddRadioEndpoint.prepare_external_timebase(RadioSession(locked, config))
    assert locked.configured and locked.reset


def test_uhd_tdd_endpoint_uses_ai_prepared_burst_and_preserves_decision():
    from types import SimpleNamespace

    backend = FakeTimedBackend()
    session = _radio_session(backend).open()
    port = TddScheduledPort(TddPlan(), ConnectionRole.INITIATOR, 11, 22)
    endpoint = UhdTddRadioEndpoint(
        port, session, UhdBurstTransport(session), noise_variance=1e-3
    )
    calls = []

    class FakeAIController:
        def prepare(self, packet, phy_sequence, now_ns, *, retry=False):
            calls.append((packet, phy_sequence, now_ns, retry))
            burst = port.prepare(packet, phy_sequence, "BPSK", "repetition", now_ns)
            return SimpleNamespace(
                burst=burst, modulation="BPSK", coding="repetition",
                reason="feedback_gated_decision",
            )

    result = endpoint.send_ai_packet(
        FakeAIController(), _packet(), phy_sequence=4, retry=False
    )

    assert calls == [(_packet(), 4, 0, False)]
    assert result.adaptive_result.reason == "feedback_gated_decision"
    assert result.transport_report["hardware_timed"] is True
    session.close()


def test_secure_ai_packet_uses_encrypted_mac_codec_before_timed_uhd_tx():
    from types import SimpleNamespace

    backend = FakeTimedBackend()
    session = _radio_session(backend).open()
    secure_port = SecureTddScheduledPort(
        TddPlan(), ConnectionRole.INITIATOR, 11, 22,
        secure_channel=SecureChannel(b"S" * 32, b"R" * 32, b"secure-ai-tdd-session"),
    )
    endpoint = UhdTddRadioEndpoint(
        secure_port, session, UhdBurstTransport(session), noise_variance=1e-3
    )

    class FakeAIController:
        def prepare(self, packet, phy_sequence, now_ns, *, retry=False):
            burst = secure_port.prepare(
                packet, phy_sequence, "BPSK", "repetition", now_ns
            )
            return SimpleNamespace(
                burst=burst, modulation="BPSK", coding="repetition",
                reason="secure_ai_feedback_gated",
            )

    wire = secure_port.port.codec.encode(_packet())
    assert b"timed UHD TDD endpoint test" not in wire
    result = endpoint.send_ai_packet(
        FakeAIController(), _packet(), phy_sequence=5
    )
    assert result.adaptive_result.reason == "secure_ai_feedback_gated"
    assert result.transport_report["hardware_timed"] is True
    session.close()

def test_uhd_endpoint_sends_exact_prepared_queue_burst_without_reserving_again():
    from types import SimpleNamespace
    from adaptive_sdr.mac.tdd import TddConfig

    backend = FakeTimedBackend()
    session = _radio_session(backend).open()
    plan = TddPlan(TddConfig(epoch_ns=3_000_000))
    port = TddScheduledPort(plan, ConnectionRole.INITIATOR, 11, 22)
    endpoint = UhdTddRadioEndpoint(
        port, session, UhdBurstTransport(session), noise_variance=1e-3
    )
    prepared_burst = port.prepare(
        _packet(), 7, "BPSK", "repetition", 0
    )
    adaptive = SimpleNamespace(burst=prepared_burst, reason="queue_lease")
    reservations_before = port.scheduler.snapshot(0).reservations

    result = endpoint.send_prepared_packet(adaptive)

    assert result.burst is prepared_burst
    assert result.adaptive_result is adaptive
    assert port.scheduler.snapshot(0).reservations == reservations_before
    assert backend.timed_tx[0][0] == 0.003
    session.close()

