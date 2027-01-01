"""Hardware-time TDD endpoint using UHD timed TX and RX commands.

Both radios must share an externally synchronized 10 MHz/PPS reference and
their USRP time registers must be reset on the same PPS edge. This class does
not silently synchronize devices or assume host clocks are aligned.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace

from adaptive_sdr.hardware.burst_transport import UhdBurstTransport
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.mac.connection import ConnectionRole
from adaptive_sdr.mac.tdd import TddScheduledPort, sample_airtime_ns


@dataclass(frozen=True, slots=True)
class UhdTddTransmission:
    burst: object
    transport_report: dict
    adaptive_result: object | None = None


@dataclass(frozen=True, slots=True)
class UhdTddReception:
    result: object
    transport_report: dict
    iq: object | None = None


class UhdTddRadioEndpoint:
    """Bridge TddScheduledPort to an open UHD RadioSession with timed metadata."""

    def __init__(
        self,
        port: TddScheduledPort,
        session: RadioSession,
        transport: UhdBurstTransport,
        *,
        noise_variance: float,
        minimum_lead_ns: int = 2_000_000,
    ) -> None:
        if not isinstance(port, TddScheduledPort):
            raise ValueError("port must be a TddScheduledPort")
        if not isinstance(session, RadioSession):
            raise ValueError("session must be a RadioSession")
        if not isinstance(transport, UhdBurstTransport) or transport.session is not session:
            raise ValueError("transport must use the same RadioSession")
        if len(session.config.channels) != 1:
            raise ValueError("the reference TDD PHY currently supports one RF channel")
        backend = session.backend
        if getattr(backend, "allow_tx", True) is False:
            raise PermissionError("UHD backend must be explicitly configured with allow_tx=True")
        for method in ("get_time_now_ns", "send_at", "receive_at"):
            if not callable(getattr(backend, method, None)):
                raise NotImplementedError(f"radio backend does not support {method}")
        if not math.isfinite(noise_variance) or noise_variance <= 0:
            raise ValueError("noise_variance must be positive and finite")
        if type(minimum_lead_ns) is not int or minimum_lead_ns < 1:
            raise ValueError("minimum_lead_ns must be positive")
        if not math.isclose(float(session.config.sample_rate), port.sample_rate_hz, rel_tol=1e-9):
            raise ValueError("radio RX sample rate must match the TDD PHY")
        if not math.isclose(float(session.config.tx_settings().sample_rate), port.sample_rate_hz, rel_tol=1e-9):
            raise ValueError("radio TX sample rate must match the TDD PHY")
        self.port = port
        self.session = session
        self.transport = transport
        self.noise_variance = float(noise_variance)
        self.minimum_lead_ns = minimum_lead_ns

    @staticmethod
    def prepare_external_timebase(session: RadioSession) -> None:
        """Select external 10 MHz/PPS and schedule time zero at the next PPS.

        Call on both radios before the same PPS edge. Physical reference cables
        and reference-lock verification are the operator's responsibility.
        """
        backend = session.backend
        configure = getattr(backend, "configure_external_timebase", None)
        wait_lock = getattr(backend, "wait_for_external_reference", None)
        reset = getattr(backend, "set_time_next_pps", None)
        if not callable(configure) or not callable(wait_lock) or not callable(reset):
            raise NotImplementedError("backend does not support external 10 MHz/PPS timebase setup")
        configure()
        if not wait_lock(timeout=5.0):
            raise RuntimeError("external 10 MHz reference is not locked; timed TDD is disabled")
        reset(0.0)

    def send_packet(self, packet, *, phy_sequence: int, modulation: str, coding: str) -> UhdTddTransmission:
        """Prepare the packet in the local TDD slot and issue a timed UHD burst."""
        now_ns = self.session.hardware_time_ns()
        burst = self.port.prepare(packet, phy_sequence, modulation, coding, now_ns)
        report = self.transport.send_burst_at(
            burst.iq,
            burst.reservation,
            device_time_s=burst.reservation.start_ns / 1_000_000_000,
        )
        return UhdTddTransmission(burst, report)

    def send_ai_packet(self, ai_controller, packet, *, phy_sequence: int,
                       retry: bool = False) -> UhdTddTransmission:
        """Run feedback-gated AI selection, then transmit its prepared TDD burst."""
        if type(phy_sequence) is not int or phy_sequence < 0:
            raise ValueError("phy_sequence must be a non-negative integer")
        if type(retry) is not bool:
            raise ValueError("retry must be boolean")
        prepare = getattr(ai_controller, "prepare", None)
        if not callable(prepare):
            raise ValueError("AI controller must expose prepare(packet, sequence, now_ns)")
        now_ns = self.session.hardware_time_ns()
        adaptive = prepare(packet, phy_sequence, now_ns, retry=retry)
        burst = getattr(adaptive, "burst", None)
        if burst is None or not hasattr(burst, "reservation") or not hasattr(burst, "iq"):
            raise RuntimeError("AI controller returned an invalid prepared TDD burst")
        report = self.transport.send_burst_at(
            burst.iq,
            burst.reservation,
            device_time_s=burst.reservation.start_ns / 1_000_000_000,
        )
        return UhdTddTransmission(burst, report, adaptive)

    def send_prepared_packet(self, adaptive) -> UhdTddTransmission:
        """Transmit the exact burst already leased and prepared by the MAC queue.

        This avoids preparing/reserving the same packet twice, which would
        otherwise advance the TDD scheduler and send a burst different from
        the queue's active lease.
        """
        burst = getattr(adaptive, "burst", None)
        if burst is None or not hasattr(burst, "reservation") or not hasattr(burst, "iq"):
            raise ValueError("expected a prepared adaptive TDD burst")
        now_ns = self.session.hardware_time_ns()
        if burst.reservation.start_ns < now_ns + self.minimum_lead_ns:
            raise RuntimeError("prepared TDD reservation no longer has sufficient UHD lead time")
        report = self.transport.send_burst_at(
            burst.iq,
            burst.reservation,
            device_time_s=burst.reservation.start_ns / 1_000_000_000,
        )
        return UhdTddTransmission(burst, report, adaptive)

    def receive_peer_slot(self, *, timeout: float = 0.1) -> UhdTddReception:
        """Schedule a full peer TX-slot capture and pass IQ through the MAC/PHY."""
        now_ns = self.session.hardware_time_ns()
        peer_role = (
            ConnectionRole.RESPONDER
            if self.port.scheduler.role == ConnectionRole.INITIATOR
            else ConnectionRole.INITIATOR
        )
        earliest_ns = now_ns + self.minimum_lead_ns
        slot = self.port.scheduler.plan.next_tx_slot(peer_role, earliest_ns)
        if slot.start_ns < earliest_ns:
            slot = self.port.scheduler.plan.next_tx_slot(peer_role, slot.end_ns)
        duration_ns = slot.end_ns - slot.start_ns
        count = int(duration_ns * self.port.sample_rate_hz // 1_000_000_000)
        if count <= 0:
            raise RuntimeError("peer TDD slot is too short for one IQ sample")
        reservation = SimpleNamespace(
            start_ns=slot.start_ns,
            end_ns=slot.end_ns,
            sample_count=count,
            sample_rate_hz=self.port.sample_rate_hz,
        )
        iq, report = self.transport.receive_burst_at(
            reservation,
            device_time_s=slot.start_ns / 1_000_000_000,
            timeout=timeout,
        )
        received_end_ns = slot.start_ns + sample_airtime_ns(count, self.port.sample_rate_hz)
        result = self.port.receive(
            iq[0], self.noise_variance, slot.start_ns, received_end_ns
        )
        return UhdTddReception(result, report, iq[0])
