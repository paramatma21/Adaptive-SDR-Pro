"""Typed composition bundle for the unified desktop communication runtime."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True, slots=True)
class DesktopRuntimeBundle:
    """Collect the live adapters that the unified GUI owns and services.

    Radio/PHY, AI, media and transfer objects are constructed by the runtime
    owner. This bundle performs the final composition without opening devices
    or inventing absent hardware/media sources.
    """

    radio_service: object | None = None
    ai_runtime: object | None = None
    ai_feedback_provider: Callable | None = None
    audio_service: object | None = None
    video_service: object | None = None
    transfer_service: object | None = None
    submit_transfer_packets: Callable | None = None
    cognitive_radio_service: object | None = None
    mac_service: object | None = None

    @staticmethod
    def create_uhd_mac_service(
        radio_service,
        *,
        local_address: int,
        peer_address: int,
        role: str,
        noise_variance: float = 1e-3,
        timeout_s: float = 20.0,
        use_external_timebase: bool = False,
    ):
        """Open a peer MAC runtime on an already connected UHD radio session.

        Both peers must use the same TDD plan and have a physically shared
        10 MHz/PPS reference. Set use_external_timebase=True only after that
        reference is connected to both radios. This method never chooses a
        USRP serial; the RadioConnectionService's selected device is reused.
        """
        from pathlib import Path

        from adaptive_sdr.desktop.services.mac import MacCommunicationService
        from adaptive_sdr.hardware.burst_transport import UhdBurstTransport
        from adaptive_sdr.hardware.tdd_endpoint import UhdTddRadioEndpoint
        from adaptive_sdr.intelligence.compact_acm import CompactModel
        from adaptive_sdr.mac.architecture import MacLimits
        from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
        from adaptive_sdr.mac.runtime import UhdMacRuntime
        from adaptive_sdr.mac.tdd import TddConfig, TddPlan, TddScheduledPort

        session = getattr(radio_service, "session", None)
        if session is None or not getattr(session, "is_open", False):
            raise RuntimeError("connect a UHD device before establishing the MAC peer")
        role_value = ConnectionRole(role)
        if type(local_address) is not int or type(peer_address) is not int:
            raise ValueError("local and peer MAC addresses must be integers")
        limits = MacLimits(max_pdu_bytes=1024)
        connection = ConnectionEndpoint(
            local_address, peer_address, role_value, limits
        )
        plan = TddPlan(TddConfig(
            initiator_slot_ns=10_000_000,
            responder_slot_ns=10_000_000,
            guard_ns=500_000,
            epoch_ns=0,
        ))
        port = TddScheduledPort(
            plan, role_value, local_address, peer_address, limits,
            sample_rate_hz=float(session.config.sample_rate),
        )
        endpoint = UhdTddRadioEndpoint(
            port, session, UhdBurstTransport(session),
            noise_variance=noise_variance,
        )
        if not use_external_timebase:
            raise RuntimeError(
                "two-radio TDD requires a shared external 10 MHz/PPS reference; "
                "connect it to both devices and enable external timebase setup"
            )
        UhdTddRadioEndpoint.prepare_external_timebase(session)
        model_path = (
            Path(__file__).resolve().parents[3]
            / "configs" / "phase9_compact_acm_model.json"
        )
        model = CompactModel.load(model_path)
        runtime = UhdMacRuntime.establish(
            connection, endpoint, model, timeout_s=timeout_s
        )
        return MacCommunicationService(runtime)

    def build_services(self):
        """Create the single DesktopServices composition consumed by the GUI."""
        from adaptive_sdr.desktop.application import DesktopServices

        if self.ai_feedback_provider is not None and not callable(self.ai_feedback_provider):
            raise ValueError("ai_feedback_provider must be callable")
        if self.submit_transfer_packets is not None and not callable(self.submit_transfer_packets):
            raise ValueError("submit_transfer_packets must be callable")
        transfer_service = self.transfer_service
        if transfer_service is None and self.mac_service is not None:
            from adaptive_sdr.desktop.services.mac_transfer import MacFileDataTransferService
            transfer_service = MacFileDataTransferService(self.mac_service)
        return DesktopServices.create(
            radio_service=self.radio_service,
            ai_runtime=self.ai_runtime,
            ai_feedback_provider=self.ai_feedback_provider,
            audio=self.audio_service,
            video=self.video_service,
            transfer=transfer_service,
            submit_transfer_packets=self.submit_transfer_packets,
            cognitive_radio=self.cognitive_radio_service,
            mac=self.mac_service,
        )
