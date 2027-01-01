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
