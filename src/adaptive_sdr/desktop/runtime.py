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
    voice_service: object | None = None
    video_transport: object | None = None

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
        identity=None,
        trust_store=None,
        require_secure: bool = False,
        expected_peer_device_id: str | None = None,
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
        limits = MacLimits(max_sdu_bytes=4 * 1024 * 1024, max_pdu_bytes=1024)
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
            connection, endpoint, model, timeout_s=timeout_s,
            identity=identity, trust_store=trust_store,
            require_secure=require_secure,
            expected_peer_device_id=expected_peer_device_id,
        )
        return MacCommunicationService(runtime)

    @staticmethod
    def create_screen_video_service(mac_service, *, region, video_config=None):
        """Create explicit user-region screen sharing over H.264 and MAC.

        Screen capture starts only when the returned VideoCommunicationService
        is explicitly started. The region is mandatory; this factory never
        captures the full desktop by default.
        """
        from adaptive_sdr.multimedia.architecture import VideoConfig
        from adaptive_sdr.multimedia.h264_codec import H264Encoder, H264Options
        from adaptive_sdr.multimedia.video_playback import (
            LatestFrameVideoSink, VideoPlaybackWorker,
        )
        from adaptive_sdr.multimedia.video_receive import VideoReceivePipeline
        from adaptive_sdr.multimedia.video_sources import ScreenVideoSource

        session = mac_service.runtime.radio_endpoint.session
        config = VideoConfig() if video_config is None else video_config
        if not isinstance(config, VideoConfig):
            raise ValueError("expected VideoConfig")
        options = H264Options()
        source = ScreenVideoSource(region, config, clock=session.hardware_time_ns)
        encoder = H264Encoder(config, options)
        pipeline = VideoReceivePipeline(
            bytes.fromhex(mac_service.runtime.node.connection.session.session_id),
            config, options=options,
        )
        sink = LatestFrameVideoSink()
        playback = VideoPlaybackWorker(
            pipeline, sink, clock=session.hardware_time_ns
        )
        transport = DesktopRuntimeBundle.create_video_transport(
            mac_service, playback_worker=playback
        )
        from adaptive_sdr.desktop.services.video import VideoCommunicationService
        service = VideoCommunicationService(
            source, encoder, transport.transmit_access_unit, playback
        )
        return service, transport, sink

    @staticmethod
    def create_video_service(
        mac_service,
        *,
        source,
        encoder,
        playback_worker,
        max_sdu_bytes: int = 4096,
        max_chunks_per_frame: int = 128,
    ):
        """Compose capture/encode/playback with the live H.264 MAC transport."""
        from adaptive_sdr.desktop.services.mac_video import MacVideoTransport
        from adaptive_sdr.desktop.services.video import VideoCommunicationService

        request_keyframe = getattr(encoder, "request_keyframe", None)
        transport = MacVideoTransport(
            mac_service,
            playback_worker=playback_worker,
            max_sdu_bytes=max_sdu_bytes,
            max_chunks_per_frame=max_chunks_per_frame,
            on_keyframe_request=(
                (lambda _request: request_keyframe())
                if callable(request_keyframe) else None
            ),
        )
        service = VideoCommunicationService(
            source, encoder, transport.transmit_access_unit, playback_worker
        )
        return service, transport

    @staticmethod
    def create_video_transport(
        mac_service,
        *,
        playback_worker=None,
        max_sdu_bytes: int = 4096,
        max_chunks_per_frame: int = 128,
    ):
        """Create the H.264 access-unit bridge over the shared MAC queue."""
        from adaptive_sdr.desktop.services.mac_video import MacVideoTransport

        return MacVideoTransport(
            mac_service,
            playback_worker=playback_worker,
            max_sdu_bytes=max_sdu_bytes,
            max_chunks_per_frame=max_chunks_per_frame,
        )

    @staticmethod
    def create_voice_service(
        mac_service,
        *,
        audio_config=None,
        input_device=None,
        output_device=None,
    ):
        """Create PTT/Opus/jitter voice adapters on an established MAC session."""
        from adaptive_sdr.desktop.services.voice import MacVoiceService

        return MacVoiceService(
            mac_service,
            audio_config=audio_config,
            input_device=input_device,
            output_device=output_device,
        )

    @staticmethod
    def create_cognitive_radio_service(
        radio_service,
        mac_service,
        *,
        frequencies_hz,
        noise_power: float,
        observations_provider,
        receiver_feedback_provider,
        protection_policy,
        requests,
        current_power_dbm: float,
        transmission_limits,
    ):
        """Bind spectrum scanning and safe retune to the active MAC/radio owner.

        The frequency allow-list, calibrated noise power, primary-user
        observations, and receiver-derived BER/PER provider are mandatory
        inputs. Missing/stale measurements fail closed; this factory does not
        invent channel availability or receiver feedback.
        """
        from adaptive_sdr.desktop.services.cognitive_radio import CognitiveRadioService
        from adaptive_sdr.spectrum.decision_service import CognitiveDecisionService
        from adaptive_sdr.spectrum.scanning import SpectrumScanService

        session = getattr(radio_service, "session", None)
        if session is None or not session.is_open:
            raise RuntimeError("connect a radio before creating cognitive-radio services")
        if mac_service is None or not callable(getattr(mac_service, "suspend_transport", None)):
            raise ValueError("a live MAC service is required to guard spectrum scans")
        scanner = SpectrumScanService(
            frequencies_hz,
            sample_rate_hz=float(session.config.sample_rate),
            noise_power=noise_power,
            capture=radio_service.capture_spectrum,
        )
        decision_service = CognitiveDecisionService(
            scanner,
            observations=observations_provider,
            receiver_feedback=receiver_feedback_provider,
            protection_policy=protection_policy,
            requests=requests,
            current_power_dbm=current_power_dbm,
            transmission_limits=transmission_limits,
        )
        return CognitiveRadioService(
            scanner,
            decision_service,
            retune=radio_service.retune,
            operation_guard=mac_service.suspend_transport,
        )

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
        audio_service = self.voice_service.audio_service if self.voice_service is not None else self.audio_service
        return DesktopServices.create(
            radio_service=self.radio_service,
            ai_runtime=self.ai_runtime,
            ai_feedback_provider=self.ai_feedback_provider,
            audio=audio_service,
            video=self.video_service,
            transfer=transfer_service,
            submit_transfer_packets=self.submit_transfer_packets,
            cognitive_radio=self.cognitive_radio_service,
            mac=self.mac_service,
            voice=self.voice_service,
            video_transport=self.video_transport,
        )
