"""Desktop application service adapters."""
from .ai import AIControllerService
from .mac import MacCommunicationService, MacCommunicationSnapshot
from .mac_transfer import MacFileDataTransferService, MacTransferSubmission
from .voice import MacVoiceService, MacVoiceSnapshot
from .mac_video import MacVideoTransport, MacVideoSnapshot
from .cognitive_radio import CognitiveRadioService, CognitiveRadioSnapshot
from .audio import AudioCommunicationService, AudioCommunicationSnapshot
from .modulation import (
    ModulationConfig,
    ModulationConfigService,
    SUPPORTED_MODULATIONS,
)
from .radio import RadioConnectionService, RadioConnectionSnapshot
from .sessions import DesktopSessionService, DesktopSessionSnapshot, SessionState
from .video import VideoCommunicationService, VideoCommunicationSnapshot
from .spectrum import SpectrumDashboardService
from .channel_quality import ChannelQualityDashboardService, ChannelQualityDashboardSnapshot, ChannelQualitySample
from .packet_statistics import PacketStatisticsService, PacketStatisticsSnapshot
from .logging import (
    ApplicationLogRecord,
    ApplicationLoggingService,
    ApplicationLoggingSnapshot,
    LogLevel,
)
from .transfer import (
    CompletedTransfer,
    FileDataTransferService,
    FileDataTransferSnapshot,
    TransferBatch,
)

__all__ = [
    "AIControllerService",
    "MacCommunicationService",
    "MacCommunicationSnapshot",
    "MacFileDataTransferService",
    "MacTransferSubmission",
    "MacVoiceService",
    "MacVoiceSnapshot",
    "MacVideoTransport",
    "MacVideoSnapshot",
    "CognitiveRadioService",
    "CognitiveRadioSnapshot",
    "ApplicationLogRecord",
    "ApplicationLoggingService",
    "ApplicationLoggingSnapshot",
    "LogLevel",
    "AudioCommunicationService",
    "AudioCommunicationSnapshot",
    "ModulationConfig",
    "ModulationConfigService",
    "RadioConnectionService",
    "RadioConnectionSnapshot",
    "DesktopSessionService",
    "DesktopSessionSnapshot",
    "SessionState",
    "SUPPORTED_MODULATIONS",
    "SpectrumDashboardService",
    "ChannelQualityDashboardService",
    "ChannelQualityDashboardSnapshot",
    "ChannelQualitySample",
    "PacketStatisticsService",
    "PacketStatisticsSnapshot",
    "VideoCommunicationService",
    "VideoCommunicationSnapshot",
    "CompletedTransfer",
    "FileDataTransferService",
    "FileDataTransferSnapshot",
    "TransferBatch",
]
