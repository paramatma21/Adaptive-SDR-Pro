"""Desktop application service adapters."""
from .ai import AIControllerService
from .audio import AudioCommunicationService, AudioCommunicationSnapshot
from .modulation import (
    ModulationConfig,
    ModulationConfigService,
    SUPPORTED_MODULATIONS,
)
from .radio import RadioConnectionService, RadioConnectionSnapshot
from .video import VideoCommunicationService, VideoCommunicationSnapshot
from .spectrum import SpectrumDashboardService
from .channel_quality import ChannelQualityDashboardService, ChannelQualityDashboardSnapshot, ChannelQualitySample
from .transfer import (
    CompletedTransfer,
    FileDataTransferService,
    FileDataTransferSnapshot,
    TransferBatch,
)

__all__ = [
    "AIControllerService",
    "AudioCommunicationService",
    "AudioCommunicationSnapshot",
    "ModulationConfig",
    "ModulationConfigService",
    "RadioConnectionService",
    "RadioConnectionSnapshot",
    "SUPPORTED_MODULATIONS",
    "SpectrumDashboardService",
    "ChannelQualityDashboardService",
    "ChannelQualityDashboardSnapshot",
    "ChannelQualitySample",
    "VideoCommunicationService",
    "VideoCommunicationSnapshot",
    "CompletedTransfer",
    "FileDataTransferService",
    "FileDataTransferSnapshot",
    "TransferBatch",
]
