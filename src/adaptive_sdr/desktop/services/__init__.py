"""Desktop application service adapters."""
from .ai import AIControllerService
from .audio import AudioCommunicationService, AudioCommunicationSnapshot
from .modulation import (
    ModulationConfig,
    ModulationConfigService,
    SUPPORTED_MODULATIONS,
)
from .radio import RadioConnectionService, RadioConnectionSnapshot

__all__ = [
    "AIControllerService",
    "AudioCommunicationService",
    "AudioCommunicationSnapshot",
    "ModulationConfig",
    "ModulationConfigService",
    "RadioConnectionService",
    "RadioConnectionSnapshot",
    "SUPPORTED_MODULATIONS",
]
