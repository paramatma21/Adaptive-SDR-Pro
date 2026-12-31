"""Validated modulation configuration state for the desktop application."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Literal

ModulationName = Literal["BPSK", "QPSK", "16QAM"]
SelectionMode = Literal["manual", "feedback_adaptive"]
SUPPORTED_MODULATIONS: tuple[ModulationName, ...] = ("BPSK", "QPSK", "16QAM")


@dataclass(frozen=True, slots=True)
class ModulationConfig:
    modulation: ModulationName = "QPSK"
    selection_mode: SelectionMode = "manual"

    def __post_init__(self) -> None:
        if self.modulation not in SUPPORTED_MODULATIONS:
            raise ValueError(f"unsupported modulation: {self.modulation}")
        if self.selection_mode not in ("manual", "feedback_adaptive"):
            raise ValueError(f"unsupported selection mode: {self.selection_mode}")


class ModulationConfigService:
    """Thread-safe modulation preference store; does not bypass AI feedback."""

    def __init__(self, initial: ModulationConfig | None = None) -> None:
        self._config = initial or ModulationConfig()
        self._lock = RLock()

    @property
    def snapshot(self) -> ModulationConfig:
        with self._lock:
            return self._config

    def configure(
        self,
        *,
        modulation: str | None = None,
        selection_mode: str | None = None,
    ) -> ModulationConfig:
        with self._lock:
            candidate = ModulationConfig(
                modulation=modulation if modulation is not None else self._config.modulation,
                selection_mode=selection_mode if selection_mode is not None else self._config.selection_mode,
            )
            self._config = candidate
            return candidate

    def apply_ai_decision(self, modulation: str, *, receiver_feedback_accepted: bool) -> ModulationConfig:
        """Apply AI selection only in adaptive mode and with accepted receiver feedback."""
        with self._lock:
            if self._config.selection_mode != "feedback_adaptive":
                raise RuntimeError("AI modulation selection is not enabled")
            if receiver_feedback_accepted is not True:
                raise PermissionError("fresh accepted receiver feedback is required")
            candidate = ModulationConfig(modulation=modulation, selection_mode="feedback_adaptive")
            self._config = candidate
            return candidate
