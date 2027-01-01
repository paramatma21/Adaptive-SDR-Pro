"""Desktop-facing cognitive-radio scan, decision, and retune orchestration."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

from adaptive_sdr.spectrum.decision_service import CognitiveDecisionService
from adaptive_sdr.spectrum.scanning import SpectrumScanService


@dataclass(frozen=True, slots=True)
class CognitiveRadioSnapshot:
    scan: object
    decision: object
    retuned_frequency_hz: float | None


class CognitiveRadioService:
    """Run a full scan, require live decision inputs, then safely request retune.

    The retune callback is supplied by the radio/session owner. No retune is
    attempted if observations or genuine receiver feedback are unavailable,
    or if the decision selects a frequency outside the scanner allow-list.
    """

    def __init__(
        self,
        scanner: SpectrumScanService,
        decision_service: CognitiveDecisionService,
        *,
        retune: Callable[[float], object],
        operation_guard: Callable | None = None,
    ) -> None:
        if not isinstance(scanner, SpectrumScanService):
            raise ValueError("scanner must be a SpectrumScanService")
        if not isinstance(decision_service, CognitiveDecisionService):
            raise ValueError("decision_service must be a CognitiveDecisionService")
        if decision_service.scanner is not scanner:
            raise ValueError("decision service must use the same scanner")
        if not callable(retune):
            raise ValueError("retune callback is required")
        if operation_guard is not None and not callable(operation_guard):
            raise ValueError("operation_guard must return a context manager")
        self.scanner = scanner
        self.decision_service = decision_service
        self._retune = retune
        self._operation_guard = operation_guard
        self._last_snapshot: CognitiveRadioSnapshot | None = None

    def scan_decide_and_switch(self) -> CognitiveRadioSnapshot:
        guard = self._operation_guard() if self._operation_guard is not None else nullcontext()
        with guard:
            scan = self.scanner.scan_once()
            self.scanner.select_channel()
            scan = self.scanner.snapshot()
            decision = self.decision_service.decide()
            if decision is None:
                result = CognitiveRadioSnapshot(scan, None, None)
                self._last_snapshot = result
                return result
            selected = decision.decision.selected_frequency_hz
            if selected is None:
                result = CognitiveRadioSnapshot(scan, decision, None)
                self._last_snapshot = result
                return result
            if selected not in self.scanner.frequencies_hz:
                raise RuntimeError("cognitive decision selected a frequency outside the scan allow-list")
            self._retune(selected)
            result = CognitiveRadioSnapshot(scan, decision, selected)
            self._last_snapshot = result
            return result

    @property
    def snapshot(self) -> CognitiveRadioSnapshot | None:
        return self._last_snapshot

    def close(self) -> None:
        """Release the service's retained snapshot; providers own radio cleanup."""
        self._last_snapshot = None
