"""Desktop radio connection and configuration service.

Opening a radio configures the selected UHD device but does not start TX or RX.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from threading import RLock
from typing import Callable

from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.uhd_backend import UHDBackend

from .devices import DiscoveredDevice


@dataclass(frozen=True, slots=True)
class RadioConnectionSnapshot:
    connected: bool
    serial: str | None
    config: RadioConfig | None


class RadioConnectionService:
    """Own one configured RadioSession for a selected discovered device."""

    def __init__(
        self,
        backend_factory: Callable[[], object] | None = None,
        session_factory: Callable[[object, RadioConfig], RadioSession] | None = None,
    ) -> None:
        self._backend_factory = backend_factory or (lambda: UHDBackend(allow_tx=False))
        self._session_factory = session_factory or (
            lambda backend, config: RadioSession(backend, config)
        )
        self._session: RadioSession | None = None
        self._lock = RLock()

    @property
    def snapshot(self) -> RadioConnectionSnapshot:
        with self._lock:
            if self._session is None:
                return RadioConnectionSnapshot(False, None, None)
            return RadioConnectionSnapshot(
                True, self._session.config.serial, self._session.config
            )

    def connect(
        self, device: DiscoveredDevice, config: RadioConfig
    ) -> RadioConnectionSnapshot:
        """Open and configure the chosen device; never starts a stream."""
        if not isinstance(device, DiscoveredDevice):
            raise TypeError("device must be a DiscoveredDevice")
        if not isinstance(config, RadioConfig):
            raise TypeError("config must be a RadioConfig")
        if config.serial not in (None, device.serial):
            raise ValueError("radio configuration serial does not match selected device")

        selected_config = replace(config, serial=device.serial)
        with self._lock:
            if self._session is not None:
                raise RuntimeError("a radio session is already connected")
            backend = self._backend_factory()
            session = self._session_factory(backend, selected_config)
            session.open()
            self._session = session
            return self.snapshot

    def disconnect(self) -> RadioConnectionSnapshot:
        """Stop and close the owned radio session; safe to call repeatedly."""
        with self._lock:
            session = self._session
            self._session = None
            if session is not None:
                session.close()
            return RadioConnectionSnapshot(False, None, None)

    def close(self) -> None:
        self.disconnect()
