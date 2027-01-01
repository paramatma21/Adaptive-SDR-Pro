"""Desktop radio connection and explicit TX/RX stream service."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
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
    """Own one configured RadioSession and expose explicit stream operations.

    TX capability is opt-in. Connecting configures the device but never starts
    a stream; callers must explicitly start TX or RX before streaming.
    """

    def __init__(
        self,
        backend_factory: Callable[[], object] | None = None,
        session_factory: Callable[[object, RadioConfig], RadioSession] | None = None,
        *,
        allow_tx: bool = False,
    ) -> None:
        if type(allow_tx) is not bool:
            raise ValueError("allow_tx must be boolean")
        self.allow_tx = allow_tx
        self._backend_factory = backend_factory or (lambda: UHDBackend(allow_tx=allow_tx))
        self._session_factory = session_factory or (
            lambda backend, config: RadioSession(backend, config)
        )
        self._session: RadioSession | None = None
        self._tx_active = False
        self._rx_active = False
        self._lock = RLock()

    @property
    def session(self) -> RadioSession | None:
        """Read-only handle to the selected open session for MAC composition."""
        with self._lock:
            return self._session

    @property
    def snapshot(self) -> RadioConnectionSnapshot:
        with self._lock:
            if self._session is None:
                return RadioConnectionSnapshot(False, None, None)
            return RadioConnectionSnapshot(
                True, self._session.config.serial, self._session.config
            )

    @property
    def stream_active(self) -> bool:
        """Whether the desktop's standalone continuous TX/RX stream is active."""
        with self._lock:
            return self._tx_active or self._rx_active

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
            session = self._session_factory(self._backend_factory(), selected_config)
            session.open()
            self._session = session
            self._tx_active = self._rx_active = False
            return self.snapshot

    def _require_session(self) -> RadioSession:
        if self._session is None:
            raise RuntimeError("radio is not connected")
        return self._session

    def retune(self, frequency_hz: float, *, tx_frequency_hz: float | None = None) -> float:
        """Retune the connected radio only while no continuous stream is active."""
        if (isinstance(frequency_hz, bool)
                or not isinstance(frequency_hz, (int, float))
                or not math.isfinite(frequency_hz) or frequency_hz <= 0):
            raise ValueError("frequency_hz must be positive and finite")
        with self._lock:
            session = self._require_session()
            if self._tx_active or self._rx_active:
                raise RuntimeError("stop the active radio stream before retuning")
            retune = getattr(session.backend, "retune", None)
            if not callable(retune):
                raise NotImplementedError("radio backend does not support safe retuning")
            if tx_frequency_hz is not None and (
                isinstance(tx_frequency_hz, bool)
                or not isinstance(tx_frequency_hz, (int, float))
                or not math.isfinite(tx_frequency_hz) or tx_frequency_hz <= 0
            ):
                raise ValueError("tx_frequency_hz must be positive and finite")
            original_rx = session.config.frequency_hz
            original_tx = session.config.tx_settings().frequency_hz
            try:
                actual = float(
                    retune(float(frequency_hz))
                    if tx_frequency_hz is None else
                    retune(float(frequency_hz), tx_frequency_hz=float(tx_frequency_hz))
                )
            except Exception as primary_error:
                # A dual-channel tune can fail after the RX chain has already
                # moved. Restore both original frequencies before reporting
                # failure so the MAC never resumes on a half-switched radio.
                try:
                    restored_rx = float(
                        retune(original_rx)
                        if original_rx == original_tx else
                        retune(original_rx, tx_frequency_hz=original_tx)
                    )
                    session.config = replace(
                        session.config,
                        frequency_hz=restored_rx,
                        tx_frequency_hz=restored_rx if original_rx == original_tx else original_tx,
                    )
                except Exception as rollback_error:
                    raise RuntimeError(
                        "radio retune failed and restoring the original RX/TX frequencies also failed: "
                        f"{type(primary_error).__name__}: {primary_error}; "
                        f"rollback: {type(rollback_error).__name__}: {rollback_error}"
                    ) from primary_error
                raise
            selected_tx = actual if tx_frequency_hz is None else float(tx_frequency_hz)
            session.config = replace(
                session.config, frequency_hz=actual, tx_frequency_hz=selected_tx
            )
            return actual

    def capture_spectrum(
        self, frequency_hz: float, *, sample_count: int = 4096,
        timeout: float = 0.1,
    ):
        """Capture IQ at one scan frequency and restore the configured link channel."""
        if type(sample_count) is not int or sample_count < 256:
            raise ValueError("sample_count must be an integer >= 256")
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be positive and finite")
        with self._lock:
            session = self._require_session()
            if self._tx_active or self._rx_active:
                raise RuntimeError("stop the active communication stream before spectrum scanning")
            original_frequency = session.config.frequency_hz
            original_tx_frequency = session.config.tx_settings().frequency_hz
            samples = None
            primary_error = None
            try:
                self.retune(frequency_hz)
                session.start_rx()
                self._rx_active = True
                samples = session.receive(sample_count, timeout=float(timeout))[0].copy()
            except Exception as exc:
                primary_error = exc
            finally:
                if self._rx_active:
                    try:
                        session.stop_rx()
                    except Exception as exc:
                        primary_error = primary_error or exc
                    finally:
                        self._rx_active = False
                try:
                    if session.is_open and (
                        session.config.frequency_hz != original_frequency
                        or session.config.tx_settings().frequency_hz != original_tx_frequency
                    ):
                        if original_tx_frequency == original_frequency:
                            self.retune(original_frequency)
                        else:
                            self.retune(
                                original_frequency, tx_frequency_hz=original_tx_frequency
                            )
                except Exception as exc:
                    primary_error = RuntimeError(
                        f"spectrum capture failed to restore the link frequency: {exc}"
                    )
            if primary_error is not None:
                raise primary_error
            return samples

    def start_tx(self) -> None:
        with self._lock:
            session = self._require_session()
            if self._rx_active or self._tx_active:
                raise RuntimeError("radio stream already active")
            session.start_tx()
            self._tx_active = True

    def send(self, samples, *, timeout: float = 0.1) -> int:
        with self._lock:
            session = self._require_session()
            if not self._tx_active:
                raise RuntimeError("TX stream is not active")
            return session.send(samples, timeout=timeout)

    def stop_tx(self) -> None:
        with self._lock:
            if self._session is not None and self._tx_active:
                try:
                    self._session.stop_tx()
                finally:
                    self._tx_active = False

    def start_rx(self) -> None:
        with self._lock:
            session = self._require_session()
            if self._tx_active or self._rx_active:
                raise RuntimeError("radio stream already active")
            session.start_rx()
            self._rx_active = True

    def receive(self, count: int, *, timeout: float = 0.1):
        with self._lock:
            session = self._require_session()
            if not self._rx_active:
                raise RuntimeError("RX stream is not active")
            return session.receive(count, timeout=timeout)

    def stop_rx(self) -> None:
        with self._lock:
            if self._session is not None and self._rx_active:
                try:
                    self._session.stop_rx()
                finally:
                    self._rx_active = False

    def disconnect(self) -> RadioConnectionSnapshot:
        """Stop active streams and close the owned radio session."""
        with self._lock:
            session = self._session
            self._session = None
            self._tx_active = self._rx_active = False
            if session is not None:
                session.close()
            return RadioConnectionSnapshot(False, None, None)

    def close(self) -> None:
        self.disconnect()
