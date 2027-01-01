"""Desktop communication-session lifecycle coordinator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from threading import RLock
from uuid import uuid4


class SessionState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    STOPPING = "stopping"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class DesktopSessionSnapshot:
    state: SessionState
    session_id: str | None
    device_serial: str | None
    active_stream: str | None
    connected: bool
    last_error: str | None


class DesktopSessionService:
    """Coordinate one radio connection, exclusive stream, and session resources.

    Radio configuration/open is delegated to RadioConnectionService. TX/RX
    remains explicit and mutually exclusive. Additional per-session resources
    can be registered after connection; they are closed in reverse registration
    order before the radio is disconnected. This coordinator does not start
    media, fabricate peer connectivity, or perform work on a GUI thread.
    """

    def __init__(self, radio_service):
        required = ("connect", "disconnect", "start_tx", "start_rx",
                    "stop_tx", "stop_rx")
        if radio_service is None or any(
            not callable(getattr(radio_service, name, None)) for name in required
        ):
            raise ValueError("radio_service must provide the RadioConnectionService contract")
        self._radio = radio_service
        self._state = SessionState.DISCONNECTED
        self._session_id = None
        self._device_serial = None
        self._active_stream = None
        self._last_error = None
        self._resources = []
        self._lock = RLock()

    @property
    def snapshot(self) -> DesktopSessionSnapshot:
        with self._lock:
            return DesktopSessionSnapshot(
                state=self._state,
                session_id=self._session_id,
                device_serial=self._device_serial,
                active_stream=self._active_stream,
                connected=self._state is SessionState.CONNECTED,
                last_error=self._last_error,
            )

    def connect(self, device, config) -> DesktopSessionSnapshot:
        """Open the selected radio and create a new logical session."""
        with self._lock:
            if self._state is not SessionState.DISCONNECTED:
                raise RuntimeError("disconnect or recover the current session before reconnecting")
            self._state = SessionState.CONNECTING
            self._last_error = None
            self._session_id = None
            self._device_serial = None
            self._active_stream = None
            self._resources.clear()
            try:
                radio_state = self._radio.connect(device, config)
                if not getattr(radio_state, "connected", False):
                    raise RuntimeError("radio service did not confirm connection")
                self._session_id = uuid4().hex
                self._device_serial = radio_state.serial
                self._state = SessionState.CONNECTED
                return self.snapshot
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                try:
                    self._radio.disconnect()
                except Exception as cleanup_exc:
                    self._last_error += (
                        f"; radio cleanup failed: {type(cleanup_exc).__name__}: {cleanup_exc}"
                    )
                self._state = SessionState.FAILED
                raise

    def _require_connected(self) -> None:
        if self._state is not SessionState.CONNECTED:
            raise RuntimeError("communication session is not connected")

    def start_tx(self) -> DesktopSessionSnapshot:
        with self._lock:
            self._require_connected()
            if self._active_stream is not None:
                raise RuntimeError("a session stream is already active")
            try:
                self._radio.start_tx()
                self._active_stream = "tx"
                return self.snapshot
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                raise

    def start_rx(self) -> DesktopSessionSnapshot:
        with self._lock:
            self._require_connected()
            if self._active_stream is not None:
                raise RuntimeError("a session stream is already active")
            try:
                self._radio.start_rx()
                self._active_stream = "rx"
                return self.snapshot
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                raise

    def stop_stream(self) -> DesktopSessionSnapshot:
        with self._lock:
            self._require_connected()
            if self._active_stream is None:
                return self.snapshot
            stream = self._active_stream
            try:
                getattr(self._radio, f"stop_{stream}")()
                self._active_stream = None
                return self.snapshot
            except Exception as exc:
                self._state = SessionState.FAILED
                self._last_error = f"{type(exc).__name__}: {exc}"
                raise

    def register_resource(self, resource) -> None:
        """Register an opened session-owned resource for disconnect cleanup."""
        close = getattr(resource, "close", None)
        if resource is None or not callable(close):
            raise ValueError("session resource must expose close()")
        with self._lock:
            self._require_connected()
            if any(existing is resource for existing in self._resources):
                raise ValueError("session resource is already registered")
            self._resources.append(resource)

    def _close_registered_resources(self):
        """Close registered resources in reverse dependency order.

        Call while holding the session lock. Adapters are registered after
        the MAC they depend on, so they are released before the packet pump.
        """
        errors = []
        for resource in reversed(self._resources):
            try:
                resource.close()
            except Exception as exc:
                errors.append(exc)
        self._resources.clear()
        return errors

    def close_resources(self) -> None:
        """Close session resources while keeping the selected radio connected."""
        with self._lock:
            if self._state not in (SessionState.CONNECTED, SessionState.FAILED):
                raise RuntimeError("radio session is not available for resource cleanup")
            errors = self._close_registered_resources()
            if errors:
                self._last_error = "; ".join(
                    f"{type(exc).__name__}: {exc}" for exc in errors
                )
                raise RuntimeError(
                    f"session resource shutdown encountered {len(errors)} error(s): "
                    f"{self._last_error}"
                ) from errors[0]
            self._last_error = None

    def disconnect(self) -> DesktopSessionSnapshot:
        """Stop streams and close session resources before closing the radio."""
        with self._lock:
            if self._state is SessionState.DISCONNECTED:
                return self.snapshot
            self._state = SessionState.STOPPING
            errors = []

            if self._active_stream is not None:
                stream = self._active_stream
                try:
                    getattr(self._radio, f"stop_{stream}")()
                except Exception as exc:
                    errors.append(exc)
                self._active_stream = None

            errors.extend(self._close_registered_resources())

            try:
                self._radio.disconnect()
            except Exception as exc:
                errors.append(exc)

            self._session_id = None
            self._device_serial = None
            if errors:
                self._state = SessionState.FAILED
                self._last_error = "; ".join(
                    f"{type(exc).__name__}: {exc}" for exc in errors
                )
                raise RuntimeError(f"session shutdown encountered {len(errors)} error(s): "
                                   f"{self._last_error}") from errors[0]

            self._state = SessionState.DISCONNECTED
            self._last_error = None
            return self.snapshot

    def close(self) -> None:
        """Idempotently release the current session, if one exists."""
        self.disconnect()
