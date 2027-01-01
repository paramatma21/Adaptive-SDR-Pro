"""Two-USRP endpoint pairing and per-host UHD session lifecycle.

Device serials are optional profile constraints, not fixed defaults. When a
serial is not configured, the local endpoint can select any discovered UHD
USRP by endpoint role and/or its dynamically discovered serial. Each process
opens only its local device; opening never starts a TX/RX stream.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from threading import RLock
from typing import Callable, Iterable

from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.uhd_backend import UHDBackend


@dataclass(frozen=True, slots=True)
class B210EndpointProfile:
    label: str
    serial: str | None
    radio: RadioConfig

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("endpoint label is required")
        if self.serial is not None and (
            not isinstance(self.serial, str) or not self.serial.strip()
        ):
            raise ValueError("endpoint serial must be a non-empty string or None")
        if not isinstance(self.radio, RadioConfig):
            raise TypeError("endpoint radio must be a RadioConfig")
        if self.radio.serial not in (None, self.serial):
            raise ValueError("radio serial does not match endpoint serial")

    @property
    def configured_radio(self) -> RadioConfig:
        return replace(self.radio, serial=self.serial)

    @property
    def tx_frequency_hz(self) -> float:
        value = self.radio.tx_frequency_hz
        return self.radio.frequency_hz if value is None else value

    @property
    def tx_sample_rate(self) -> float:
        value = self.radio.tx_sample_rate
        return self.radio.sample_rate if value is None else value


@dataclass(frozen=True, slots=True)
class TwoB210LinkProfile:
    """Complementary RF settings for two UHD USRPs on separate hosts."""

    endpoint_a: B210EndpointProfile
    endpoint_b: B210EndpointProfile

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint_a, B210EndpointProfile) or not isinstance(
            self.endpoint_b, B210EndpointProfile
        ):
            raise TypeError("both endpoints must be B210EndpointProfile values")
        a, b = self.endpoint_a, self.endpoint_b
        if a.serial is not None and b.serial is not None and a.serial == b.serial:
            raise ValueError("two-USRP link requires two different device serials")
        if tuple(a.radio.channels) != tuple(b.radio.channels):
            raise ValueError("both USRP endpoints must use the same channel mapping")
        checks = (
            (a.tx_frequency_hz, b.radio.frequency_hz, "endpoint A TX must match endpoint B RX frequency"),
            (b.tx_frequency_hz, a.radio.frequency_hz, "endpoint B TX must match endpoint A RX frequency"),
            (a.tx_sample_rate, b.radio.sample_rate, "endpoint A TX sample rate must match endpoint B RX sample rate"),
            (b.tx_sample_rate, a.radio.sample_rate, "endpoint B TX sample rate must match endpoint A RX sample rate"),
        )
        for actual, expected, message in checks:
            if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0 if "frequency" in message else 1e-3):
                raise ValueError(message)


@dataclass(frozen=True, slots=True)
class B210LinkSnapshot:
    connected: bool
    local_label: str | None
    local_serial: str | None
    peer_label: str | None
    peer_serial: str | None
    active_direction: str | None


class TwoB210LinkService:
    """Per-host endpoint service for two independent UHD USRPs.

    Use endpoint="A" or endpoint="B" to choose the local role. If a profile
    serial is configured it is enforced; otherwise the serial is discovered
    dynamically. When exactly one USRP is discovered, it can be selected
    without supplying a serial. No remote device is opened by this process.
    """

    def __init__(
        self,
        profile: TwoB210LinkProfile,
        *,
        discover_fn: Callable[[], Iterable[object]] | None = None,
        backend_factory: Callable[[], object] | None = None,
        session_factory: Callable[[object, RadioConfig], RadioSession] | None = None,
    ) -> None:
        if not isinstance(profile, TwoB210LinkProfile):
            raise TypeError("profile must be a TwoB210LinkProfile")
        self.profile = profile
        self._discover_fn = discover_fn
        self._backend_factory = backend_factory or (lambda: UHDBackend(allow_tx=True))
        self._session_factory = session_factory or (
            lambda backend, config: RadioSession(backend, config)
        )
        self._local: B210EndpointProfile | None = None
        self._peer: B210EndpointProfile | None = None
        self._local_serial: str | None = None
        self._session: RadioSession | None = None
        self._active_direction: str | None = None
        self._lock = RLock()

    @property
    def snapshot(self) -> B210LinkSnapshot:
        with self._lock:
            return B210LinkSnapshot(
                connected=self._session is not None,
                local_label=None if self._local is None else self._local.label,
                local_serial=self._local_serial,
                peer_label=None if self._peer is None else self._peer.label,
                peer_serial=None if self._peer is None else self._peer.serial,
                active_direction=self._active_direction,
            )

    def _discover_addresses(self) -> tuple[str, ...]:
        discover_fn = self._discover_fn
        if discover_fn is None:
            from adaptive_sdr.hardware.uhd_backend import discover as discover_fn
        return tuple(str(address) for address in discover_fn())

    @staticmethod
    def _serial_from_address(address: str) -> str | None:
        for item in address.split(","):
            key, separator, value = item.strip().partition("=")
            if separator and key.strip().lower() == "serial":
                return value.strip() or None
        return None

    def _endpoint_for_role(self, endpoint: str | None) -> B210EndpointProfile | None:
        if endpoint is None:
            return None
        role = endpoint.strip().lower()
        if role in ("a", self.profile.endpoint_a.label.strip().lower()):
            return self.profile.endpoint_a
        if role in ("b", self.profile.endpoint_b.label.strip().lower()):
            return self.profile.endpoint_b
        raise ValueError("endpoint must be A, B, or a configured endpoint label")

    def open_local(
        self, serial: str | None = None, *, endpoint: str | None = None
    ) -> B210LinkSnapshot:
        """Discover and configure one local USRP; no TX/RX stream is started.

        A configured serial remains an optional pin. Without one, pass the
        endpoint role (A/B); if only one device is discovered, its role can
        default to endpoint A.
        """
        if serial is not None and (
            not isinstance(serial, str) or not serial.strip()
        ):
            raise ValueError("local serial must be a non-empty string or None")
        with self._lock:
            if self._session is not None:
                raise RuntimeError("local USRP endpoint is already open")

            addresses = self._discover_addresses()
            discovered = tuple(
                serial_value
                for address in addresses
                if (serial_value := self._serial_from_address(address)) is not None
            )
            if not discovered:
                raise LookupError("no UHD USRP devices with discoverable serials were found")

            selected_endpoint = self._endpoint_for_role(endpoint)
            if selected_endpoint is None and serial is not None:
                selected_endpoint = next(
                    (
                        item
                        for item in (self.profile.endpoint_a, self.profile.endpoint_b)
                        if item.serial == serial
                    ),
                    None,
                )
                if selected_endpoint is None:
                    unpinned = [
                        item
                        for item in (self.profile.endpoint_a, self.profile.endpoint_b)
                        if item.serial is None
                    ]
                    if len(unpinned) == 1:
                        selected_endpoint = unpinned[0]
                    else:
                        raise ValueError("select endpoint A or B when profile serials are not configured")
            if selected_endpoint is None:
                pinned_matches = [
                    item
                    for item in (self.profile.endpoint_a, self.profile.endpoint_b)
                    if item.serial is not None and item.serial in discovered
                ]
                if len(pinned_matches) == 1:
                    selected_endpoint = pinned_matches[0]
                elif len(discovered) == 1:
                    selected_endpoint = self.profile.endpoint_a
                else:
                    raise ValueError("select endpoint A or B when multiple USRP devices are discovered")

            selected_serial = serial or selected_endpoint.serial
            if selected_serial is None:
                if len(discovered) != 1:
                    raise ValueError("multiple USRPs detected; supply the selected local serial")
                selected_serial = discovered[0]
            if selected_serial not in discovered:
                raise LookupError(f"selected local USRP serial {selected_serial} was not discovered")
            if selected_endpoint.serial is not None and selected_endpoint.serial != selected_serial:
                raise ValueError("selected serial does not match the configured endpoint serial")

            peer = (
                self.profile.endpoint_b
                if selected_endpoint is self.profile.endpoint_a
                else self.profile.endpoint_a
            )
            if peer.serial is not None and peer.serial == selected_serial:
                raise ValueError("local and peer endpoints must use different USRP devices")

            local = replace(
                selected_endpoint,
                serial=selected_serial,
                radio=replace(selected_endpoint.radio, serial=selected_serial),
            )
            backend = self._backend_factory()
            session = self._session_factory(backend, local.configured_radio)
            try:
                session.open()
            except Exception:
                try:
                    session.close()
                except Exception:
                    pass
                raise
            self._local, self._peer = local, peer
            self._local_serial = selected_serial
            self._session = session
            self._active_direction = None
            return self.snapshot

    def _require_session(self) -> RadioSession:
        if self._session is None:
            raise RuntimeError("local USRP endpoint is not open")
        return self._session

    def start_tx(self) -> None:
        with self._lock:
            session = self._require_session()
            if self._active_direction is not None:
                raise RuntimeError("USRP endpoint already has an active stream")
            session.start_tx()
            self._active_direction = "tx"

    def send(self, samples, *, timeout: float = 0.1) -> int:
        with self._lock:
            if self._active_direction != "tx":
                raise RuntimeError("TX stream is not active")
            return self._require_session().send(samples, timeout=timeout)

    def stop_tx(self) -> None:
        with self._lock:
            if self._session is not None and self._active_direction == "tx":
                try:
                    self._session.stop_tx()
                finally:
                    self._active_direction = None

    def start_rx(self) -> None:
        with self._lock:
            session = self._require_session()
            if self._active_direction is not None:
                raise RuntimeError("USRP endpoint already has an active stream")
            session.start_rx()
            self._active_direction = "rx"

    def receive(self, count: int, *, timeout: float = 0.1):
        with self._lock:
            if self._active_direction != "rx":
                raise RuntimeError("RX stream is not active")
            return self._require_session().receive(count, timeout=timeout)

    def stop_rx(self) -> None:
        with self._lock:
            if self._session is not None and self._active_direction == "rx":
                try:
                    self._session.stop_rx()
                finally:
                    self._active_direction = None

    def readback(self):
        """Return device readback when supported by the configured backend."""
        with self._lock:
            session = self._require_session()
            readback = getattr(session.backend, "readback", None)
            if not callable(readback):
                raise RuntimeError("radio backend does not provide UHD readback")
            return readback()

    def close(self) -> B210LinkSnapshot:
        with self._lock:
            session = self._session
            self._session = None
            self._active_direction = None
            try:
                if session is not None:
                    session.close()
            finally:
                self._local = self._peer = None
                self._local_serial = None
            return self.snapshot
