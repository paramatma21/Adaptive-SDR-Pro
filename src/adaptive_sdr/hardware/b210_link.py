"""Two-USRP B210 endpoint pairing and per-host session lifecycle.

Each laptop opens only its own B210. The peer is represented by an explicit
profile so both endpoints can validate complementary TX/RX tuning before a
radio is opened. Opening configures UHD but never starts a stream.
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
    serial: str
    radio: RadioConfig

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("endpoint label is required")
        if not isinstance(self.serial, str) or not self.serial.strip():
            raise ValueError("endpoint serial is required")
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
    """Complementary RF settings for two B210s on separate host computers."""

    endpoint_a: B210EndpointProfile
    endpoint_b: B210EndpointProfile

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint_a, B210EndpointProfile) or not isinstance(
            self.endpoint_b, B210EndpointProfile
        ):
            raise TypeError("both endpoints must be B210EndpointProfile values")
        a, b = self.endpoint_a, self.endpoint_b
        if a.serial == b.serial:
            raise ValueError("two-USRP link requires two different device serials")
        if tuple(a.radio.channels) != tuple(b.radio.channels):
            raise ValueError("both B210 endpoints must use the same channel mapping")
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
    """Per-host endpoint service for a two-B210 bidirectional RF link.

    Instantiate the same pair profile on both laptops and call open_local()
    with that laptop's attached device serial. A process opens one local B210;
    it does not attempt to open or remotely control the peer device.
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
        self._session: RadioSession | None = None
        self._active_direction: str | None = None
        self._lock = RLock()

    @property
    def snapshot(self) -> B210LinkSnapshot:
        with self._lock:
            return B210LinkSnapshot(
                connected=self._session is not None,
                local_label=None if self._local is None else self._local.label,
                local_serial=None if self._local is None else self._local.serial,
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

    def open_local(self, serial: str) -> B210LinkSnapshot:
        """Discover and configure this host's B210; no TX/RX stream is started."""
        if not isinstance(serial, str) or not serial.strip():
            raise ValueError("local B210 serial is required")
        with self._lock:
            if self._session is not None:
                raise RuntimeError("local B210 endpoint is already open")
            endpoints = (self.profile.endpoint_a, self.profile.endpoint_b)
            local = next((item for item in endpoints if item.serial == serial), None)
            if local is None:
                raise ValueError("local serial is not part of the configured B210 pair")
            peer = self.profile.endpoint_b if local is self.profile.endpoint_a else self.profile.endpoint_a
            found = {
                self._serial_from_address(address)
                for address in self._discover_addresses()
            }
            if serial not in found:
                raise LookupError(f"configured local B210 serial {serial} was not discovered")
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
            self._local, self._peer, self._session = local, peer, session
            self._active_direction = None
            return self.snapshot

    def _require_session(self) -> RadioSession:
        if self._session is None:
            raise RuntimeError("local B210 endpoint is not open")
        return self._session

    def start_tx(self) -> None:
        with self._lock:
            session = self._require_session()
            if self._active_direction is not None:
                raise RuntimeError("B210 endpoint already has an active stream")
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
                raise RuntimeError("B210 endpoint already has an active stream")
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
            return self.snapshot
