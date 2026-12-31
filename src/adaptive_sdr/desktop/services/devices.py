"""Non-invasive UHD device discovery for the unified desktop application."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass(frozen=True, slots=True)
class DiscoveredDevice:
    """A UHD-discovered device; discovery does not open or configure it."""

    serial: str
    product: str
    address: str

    @property
    def display_name(self) -> str:
        model = self.product or "USRP device"
        return f"{model} (serial {self.serial})"


def _address_fields(address: str) -> dict[str, str]:
    """Parse UHD's comma-separated key=value device-address representation."""
    fields: dict[str, str] = {}
    for item in address.split(","):
        key, separator, value = item.strip().partition("=")
        if separator and key:
            fields[key.strip().lower()] = value.strip()
    return fields


def parse_device_address(address: object) -> DiscoveredDevice | None:
    """Convert one UHD address to a stable device record, if it has a serial."""
    rendered = str(address).strip()
    fields = _address_fields(rendered)
    serial = fields.get("serial", "")
    if not serial:
        return None
    product = fields.get("product") or fields.get("name") or fields.get("type") or "USRP"
    return DiscoveredDevice(serial=serial, product=product, address=rendered)


class DeviceDiscoveryService:
    """Discover UHD devices without opening a radio or starting RF streams."""

    def __init__(self, discover_fn: Callable[[], Iterable[object]] | None = None) -> None:
        self._discover_fn = discover_fn

    def discover(self) -> tuple[DiscoveredDevice, ...]:
        discover_fn = self._discover_fn
        if discover_fn is None:
            from adaptive_sdr.hardware.uhd_backend import discover as discover_fn

        devices: list[DiscoveredDevice] = []
        seen: set[str] = set()
        for address in discover_fn():
            device = parse_device_address(address)
            if device is None or device.serial in seen:
                continue
            seen.add(device.serial)
            devices.append(device)
        return tuple(devices)
