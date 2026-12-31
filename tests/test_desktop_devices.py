from adaptive_sdr.desktop.services.devices import (
    DeviceDiscoveryService,
    DiscoveredDevice,
    parse_device_address,
)


def test_parse_uhd_device_address_extracts_serial_and_model():
    device = parse_device_address("type=b200,product=B210,serial=36C3FB3")
    assert device == DiscoveredDevice(
        serial="36C3FB3",
        product="B210",
        address="type=b200,product=B210,serial=36C3FB3",
    )
    assert device.display_name == "B210 (serial 36C3FB3)"


def test_parse_device_address_uses_type_when_product_is_missing():
    device = parse_device_address("type=b200,serial=36C3FE5")
    assert device is not None
    assert device.product == "b200"


def test_parse_device_address_ignores_devices_without_serial():
    assert parse_device_address("type=b200") is None


def test_discovery_service_returns_unique_devices_without_opening_them():
    calls = []

    def discover():
        calls.append("discover")
        return [
            "type=b200,product=B210,serial=36C3FB3",
            "type=b200,product=B210,serial=36C3FB3",
            "type=b200,product=B210,serial=36C3FE5",
            "type=b200",
        ]

    devices = DeviceDiscoveryService(discover).discover()
    assert [device.serial for device in devices] == ["36C3FB3", "36C3FE5"]
    assert calls == ["discover"]


def test_discovery_service_propagates_uhd_discovery_errors():
    def fail():
        raise RuntimeError("UHD unavailable")

    try:
        DeviceDiscoveryService(fail).discover()
    except RuntimeError as exc:
        assert str(exc) == "UHD unavailable"
    else:
        raise AssertionError("discovery error was hidden")
