# Phase 17.10 — Two-USRP UHD device integration

## Device selection

The integration is not tied to specific hardware serial numbers. Endpoint serials are optional profile constraints. When omitted, the local process discovers UHD devices and binds the selected endpoint role to the serial returned by UHD at runtime.

- Endpoint A and Endpoint B are logical roles, not fixed laptops or fixed physical serial numbers.
- Any compatible UHD USRP can be selected, provided it supports the requested frequency range, sample rate, channel indices and TX/RX capabilities.
- If exactly one device is discovered on a host, it can be selected without supplying a serial. If multiple devices are discovered, select the local serial explicitly.
- An optional configured serial pins an endpoint to that device; it is not a hardcoded default.
- Each host process opens and controls only its own local USRP. The remote endpoint is represented by its complementary profile and is not accessed over USB or remotely controlled.

The existing class names retain the B210 label for API compatibility, but device discovery and endpoint selection use UHD serials dynamically and do not assume a particular B210 serial number.

## RF profile validation

`TwoB210LinkProfile` validates:

- Distinct endpoint serials when both are explicitly configured.
- Matching channel mappings.
- Endpoint A TX frequency/rate against endpoint B RX frequency/rate.
- Endpoint B TX frequency/rate against endpoint A RX frequency/rate.

Both endpoints must use compatible radio capabilities and the same agreed frequency/sample-rate plan. The service does not choose legal frequencies or guarantee that a selected USRP supports every requested setting; UHD readback and applicable local spectrum rules still matter.

## Runtime and safety boundary

`TwoB210LinkService.open_local(serial=None, endpoint="A")` discovers and opens one local UHD USRP. For an unpinned profile, omit the serial to select the only discovered device, or pass the local serial if multiple devices are connected. The endpoint role identifies whether the host is Endpoint A or B.

Opening configures UHD but never starts a TX/RX stream. TX and RX are mutually exclusive in this service (TDD). The service exposes device readback and idempotent cleanup.

This profile does not create a shared reference clock, PPS timing, phase coherence, or RF calibration between independent devices. Those require appropriate physical reference wiring and later hardware validation.

## Software validation

Run on the development laptop from the repository root:

```powershell
git pull origin develop
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -q tests/test_b210_link.py tests/test_mimo_radio_phy.py tests/test_desktop_radio.py
```

The tests use fake UHD devices and do not require physical USRPs.

## Optional non-transmitting device preflight

When compatible USRPs are available, the following command opens and reads back the local device but does not start a stream. Run it separately on each host, selecting the correct logical endpoint role.

Endpoint A:

```powershell
python scripts/b210_pair_preflight.py --endpoint A --a-rx-mhz 2460 --a-tx-mhz 2450 --b-rx-mhz 2450 --b-tx-mhz 2460 --sample-rate-msps 1 --channels 0,1
```

Endpoint B:

```powershell
python scripts/b210_pair_preflight.py --endpoint B --a-rx-mhz 2460 --a-tx-mhz 2450 --b-rx-mhz 2450 --b-tx-mhz 2460 --sample-rate-msps 1 --channels 0,1
```

If more than one USRP is connected to a host, add `--local-serial <serial>`. To pin the two logical endpoints across deployments, optional `--endpoint-a-serial` and `--endpoint-b-serial` arguments are available. Use channel indices and RF settings supported by both selected devices. The example frequencies are illustrative, not a recommendation or an authorization to transmit.

The preflight report includes the dynamically detected local serial, UHD readback, `rf_streams_started: false`, and `rf_samples_transmitted: 0`.

## Current status

The serial-agnostic software integration and fake-device tests are implemented. The developer reported **27 focused tests passed in 2.21s** across the B210 link, MIMO PHY and desktop radio suites after the dynamic-device update. No physical USRP is currently available for this project session, so physical device preflight and over-the-air validation remain pending. No RF link or performance result is claimed.
