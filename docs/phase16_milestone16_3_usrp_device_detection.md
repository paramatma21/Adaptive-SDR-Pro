# Phase 16.3 — USRP Device Detection

## Status

**Implemented in software; focused tests authored and awaiting execution.** The unified desktop application's Radio configuration page now provides an explicit **Detect USRP devices** action backed by the existing UHD discovery API.

## Implementation

- `src/adaptive_sdr/desktop/services/devices.py` defines immutable `DiscoveredDevice` records and `DeviceDiscoveryService`.
- Discovery uses `adaptive_sdr.hardware.uhd_backend.discover`, which calls UHD device enumeration.
- UHD address strings are parsed for serial number and available product/type information.
- Devices without serial numbers are ignored, and duplicate serial numbers are removed.
- The unified desktop Radio configuration page starts discovery on a background thread and displays results on the Tkinter UI thread through a bounded queue.
- Discovery failures are shown as an explicit error status rather than being reported as an empty successful scan.

## Safety and scope

Discovery is non-invasive. It enumerates UHD devices only; it does not instantiate `UHDBackend`, open a `RadioSession`, configure RF parameters, start RX/TX, or transmit. Device connection and configuration remain milestone 16.4.

The scan runs only after the user selects **Detect USRP devices**. Opening the unified application does not automatically connect to hardware.

## Validation

Focused tests are in `tests/test_desktop_devices.py`. They cover UHD address parsing, missing serial handling, duplicate filtering, and propagation of discovery errors. Run:

```powershell
& "$env:USERPROFILE\radioconda\envs\asdr-sdr\python.exe" -m pytest -v tests/test_desktop_devices.py
```

The tests have been authored but no PASS is claimed until they are executed in the developer's Python 3.12 environment.
