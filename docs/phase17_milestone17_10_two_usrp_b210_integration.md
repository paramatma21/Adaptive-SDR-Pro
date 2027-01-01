# Phase 17.10 — Two-USRP B210 hardware integration

## Integration model

The intended deployment is one USRP B210 attached to each laptop. Each
application process opens and controls only its local B210. Both laptops use
the same pair profile, with the local serial selecting which endpoint is
opened. The peer serial and complementary RF settings are validated locally;
the service does not try to access the remote computer or its USB device.

Implemented:

- `B210EndpointProfile`: explicit endpoint label, unique device serial and
  `RadioConfig`.
- `TwoB210LinkProfile`: validates distinct serials, matching channel mapping,
  endpoint A TX ↔ endpoint B RX frequency/rate, and endpoint B TX ↔ endpoint A
  RX frequency/rate.
- `TwoB210LinkService`: discovers the configured local serial, opens one
  local `RadioSession`, supports explicit TX or RX TDD operation, exposes UHD
  readback, and closes the session safely.
- `scripts/b210_pair_preflight.py`: opens/configures one local B210 and prints
  actual UHD readback. It never starts a TX/RX stream and reports zero samples
  transmitted.
- Software tests use injected fake radios; no hardware is required for them.

## Safety and synchronization boundary

Opening the endpoint configures UHD TX/RX settings but does not start a stream
or transmit samples. TX and RX are mutually exclusive in this service (TDD).
The profile validates matching tuning and sample rates, but does not create a
shared reference clock, PPS timing, phase coherence, or RF calibration between
independent B210s. Those require the appropriate physical reference wiring and
subsequent hardware validation.

## Software validation

Run on Laptop 1 from the repository root:

```powershell
git pull origin develop
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -q tests/test_b210_link.py tests/test_mimo_radio_phy.py tests/test_desktop_radio.py
```

## Local B210 preflight

After software tests pass, run the preflight separately on each laptop with
both serials and the same four frequency values. The example below uses two
directional center frequencies (A TX = B RX = 2450 MHz; B TX = A RX = 2460
MHz), 1 MS/s, and channels 0 and 1. It does not transmit.

Laptop 1 (local endpoint A):

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python scripts/b210_pair_preflight.py --endpoint-a-serial 36C3FB3 --endpoint-b-serial 36C3FE5 --local-serial 36C3FB3 --a-rx-mhz 2460 --a-tx-mhz 2450 --b-rx-mhz 2450 --b-tx-mhz 2460 --sample-rate-msps 1 --channels 0,1
```

Laptop 2 (local endpoint B), after obtaining the same repository revision and
using its installed UHD-enabled Python environment:

```powershell
python scripts/b210_pair_preflight.py --endpoint-a-serial 36C3FB3 --endpoint-b-serial 36C3FE5 --local-serial 36C3FE5 --a-rx-mhz 2460 --a-tx-mhz 2450 --b-rx-mhz 2450 --b-tx-mhz 2460 --sample-rate-msps 1 --channels 0,1
```

The example frequencies are illustrative. Change them only to the agreed
frequency plan and ensure both ends use the exact same pair profile. The
preflight result should show `status: PASS`, the correct local/peer serials,
actual RX/TX readback and `rf_streams_started: false`.

## Current status

Software integration is implemented. The focused tests and both physical
endpoint preflights must be run before this milestone can be marked PASS.
No over-the-air transmission, bidirectional link, MIMO coherence, or RF
performance is claimed by this milestone yet.
