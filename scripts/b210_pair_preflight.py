"""Non-transmitting local UHD USRP endpoint preflight for a two-device link."""
import argparse
import json
import sys

from adaptive_sdr.hardware.b210_link import (
    B210EndpointProfile,
    TwoB210LinkProfile,
    TwoB210LinkService,
)
from adaptive_sdr.hardware.config import RadioConfig


def _radio(rx_mhz, tx_mhz, sample_rate_msps, rx_gain_db, tx_gain_db, channels, serial):
    return RadioConfig(
        frequency_hz=rx_mhz * 1e6,
        sample_rate=sample_rate_msps * 1e6,
        gain_db=rx_gain_db,
        channels=channels,
        serial=serial,
        tx_frequency_hz=tx_mhz * 1e6,
        tx_sample_rate=sample_rate_msps * 1e6,
        tx_gain_db=tx_gain_db,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Discover and configure one local UHD USRP in a complementary "
            "two-device profile; never starts RF streams."
        )
    )
    parser.add_argument("--endpoint", choices=("A", "B"), required=True,
                        help="local endpoint role on this host")
    parser.add_argument("--endpoint-a-serial",
                        help="optional serial pin for endpoint A; otherwise discovered dynamically")
    parser.add_argument("--endpoint-b-serial",
                        help="optional serial pin for endpoint B; otherwise discovered dynamically")
    parser.add_argument("--local-serial",
                        help="optional local device selector; omit when exactly one USRP is discovered")
    parser.add_argument("--a-rx-mhz", type=float, required=True)
    parser.add_argument("--a-tx-mhz", type=float, required=True)
    parser.add_argument("--b-rx-mhz", type=float, required=True)
    parser.add_argument("--b-tx-mhz", type=float, required=True)
    parser.add_argument("--sample-rate-msps", type=float, default=1.0)
    parser.add_argument("--rx-gain-db", type=float, default=0.0)
    parser.add_argument("--tx-gain-db", type=float, default=0.0)
    parser.add_argument("--channels", default="0,1",
                        help="comma-separated channel indices supported by both USRPs; default: 0,1")
    args = parser.parse_args(argv)

    try:
        channels = tuple(int(item.strip()) for item in args.channels.split(","))
        endpoint_a = B210EndpointProfile(
            "Endpoint A", args.endpoint_a_serial,
            _radio(args.a_rx_mhz, args.a_tx_mhz, args.sample_rate_msps,
                   args.rx_gain_db, args.tx_gain_db, channels, args.endpoint_a_serial),
        )
        endpoint_b = B210EndpointProfile(
            "Endpoint B", args.endpoint_b_serial,
            _radio(args.b_rx_mhz, args.b_tx_mhz, args.sample_rate_msps,
                   args.rx_gain_db, args.tx_gain_db, channels, args.endpoint_b_serial),
        )
        profile = TwoB210LinkProfile(endpoint_a, endpoint_b)
        service = TwoB210LinkService(profile)
        try:
            snapshot = service.open_local(args.local_serial, endpoint=args.endpoint)
            report = {
                "status": "PASS",
                "local_endpoint": snapshot.local_label,
                "local_serial": snapshot.local_serial,
                "peer_serial": snapshot.peer_serial,
                "channels": list(channels),
                "readback": service.readback(),
                "rf_streams_started": False,
                "rf_samples_transmitted": 0,
                "note": (
                    "Only the selected local UHD USRP was opened/configured. "
                    "No TX/RX stream or over-the-air test was run."
                ),
            }
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        finally:
            service.close()
    except Exception as exc:
        print(json.dumps({
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "rf_streams_started": False,
            "rf_samples_transmitted": 0,
        }, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
