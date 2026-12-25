#!/usr/bin/env python3
"""TEST-ONLY add-on for LAPTOP 1 (copy next to adaptive_sdr_transmitter.py; no Laptop 1 file is edited).

Builds the IQ stream + manifest for ONE explicitly chosen modulation, using Laptop 1's own
functions (build_stream / write_manifest), so the 15-combination hardware matrix can be run.

It does NOT use the AI.  The manifest is labelled ai.selector = TEST_OVERRIDE_NOT_AI and the
channel as SIMULATED_OFFLINE, so nothing downstream can mistake it for an AI decision or a real
receiver measurement.  Never transmits RF.

  python laptop1_addon_force_modulation.py --mod QPSK
  (then, as usual)  python b210_transmitter_package\\b210_transmitter_package\\adaptive_sdr_transmitter_live.py ...
"""
import argparse
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.append(str(BASE / "transmitter"))
import adaptive_sdr_transmitter as atx  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description="TEST-ONLY forced modulation stream builder (no AI, no RF)")
    p.add_argument("--mod", required=True, choices=["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"])
    p.add_argument("--tx-dir", type=Path, default=BASE / "transmitter")
    a = p.parse_args(argv)
    packet_dir = a.tx_dir / "prepared_packets"
    try:
        atx.invalidate_outputs(a.tx_dir)
        channel = atx.simulated_channel(snr_db=0.0, noise_power=1.0)       # placeholder, labelled SIMULATED_OFFLINE
        channel["detail"] = "FORCED MODULATION TEST - no channel measurement, no AI"
        layout = atx.build_stream(packet_dir, a.mod, a.tx_dir)
        ai = {"selector": "TEST_OVERRIDE_NOT_AI", "selected_modulation": a.mod,
              "note": "modulation forced by laptop1_addon_force_modulation.py for a controlled experiment"}
        info = atx.write_manifest(a.tx_dir, a.mod, channel, ai, layout)
    except atx.TxError as e:
        print("STOPPED:", e)
        return 1
    print("*** TEST-ONLY: modulation FORCED to", a.mod, "- NOT an AI decision, NOT a real SNR measurement ***")
    print("Packets:", info["packets"], "| symbols:", info["stream_symbols"], "| stream:", info["stream_file_abs"])
    print("Manifest:", a.tx_dir / atx.INFO_NAME)
    print("No RF was transmitted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
