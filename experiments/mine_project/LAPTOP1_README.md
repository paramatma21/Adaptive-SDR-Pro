# Laptop 1 transmitter - final flow (software-ready, hardware NOT yet tested)

## Files (all paths relative to the project root, "mine project")
| File | Role |
|---|---|
| `pilot_spec.py` (new) | ONE definition of the pilot, RRC/sps/rate constants, packet constants |
| `transmitter/transmitter_packet.py` | Format A packetizer (bytes unchanged) + `--input` CLI |
| `transmitter/transmitter_modulation.py` | natural-binary mapping (unchanged) + shared helpers |
| `adaptive_sdr_transmitter.py` | AI decision -> modulate -> pilot -> stream + manifest. **Never transmits** |
| `b210_transmitter_package/b210_transmitter_package/adaptive_sdr_transmitter_live.py` | dry run (default) **or** B210 RF (`--transmit-rf`) |
| `estimate_gnuradio_snr.py` | pilot SNR estimator, labels real vs simulated |
| `verify_laptop1_tx.py` (new) | the single verification entry point |

## Stream format  (`transmitter/adaptive_selected_symbols.c64`, complex64, pre-pulse-shaping)
`[ 10000 BPSK pilot symbols ][ packet 0 ][ packet 1 ] ... [ packet N-1 ]`
* Pilot: PRBS15 (x^15+x^14+1, seed 0x7FFF), bit0 -> +1, bit1 -> -1, unit amplitude, symbols 0..9999.
* Packet (Format A, 1114 B when full): `32xA5 | D391C57A2E6B84F04DA732E956B1C80F | id(4) len(2) crc32(4) big-endian | payload<=1024 | 32xA5`.
* Each packet is bit-expanded MSB first, zero-padded at ITS OWN END to a multiple of bits/symbol, then mapped natural-binary.
  Full packet = 8912 bits -> BPSK 8912, QPSK 4456, 8PSK 2971 (+1 pad bit), 16QAM 2228, 64QAM 1486 (+4 pad bits) symbols.
* Packet k starts at symbol `10000 + k * full_packet_symbols`; the last packet may be shorter
  (`last_packet_symbols` / `last_packet_bytes` are in the manifest).
* After 4x RRC interpolation (alpha 0.35, 11 symbols, 1 MS/s): pilot = samples 0..39999, data starts at sample 40000.
* Limitation: file SHA-256 and the packet count are NOT sent in-band (Format A has no file header).
  The receiver needs `transmitter/prepared_packets/metadata.json` (or the manifest).

## Commands (PowerShell; $PY = C:\Users\rahul\radioconda\python.exe)
    & $PY transmitter\transmitter_packet.py --input "C:\path\file.jpg"                 # 1 packetize
    & $PY adaptive_sdr_transmitter.py --snr-mode simulated --sim-noise-voltage 0.2    # 2+3 offline SNR + AI + stream
    & $PY b210_transmitter_package\b210_transmitter_package\adaptive_sdr_transmitter_live.py   # 4 dry run, NO RF
    & $PY verify_laptop1_tx.py ; & $PY verify_laptop1_tx.py --check-project            # 5 verify
    # LATER, hardware connected + authorised (confirm serial with: uhd_find_devices):
    & $PY b210_transmitter_package\b210_transmitter_package\adaptive_sdr_transmitter_live.py --transmit-rf --serial 36C3FE5 --gain 0

## Do not
* Open/regenerate the `.grc` files and press Generate: that overwrites the fixed `.py` files of the same name.
* Run the old `b210_packet_image_tx.py` / `prepare_transmitter.py` (disabled unless `ASDR_ALLOW_LEGACY=1`).
