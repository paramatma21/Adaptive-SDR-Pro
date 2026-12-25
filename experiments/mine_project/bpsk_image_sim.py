"""Transfer a file through a simulated BPSK channel using only Python."""
import argparse
import hashlib
import math
import random
from pathlib import Path

PILOT = (1.0, -1.0) * 512
BITS_BY_BYTE = tuple(
    tuple((value >> shift) & 1 for shift in range(7, -1, -1))
    for value in range(256)
)


def simulate(source, destination, noise_std, seed):
    rng = random.Random(seed)

    def channel(symbol):
        if noise_std == 0:
            return symbol
        return symbol + rng.gauss(0.0, noise_std)

    # The receiver knows these pilot symbols and their position in this simulation.
    noise_power = sum((channel(symbol) - symbol) ** 2 for symbol in PILOT) / len(PILOT)
    snr_db = -10 * math.log10(noise_power) if noise_power else math.inf

    sent_hash = hashlib.sha256()
    received_hash = hashlib.sha256()
    total_bits = bit_errors = 0
    with source.open("rb") as original, destination.open("xb") as recovered:
        while chunk := original.read(65536):
            decoded = bytearray()
            for value in chunk:
                received = 0
                for bit in BITS_BY_BYTE[value]:
                    symbol = 1.0 if bit else -1.0
                    received = (received << 1) | int(channel(symbol) >= 0)
                decoded.append(received)
                bit_errors += (value ^ received).bit_count()

            recovered.write(decoded)
            sent_hash.update(chunk)
            received_hash.update(decoded)
            total_bits += len(chunk) * 8

    exact = sent_hash.digest() == received_hash.digest()
    print(f"Pilot SNR estimate: {snr_db:.2f} dB")
    print(f"Payload bit errors: {bit_errors:,} / {total_bits:,}")
    print(f"Payload BER: {bit_errors / total_bits:.6g}" if total_bits else "Payload BER: N/A")
    print(f"SHA-256 match: {exact}")
    print(f"Recovered file: {destination.resolve()}")
    return exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="New file for the recovered bytes")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="Standard deviation of real Gaussian noise")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not math.isfinite(args.noise) or args.noise < 0:
        parser.error("--noise must be finite and nonnegative")
    try:
        exact = simulate(args.source, args.destination, args.noise, args.seed)
    except OSError as error:
        parser.exit(2, f"{error}\n")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
