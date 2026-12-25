
from pathlib import Path
import numpy as np

folder = Path(__file__).resolve().parent

tx = np.unpackbits(
    np.fromfile(folder / "tx_frame.bin", dtype=np.uint8)
)

rx = np.unpackbits(
    np.fromfile(folder / "rx_adaptive_frame.bin", dtype=np.uint8)
)

best = None

for offset in range(-64, 65):

    tx_start = max(0, -offset)
    rx_start = max(0, offset)

    length = min(
        len(tx) - tx_start,
        len(rx) - rx_start
    )

    if length <= 0:
        continue

    errors = np.count_nonzero(
        tx[tx_start:tx_start + length] !=
        rx[rx_start:rx_start + length]
    )

    ber = errors / length

    if best is None or (ber, -length) < (best[0], -best[3]):
        best = (ber, offset, errors, length)

ber, offset, errors, length = best

print("===== ADAPTIVE TRANSMISSION VERIFICATION =====")
print("Transmitted bits:", len(tx))
print("Received bits:", len(rx))
print("Best alignment offset:", offset)
print("Compared bits:", length)
print("Bit errors:", errors)
print("BER:", ber)
print("Uncompared TX bits:", len(tx) - length)

if errors == 0:
    print("SUCCESS: All compared bits match.")
else:
    print("Bit errors detected.")
