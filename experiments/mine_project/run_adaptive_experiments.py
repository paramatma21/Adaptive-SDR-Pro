
from pathlib import Path
import csv
import time
import numpy as np

from gnuradio import gr, blocks, digital, channels


# ==================================================
# EXPERIMENT CONFIGURATION
# ==================================================

FOLDER = Path(__file__).resolve().parent

MODULATIONS = {
    "BPSK": 1,
    "QPSK": 2,
    "8PSK": 3,
    "16QAM": 4,
    "64QAM": 6
}

NOISE_LEVELS = np.linspace(0.005, 0.5, 100)

TRIALS = 10

NUM_BITS = 240000

TOTAL_EXPERIMENTS = (
    len(MODULATIONS)
    * len(NOISE_LEVELS)
    * TRIALS
)


# ==================================================
# GENERATE MODULATION CONSTELLATIONS
# ==================================================

def constellation_points(k):

    if k <= 3:

        return np.exp(
            2j * np.pi *
            np.arange(2 ** k) / (2 ** k)
        ).tolist()

    side = int(np.sqrt(2 ** k))

    levels = np.arange(
        -(side - 1),
        side,
        2
    )

    points = np.array([
        complex(x, y)
        for y in levels
        for x in levels
    ])

    # Normalize average signal power
    points /= np.sqrt(
        np.mean(np.abs(points) ** 2)
    )

    return points.tolist()


# ==================================================
# AUTOMATIC SNR AND NOISE ESTIMATION
# ==================================================

def measure_snr(noise_voltage, seed):

    rng = np.random.default_rng(seed)

    # Generate 10,000 known pilot symbols
    pilots = rng.choice(
        [-1, 1],
        10000
    ).astype(np.complex64)

    tb = gr.top_block()

    source = blocks.vector_source_c(
        pilots.tolist(),
        False
    )

    channel = channels.channel_model(
        float(noise_voltage),
        0.0,
        1.0,
        [1 + 0j],
        seed,
        False
    )

    sink = blocks.vector_sink_c()

    tb.connect(source, channel, sink)

    tb.run()

    rx = np.array(sink.data())

    if len(rx) == 0:
        raise RuntimeError(
            "No received pilot samples"
        )

    # Synchronize received pilots
    candidates = []

    for lag in range(16):

        ref = pilots[lag:lag + len(rx)]

        if len(ref) == len(rx):

            score = abs(np.vdot(ref, rx))

            candidates.append((score, lag))

    if not candidates:
        raise RuntimeError(
            "Pilot synchronization failed"
        )

    _, lag = max(candidates)

    ref = pilots[lag:lag + len(rx)]

    # Estimate channel gain
    gain = (
        np.vdot(ref, rx)
        / np.vdot(ref, ref)
    )

    signal = gain * ref

    # Calculate signal and noise power
    signal_power = np.mean(
        np.abs(signal) ** 2
    )

    noise_power = np.mean(
        np.abs(rx - signal) ** 2
    )

    # Calculate SNR in decibels
    snr = 10 * np.log10(
        signal_power
        / max(noise_power, 1e-15)
    )

    return float(snr), float(noise_power)


# ==================================================
# GNU RADIO TRANSMISSION AND BER CALCULATION
# ==================================================

def measure_ber(k, noise_voltage, seed):

    rng = np.random.default_rng(seed)

    # Generate random binary information
    bits = rng.integers(
        0,
        2,
        NUM_BITS,
        dtype=np.uint8
    )

    points = constellation_points(k)

    constellation = digital.constellation_calcdist(
        points,
        list(range(2 ** k)),
        2 ** k if k <= 3 else 4,
        1,
        digital.constellation.NO_NORMALIZATION
    ).base()

    tb = gr.top_block()

    # Binary data source
    source = blocks.vector_source_b(
        bits.tolist(),
        False
    )

    # Group bits according to modulation
    pack = blocks.pack_k_bits_bb(k)

    # Convert bits into complex symbols
    mapper = digital.chunks_to_symbols_bc(
        points,
        1
    )

    # Simulated wireless channel
    channel = channels.channel_model(
        float(noise_voltage),
        0.0,
        1.0,
        [1 + 0j],
        seed,
        False
    )

    # Demodulate received symbols
    decoder = digital.constellation_decoder_cb(
        constellation
    )

    # Convert symbols back into individual bits
    unpack = blocks.unpack_k_bits_bb(k)

    # Collect received binary information
    sink = blocks.vector_sink_b()

    # Connect GNU Radio blocks
    tb.connect(
        source,
        pack,
        mapper,
        channel,
        decoder,
        unpack,
        sink
    )

    # Execute GNU Radio flowgraph
    tb.run()

    rx = np.array(
        sink.data(),
        dtype=np.uint8
    )

    # Correct previously verified alignment offset
    offset = 3 * k

    length = min(
        len(rx),
        len(bits) - offset
    )

    if length <= 0:
        raise RuntimeError(
            "No comparable received bits"
        )

    # Compare transmitted and received bits
    tx_aligned = bits[
        offset:offset + length
    ]

    rx_aligned = rx[:length]

    errors = np.count_nonzero(
        tx_aligned != rx_aligned
    )

    ber = errors / length

    return float(ber), int(errors), length


# ==================================================
# AUTOMATIC EXPERIMENT EXECUTION
# ==================================================

def main():

    start_time = time.time()

    output = (
        FOLDER /
        "adaptive_training_dataset_5000.csv"
    )

    completed = 0

    print("=" * 70)

    print(" AUTOMATIC SDR TRAINING DATASET GENERATION")

    print("=" * 70)

    print("Modulations       :", len(MODULATIONS))
    print("Noise levels      :", len(NOISE_LEVELS))
    print("Minimum noise     :", NOISE_LEVELS[0])
    print("Maximum noise     :", NOISE_LEVELS[-1])
    print("Trials per level  :", TRIALS)
    print("Bits per test     :", NUM_BITS)
    print("Total experiments :", TOTAL_EXPERIMENTS)

    print("=" * 70)

    # Create new experimental dataset
    with output.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "trial",
            "modulation",
            "bits_per_symbol",
            "configured_noise_voltage",
            "estimated_snr_db",
            "estimated_noise_power",
            "bit_errors",
            "compared_bits",
            "ber"
        ])

        # Test all 100 channel conditions
        for condition, noise in enumerate(NOISE_LEVELS):

            print(
                f"\n===== CHANNEL CONDITION "
                f"{condition + 1}/{len(NOISE_LEVELS)} "
                f"====="
            )

            # Repeat every condition 10 times
            for trial in range(TRIALS):

                # Independent experimental seed range
                seed = 100000 + condition * 100 + trial

                # Automatically measure channel quality
                snr, noise_power = measure_snr(
                    noise,
                    seed
                )

                # Test all five modulation techniques
                for modulation, k in MODULATIONS.items():

                    ber, errors, compared = measure_ber(
                        k,
                        noise,
                        seed + 10000
                    )

                    # Save experimental record
                    writer.writerow([
                        trial + 1,
                        modulation,
                        k,
                        round(float(noise), 6),
                        snr,
                        noise_power,
                        errors,
                        compared,
                        ber
                    ])

                    file.flush()

                    completed += 1

                    elapsed = time.time() - start_time

                    remaining = (
                        elapsed / completed
                    ) * (
                        TOTAL_EXPERIMENTS - completed
                    )

                    progress = (
                        completed / TOTAL_EXPERIMENTS
                    ) * 100

                    print(
                        f"[{completed:04d}/{TOTAL_EXPERIMENTS}] "
                        f"{modulation:6s} | "
                        f"Noise={noise:.3f} | "
                        f"SNR={snr:6.2f} dB | "
                        f"BER={ber:.8f} | "
                        f"Progress={progress:.1f}% | "
                        f"Remaining={remaining:.0f}s",
                        flush=True
                    )

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 70)

    print(" DATASET GENERATION COMPLETED")

    print("=" * 70)

    print("Completed experiments :", completed)
    print("Expected experiments  :", TOTAL_EXPERIMENTS)
    print("Channel conditions    :", len(NOISE_LEVELS))
    print("Trials per condition  :", TRIALS)

    print(
        "Total generated bits  :",
        completed * NUM_BITS
    )

    print(
        f"Execution time        : "
        f"{elapsed_time:.2f} seconds"
    )

    print(
        f"Execution time        : "
        f"{elapsed_time / 60:.2f} minutes"
    )

    print("Dataset saved         :", output)

    if completed == TOTAL_EXPERIMENTS:

        print("\nSUCCESS: All 5000 experiments completed.")

    else:

        print("\nWARNING: Dataset is incomplete.")

    print("=" * 70)


if __name__ == "__main__":
    main()
