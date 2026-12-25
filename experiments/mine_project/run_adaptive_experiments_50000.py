
from pathlib import Path
import csv
import time
import numpy as np

from run_adaptive_experiments import (
    measure_snr,
    measure_ber,
    MODULATIONS,
    NUM_BITS
)

# ==================================================
# EXPERIMENT CONFIGURATION
# ==================================================

FOLDER = Path(__file__).resolve().parent

OUTPUT = FOLDER / "adaptive_training_dataset_50000.csv"

NOISE_LEVELS = np.linspace(0.001, 0.500, 500)

TRIALS = 20

TOTAL_EXPERIMENTS = (
    len(NOISE_LEVELS)
    * TRIALS
    * len(MODULATIONS)
)

COLUMNS = [
    "trial",
    "modulation",
    "bits_per_symbol",
    "configured_noise_voltage",
    "estimated_snr_db",
    "estimated_noise_power",
    "bit_errors",
    "compared_bits",
    "ber"
]


# ==================================================
# CHECK PREVIOUSLY COMPLETED EXPERIMENTS
# ==================================================

def load_completed():

    completed = set()

    if OUTPUT.exists() and OUTPUT.stat().st_size > 0:

        with OUTPUT.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames != COLUMNS:
                raise RuntimeError(
                    "Existing CSV has incorrect columns"
                )

            for row in reader:

                if any(
                    row.get(column) in (None, "")
                    for column in COLUMNS
                ):
                    raise RuntimeError(
                        "Incomplete CSV record detected"
                    )

                key = (
                    round(
                        float(row["configured_noise_voltage"]),
                        6
                    ),
                    int(row["trial"]),
                    row["modulation"]
                )

                if key in completed:
                    raise RuntimeError(
                        "Duplicate experimental record"
                    )

                completed.add(key)

    return completed


# ==================================================
# MAIN EXPERIMENT PROGRAM
# ==================================================

def main():

    start_time = time.time()

    completed_records = load_completed()

    initial_completed = len(completed_records)

    completed = initial_completed

    print("=" * 75)
    print(" LARGE SCALE SDR AI TRAINING DATASET GENERATION")
    print("=" * 75)

    print("Modulations          :", len(MODULATIONS))
    print("Channel conditions   :", len(NOISE_LEVELS))
    print("Minimum noise        :", NOISE_LEVELS[0])
    print("Maximum noise        :", NOISE_LEVELS[-1])
    print("Trials per condition :", TRIALS)
    print("Bits per experiment  :", NUM_BITS)
    print("Total experiments    :", TOTAL_EXPERIMENTS)
    print("Already completed    :", initial_completed)

    print(
        "Remaining experiments:",
        TOTAL_EXPERIMENTS - initial_completed
    )

    print("=" * 75)

    write_header = (
        not OUTPUT.exists()
        or OUTPUT.stat().st_size == 0
    )

    try:

        with OUTPUT.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            if write_header:

                writer.writerow(COLUMNS)
                file.flush()

            # Test all 500 channel conditions

            for condition, noise in enumerate(NOISE_LEVELS):

                noise = round(float(noise), 6)

                for trial in range(1, TRIALS + 1):

                    # Identify unfinished modulations

                    pending = [
                        (modulation, k)

                        for modulation, k in MODULATIONS.items()

                        if (
                            noise,
                            trial,
                            modulation
                        ) not in completed_records
                    ]

                    if not pending:
                        continue

                    # New independent seed range

                    seed = (
                        1000000
                        + condition * 100
                        + trial
                    )

                    # Automatically estimate SNR and noise

                    snr, noise_power = measure_snr(
                        noise,
                        seed
                    )

                    # Test remaining modulation techniques

                    for modulation, k in pending:

                        ber, errors, compared = measure_ber(
                            k,
                            noise,
                            seed + 100000
                        )

                        writer.writerow([
                            trial,
                            modulation,
                            k,
                            noise,
                            snr,
                            noise_power,
                            errors,
                            compared,
                            ber
                        ])

                        file.flush()

                        completed_records.add((
                            noise,
                            trial,
                            modulation
                        ))

                        completed += 1

                        # Calculate execution progress

                        elapsed = time.time() - start_time

                        session_completed = (
                            completed - initial_completed
                        )

                        remaining_seconds = (
                            elapsed / session_completed
                        ) * (
                            TOTAL_EXPERIMENTS - completed
                        )

                        progress = (
                            completed / TOTAL_EXPERIMENTS
                        ) * 100

                        print(
                            f"[{completed:05d}/{TOTAL_EXPERIMENTS}] "
                            f"{modulation:6s} | "
                            f"Noise={noise:.3f} | "
                            f"SNR={snr:6.2f} dB | "
                            f"BER={ber:.8f} | "
                            f"Progress={progress:.2f}% | "
                            f"Remaining={remaining_seconds / 60:.1f} min",
                            flush=True
                        )

    except KeyboardInterrupt:

        print("\n" + "=" * 75)
        print(" EXPERIMENT PAUSED")
        print("=" * 75)

        print("Completed experiments:", completed)
        print("Saved dataset:", OUTPUT)
        print("Run the same command to resume.")

        return

    # ==================================================
    # FINAL EXPERIMENT SUMMARY
    # ==================================================

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 75)
    print(" DATASET GENERATION COMPLETED")
    print("=" * 75)

    print("Completed experiments :", completed)
    print("Expected experiments  :", TOTAL_EXPERIMENTS)
    print("Channel conditions    :", len(NOISE_LEVELS))
    print("Trials per condition  :", TRIALS)

    print(
        "Total generated bits  :",
        completed * NUM_BITS
    )

    print(
        "New experiments       :",
        completed - initial_completed
    )

    print(
        f"Session execution time: "
        f"{elapsed_time / 60:.2f} minutes"
    )

    print("Dataset saved         :", OUTPUT)

    if completed == TOTAL_EXPERIMENTS:

        print(
            "\nSUCCESS: All 50000 experiments completed."
        )

    else:

        print("\nWARNING: Dataset is incomplete.")

    print("=" * 75)


if __name__ == "__main__":
    main()
