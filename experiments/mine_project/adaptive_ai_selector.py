
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

import ai_reliability_guard as guard

NO_RELIABLE = guard.NONE


class AdaptiveAISelector:
    def __init__(self):
        if not guard.MODEL_PATH.is_file():
            raise FileNotFoundError(guard.MODEL_PATH)
        if not guard.DATA_PATH.is_file():
            raise FileNotFoundError(guard.DATA_PATH)

        self.data = joblib.load(guard.MODEL_PATH)
        experiments = pd.read_csv(guard.DATA_PATH)

        if len(experiments) != 50000:
            raise ValueError("Expected 50,000 experiment records")

        if not guard.REQUIRED.issubset(experiments.columns):
            raise ValueError("Training dataset columns are incomplete")

        self.thresholds = guard.build_thresholds(
            experiments,
            float(self.data["ber_threshold"]),
            0.5
        )

    def select(self, snr_db, noise_power):
        try:
            snr_db = float(snr_db)
            noise_power = float(noise_power)
        except (TypeError, ValueError):
            return NO_RELIABLE

        if not np.isfinite(snr_db):
            return NO_RELIABLE
        if not np.isfinite(noise_power) or noise_power <= 0:
            return NO_RELIABLE

        result = guard.predict(
            self.data,
            snr_db,
            noise_power,
            self.thresholds,
            0.65
        )

        print("AI prediction:", result["ai_prediction"])
        print("Guard decision:", result["selected"])
        print("Reason:", result["reason"])

        return result["selected"]


if __name__ == "__main__":
    ai = AdaptiveAISelector()
    print("Selected modulation:", ai.select(18, 0.016))
