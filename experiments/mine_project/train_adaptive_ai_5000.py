
from pathlib import Path
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==================================================
# CONFIGURATION
# ==================================================

FOLDER = Path(__file__).resolve().parent

DATASET = FOLDER / "adaptive_training_dataset_5000.csv"

LABEL_FILE = FOLDER / "adaptive_training_labels_5000.csv"

MODEL_FILE = FOLDER / "adaptive_modulation_model_5000.pkl"

VALIDATION_FILE = FOLDER / "ai_validation_results_5000.csv"

BER_THRESHOLD = 0.001

EXPECTED_RECORDS = 5000
EXPECTED_CONDITIONS = 100
EXPECTED_TRIALS = 10

PREVIOUS_ACCURACY = 78.0

MODULATIONS = {
    "BPSK": 1,
    "QPSK": 2,
    "8PSK": 3,
    "16QAM": 4,
    "64QAM": 6
}

FEATURES = [
    "estimated_snr_db",
    "estimated_noise_power"
]

CLASS_NAMES = [
    "BPSK",
    "QPSK",
    "8PSK",
    "16QAM",
    "64QAM",
    "NO_RELIABLE_MODULATION"
]


# ==================================================
# LOAD AND VERIFY DATASET
# ==================================================

print("=" * 70)
print(" IMPROVED AI TRAINING - 5000 EXPERIMENTS")
print("=" * 70)

df = pd.read_csv(DATASET)

print("Experimental records:", len(df))

if len(df) != EXPECTED_RECORDS:
    raise RuntimeError("Expected 5000 experimental records")

required_columns = FEATURES + [
    "configured_noise_voltage",
    "trial",
    "modulation",
    "ber"
]

if not set(required_columns).issubset(df.columns):
    raise RuntimeError("Dataset columns are missing")

if df[required_columns].isna().any().any():
    raise RuntimeError("Dataset contains missing values")

conditions = df["configured_noise_voltage"].nunique()

if conditions != EXPECTED_CONDITIONS:
    raise RuntimeError("Expected 100 channel conditions")

if df.duplicated([
    "configured_noise_voltage",
    "trial",
    "modulation"
]).any():
    raise RuntimeError("Duplicate experimental records")

print("Channel conditions:", conditions)
print("Trials per condition:", EXPECTED_TRIALS)
print("BER threshold:", BER_THRESHOLD)


# ==================================================
# GENERATE MODULATION LABELS
# ==================================================

training_rows = []

print("\n===== RELIABLE MODULATION SELECTION =====")

for noise, group in df.groupby(
    "configured_noise_voltage"
):

    if set(group["trial"]) != set(
        range(1, EXPECTED_TRIALS + 1)
    ):
        raise RuntimeError(
            f"Invalid trials at noise {noise}"
        )

    reliable = []

    for modulation, bits in MODULATIONS.items():

        results = group[
            group["modulation"] == modulation
        ]

        if len(results) != EXPECTED_TRIALS:
            raise RuntimeError(
                f"Incomplete records: {noise}, {modulation}"
            )

        # All 10 trials must satisfy BER threshold

        if results["ber"].max() <= BER_THRESHOLD:

            reliable.append(modulation)

    # Select fastest qualifying modulation

    if reliable:

        selected = max(
            reliable,
            key=lambda m: MODULATIONS[m]
        )

    else:

        selected = "NO_RELIABLE_MODULATION"

    for trial, trial_data in group.groupby("trial"):

        training_rows.append({

            "channel_condition": noise,

            "trial": trial,

            "estimated_snr_db":
                trial_data["estimated_snr_db"].mean(),

            "estimated_noise_power":
                trial_data["estimated_noise_power"].mean(),

            "selected_modulation": selected

        })

    print(
        f"Noise={noise:.3f} | "
        f"SNR={group['estimated_snr_db'].mean():6.2f} dB | "
        f"Selected={selected}"
    )

labels = pd.DataFrame(training_rows)

labels.to_csv(LABEL_FILE, index=False)


# ==================================================
# PREPARE TRAINING DATA
# ==================================================

X = labels[FEATURES]

y = labels["selected_modulation"]

groups = labels["channel_condition"]

print("\n===== AI TRAINING DATA SUMMARY =====")

print("Total labelled samples:", len(labels))

print("\nClass distribution:")

print(
    y.value_counts().reindex(
        CLASS_NAMES,
        fill_value=0
    )
)

print("\nDistinct channel conditions per modulation:")

print(
    labels.groupby("selected_modulation")[
        "channel_condition"
    ].nunique().reindex(
        CLASS_NAMES,
        fill_value=0
    )
)


# ==================================================
# VALIDATION ON UNSEEN CHANNEL CONDITIONS
# ==================================================

validation = LeaveOneGroupOut()

actual = []
predicted = []
validation_rows = []

print("\n===== AI VALIDATION STARTED =====")

for fold, (train_index, test_index) in enumerate(
    validation.split(X, y, groups),
    start=1
):

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    model = DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    actual.extend(y_test.tolist())
    predicted.extend(predictions.tolist())

    for row_index, prediction in zip(
        test_index, predictions
    ):

        row = labels.iloc[row_index].to_dict()

        row["predicted_modulation"] = prediction

        row["correct_prediction"] = (
            prediction == row["selected_modulation"]
        )

        validation_rows.append(row)

    if fold % 10 == 0:

        print(
            f"Validation progress: "
            f"{fold}/{conditions}"
        )


# ==================================================
# CALCULATE ACCURACY
# ==================================================

accuracy = accuracy_score(
    actual,
    predicted
)

accuracy_percent = accuracy * 100

print("\n===== AI VALIDATION RESULTS =====")

print(f"Accuracy: {accuracy_percent:.2f}%")

print("\nClassification report:")

print(
    classification_report(
        actual,
        predicted,
        labels=CLASS_NAMES,
        zero_division=0
    )
)


# ==================================================
# CONFUSION MATRIX
# ==================================================

matrix = confusion_matrix(
    actual,
    predicted,
    labels=CLASS_NAMES
)

print("\n===== CONFUSION MATRIX =====")

matrix_df = pd.DataFrame(
    matrix,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

print(matrix_df.to_string())


# ==================================================
# SPECIAL ANALYSIS FOR 8PSK
# ==================================================

psk8_index = CLASS_NAMES.index("8PSK")

total_8psk = int(
    matrix[psk8_index].sum()
)

correct_8psk = int(
    matrix[psk8_index, psk8_index]
)

print("\n===== 8PSK PERFORMANCE =====")

print("Total 8PSK samples:", total_8psk)
print("Correct predictions:", correct_8psk)

if total_8psk > 0:

    psk8_accuracy = (
        correct_8psk / total_8psk
    ) * 100

    print(
        f"8PSK recall: {psk8_accuracy:.2f}%"
    )

else:

    print("No qualifying 8PSK samples found")


# ==================================================
# CHECK UNSAFE MODULATION PREDICTIONS
# ==================================================

unsafe_predictions = 0

for row in validation_rows:

    prediction = row["predicted_modulation"]

    if prediction == "NO_RELIABLE_MODULATION":
        continue

    condition_results = df[
        (
            df["configured_noise_voltage"]
            == row["channel_condition"]
        )
        &
        (
            df["modulation"] == prediction
        )
    ]

    if condition_results["ber"].max() > BER_THRESHOLD:

        unsafe_predictions += 1

print("\n===== RELIABILITY ANALYSIS =====")

print(
    "Predictions violating BER requirement:",
    unsafe_predictions
)

print(
    f"Violation rate: "
    f"{unsafe_predictions / len(labels) * 100:.2f}%"
)


# ==================================================
# TRAIN FINAL AI MODEL
# ==================================================

final_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

final_model.fit(X, y)


# ==================================================
# SAVE TRAINED AI MODEL
# ==================================================

joblib.dump({

    "model": final_model,

    "features": FEATURES,

    "ber_threshold": BER_THRESHOLD,

    "training_records": len(df),

    "labelled_samples": len(labels),

    "validation_accuracy": accuracy_percent,

    "minimum_snr_db":
        float(X["estimated_snr_db"].min()),

    "maximum_snr_db":
        float(X["estimated_snr_db"].max())

}, MODEL_FILE)

pd.DataFrame(
    validation_rows
).to_csv(
    VALIDATION_FILE,
    index=False
)


# ==================================================
# COMPARE OLD AND NEW AI MODELS
# ==================================================

improvement = (
    accuracy_percent - PREVIOUS_ACCURACY
)

print("\n" + "=" * 70)
print(" AI MODEL TRAINING COMPLETED")
print("=" * 70)

print("Experimental records:", len(df))
print("Labelled samples:", len(labels))

print(
    f"Previous accuracy: "
    f"{PREVIOUS_ACCURACY:.2f}%"
)

print(
    f"New validation accuracy: "
    f"{accuracy_percent:.2f}%"
)

print(
    f"Accuracy change: "
    f"{improvement:+.2f} percentage points"
)

print(
    f"BER requirement violations: "
    f"{unsafe_predictions}"
)

print("\nLabels saved:", LABEL_FILE)
print("AI model saved:", MODEL_FILE)
print("Validation saved:", VALIDATION_FILE)

print("=" * 70)
