
from pathlib import Path
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# ==========================================
# CONFIGURATION
# ==========================================

FOLDER = Path(__file__).resolve().parent

DATASET = FOLDER / "adaptive_training_dataset.csv"

LABEL_FILE = FOLDER / "adaptive_training_labels.csv"

MODEL_FILE = FOLDER / "adaptive_modulation_model.pkl"

BER_THRESHOLD = 0.001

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

# ==========================================
# LOAD EXPERIMENTAL DATASET
# ==========================================

print("=" * 65)
print(" AI TRAINING FOR ADAPTIVE MODULATION")
print("=" * 65)

df = pd.read_csv(DATASET)

print("Experimental records:", len(df))

if len(df) != 500:
    raise RuntimeError(
        "Expected 500 experimental records"
    )

# ==========================================
# GENERATE RELIABLE MODULATION LABELS
# ==========================================

training_rows = []

for noise, group in df.groupby(
    "configured_noise_voltage"
):

    reliable = []

    for modulation, bits in MODULATIONS.items():

        results = group[
            group["modulation"] == modulation
        ]

        # Require all five trials to pass
        if (
            len(results) == 5
            and results["ber"].max() <= BER_THRESHOLD
        ):
            reliable.append(modulation)

    # Choose fastest reliable modulation
    if reliable:

        selected = max(
            reliable,
            key=lambda m: MODULATIONS[m]
        )

    else:

        selected = "NO_RELIABLE_MODULATION"

    # Each trial has one measured channel estimate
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

# ==========================================
# PREPARE AI INPUTS AND OUTPUTS
# ==========================================

X = labels[FEATURES]

y = labels["selected_modulation"]

groups = labels["channel_condition"]

print("\n===== TRAINING DATA SUMMARY =====")

print("Total labelled samples:", len(labels))

print("\nClass distribution:")

print(y.value_counts())

# ==========================================
# VALIDATE AI ON UNSEEN CHANNEL CONDITIONS
# ==========================================

validation = LeaveOneGroupOut()

actual = []
predicted = []

for train_index, test_index in validation.split(
    X, y, groups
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

# ==========================================
# EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(actual, predicted)

class_names = sorted(y.unique())

print("\n===== AI VALIDATION RESULTS =====")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification report:")

print(
    classification_report(
        actual,
        predicted,
        labels=class_names,
        zero_division=0
    )
)

print("\nConfusion matrix:")

matrix = confusion_matrix(
    actual,
    predicted,
    labels=class_names
)

print(
    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    )
)

# ==========================================
# TRAIN FINAL AI MODEL
# ==========================================

final_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

final_model.fit(X, y)

# ==========================================
# SAVE TRAINED MODEL
# ==========================================

joblib.dump({

    "model": final_model,

    "features": FEATURES,

    "ber_threshold": BER_THRESHOLD,

    "minimum_snr_db":
        float(X["estimated_snr_db"].min()),

    "maximum_snr_db":
        float(X["estimated_snr_db"].max())

}, MODEL_FILE)

print("\n" + "=" * 65)

print(" AI MODEL TRAINING COMPLETED")

print("=" * 65)

print("Experimental records:", len(df))

print("Labelled samples:", len(labels))

print(f"Validation accuracy: {accuracy * 100:.2f}%")

print("Labels saved:", LABEL_FILE)

print("AI model saved:", MODEL_FILE)
