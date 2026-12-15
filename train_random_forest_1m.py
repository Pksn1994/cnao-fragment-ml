"""Train the same Random Forest settings on the one-million-event sample."""

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

features = [
    "de1_raw",
    "de2_raw",
    "tof_stored",
    "length_stored"
]
labels = [1, 2, 3, 4, 5, 6]


def load_data(path):
    measurements = []
    charges = []
    events = set()

    with path.open(newline="") as input_file:
        for row in csv.DictReader(input_file):
            measurements.append([float(row[name]) for name in features])
            charges.append(int(row["z_candidate"]))
            events.add((row["source_file"], int(row["entry"])))

    return np.array(measurements), np.array(charges), events


def main():
    data_dir = Path("data/split_1000000")
    x_train, y_train, train_events = load_data(data_dir / "train.csv")
    x_val, y_val, val_events = load_data(data_dir / "validation.csv")

    if train_events & val_events:
        raise RuntimeError("Training and validation events overlap")

    if not np.isfinite(x_train).all() or not np.isfinite(x_val).all():
        raise RuntimeError("Nonfinite input measurements")

    if set(y_train) != set(labels):
        raise RuntimeError("Training data must contain all six charges")

    output_dir = Path("results/random_forest_1m")
    output_dir.mkdir(parents=True, exist_ok=False)

    # Give rare charges more weight during training.
    # Keep the settings from the 100k study for this first comparison.
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=2
    )

    print(f"Training tracks: {len(y_train)}")
    print(f"Validation tracks: {len(y_val)}")
    print("Training Random Forest...", flush=True)

    model.fit(x_train, y_train)
    predictions = model.predict(x_val)

    report = classification_report(
        y_val,
        predictions,
        labels=labels,
        target_names=[f"Z={z}" for z in labels],
        digits=4,
        zero_division=0
    )
    matrix = confusion_matrix(y_val, predictions, labels=labels)

    # Compare with always predicting the most common charge in training.
    majority_charge = int(
        max(labels, key=lambda z: np.count_nonzero(y_train == z))
    )
    majority_accuracy = np.mean(y_val == majority_charge)

    summary = (
        "Random Forest: one-million-event validation results\n"
        f"Inputs: {', '.join(features)}\n"
        f"Training tracks: {len(y_train)}\n"
        f"Validation tracks: {len(y_val)}\n"
        f"Always predicting Z={majority_charge}: "
        f"validation accuracy = {majority_accuracy:.4f}\n\n"
        f"{report}\n"
        "Confusion matrix: rows = candidate truth, columns = prediction\n"
        f"Charge order: {labels}\n{matrix}\n\n"
        "Preliminary results using provisional MC labels.\n"
        "Recall here describes selected tracks, not total detector efficiency.\n"
        "The test set was not loaded.\n"
    )

    print(summary)
    (output_dir / "validation_report.txt").write_text(summary)

    joblib.dump(
        {"model": model, "features": features},
        output_dir / "model.joblib"
    )

    print(f"Report and model saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
