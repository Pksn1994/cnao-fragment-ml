"""Plot validation confusion matrices as track counts and row percentages."""

import csv
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def main():
    # Load the saved model and its input names.
    saved = joblib.load("results/random_forest_v1/model.joblib")
    model = saved["model"]
    features = saved["features"]

    measurements = []
    charges = []

    # Use validation data only.
    with open("data/split_100000/validation.csv", newline="") as input_file:
        for row in csv.DictReader(input_file):
            measurements.append([float(row[name]) for name in features])
            charges.append(int(row["z_candidate"]))

    predictions = model.predict(np.array(measurements))

    labels = [1, 2, 3, 4, 5, 6]
    matrix = confusion_matrix(charges, predictions, labels=labels)

    # Divide each row by its track count to get percentages.
    row_totals = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(
        matrix * 100.0,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0
    )

    output_dir = Path("plots")
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, values, title, percent in [
        (axes[0], matrix, "Number of tracks", False),
        (axes[1], percentages, "Percentage within each true charge", True)
    ]:
        image = ax.imshow(
            values,
            cmap="Blues",
            vmin=0,
            vmax=100 if percent else None
        )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(range(6), labels=[f"Z={z}" for z in labels])
        ax.set_yticks(range(6), labels=[f"Z={z}" for z in labels])
        ax.set_xlabel("Predicted charge")
        ax.set_ylabel("Candidate MC true charge")
        ax.set_title(title)

        # Use white text on darker cells so the numbers stay readable.
        threshold = values.max() / 2
        for i in range(6):
            for j in range(6):
                text = f"{values[i, j]:.1f}%" if percent else str(values[i, j])
                ax.text(
                    j, i, text,
                    ha="center",
                    va="center",
                    color="white" if values[i, j] > threshold else "black",
                    fontsize=9
                )

    fig.suptitle("First Random Forest: validation confusion matrix")
    fig.text(
        0.5, 0.02,
        "Preliminary MC labels. Small rare-charge samples. Test set not used.",
        ha="center",
        fontsize=10
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])

    output_path = output_dir / "random_forest_validation_confusion.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"Plot saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
