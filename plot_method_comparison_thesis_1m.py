"""Plot both confusion matrices from the saved validation report."""

import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_matrix(report, method):
    # Each method has six true-charge rows and seven prediction columns.
    section = report.split(f"\n{method}\n", 1)[1]
    matrix_text = section.split("[[", 1)[1].split("]]", 1)[0]

    numbers = [
        int(value) for value in re.findall(r"\d+", matrix_text)
    ]

    if len(numbers) != 42:
        raise RuntimeError(f"Unexpected matrix size for {method}")

    return np.array(numbers).reshape(6, 7)


def main():
    report_path = Path("results/bethe_bloch_thesis_1m/validation_report.txt")
    output_path = Path("plots/method_comparison_thesis_1m.png")

    report = report_path.read_text()
    methods = ["Thesis-settings Bethe-Bloch", "Random Forest"]
    matrices = [read_matrix(report, name) for name in methods]

    # Both matrices must describe the same number of tracks per true charge.
    if not np.array_equal(
        matrices[0].sum(axis=1), matrices[1].sum(axis=1)
    ):
        raise RuntimeError("The methods have different charge counts")

    support = matrices[0].sum(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, method, matrix in zip(axes, methods, matrices):
        percentages = np.divide(
            100.0 * matrix,
            support[:, None],
            out=np.zeros_like(matrix, dtype=float),
            where=support[:, None] > 0,
        )

        image = ax.imshow(
            percentages,
            cmap="Blues",
            vmin=0,
            vmax=100,
            aspect="auto",
        )

        ax.set_xticks(range(7))
        ax.set_xticklabels(
            ["Unclassified"] + [f"Z={z}" for z in range(1, 7)],
            rotation=30,
            ha="right",
        )

        ax.set_yticks(range(6))
        ax.set_yticklabels([
            f"Z={z} (N={support[z - 1]})"
            for z in range(1, 7)
        ])

        ax.set_xlabel("Predicted charge")
        ax.set_ylabel("Candidate MC true charge")
        ax.set_title(method)

        # Show both the percentage and track count in each cell.
        for row in range(6):
            for column in range(7):
                percent = percentages[row, column]
                count = matrix[row, column]

                ax.text(
                    column,
                    row,
                    f"{percent:.1f}%\n({count})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if percent > 50 else "black",
                )

        fig.colorbar(
            image,
            ax=ax,
            label="Percentage within each candidate true charge",
            fraction=0.046,
            pad=0.04,
        )

    fig.suptitle("Thesis-settings Bethe-Bloch and Random Forest: 1M validation")
    fig.text(
        0.5,
        0.025,
        "Same validation tracks. Provisional MC labels. "
        "Thesis baseline uses a 2.78 ns ToF correction. Test set not used.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"Plot saved: {output_path.resolve()}")
    print("Values were read from the saved validation report.")
    print("No models were trained and the test set was not loaded.")


if __name__ == "__main__":
    main()
