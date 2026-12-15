"""Compare recall and purity below 2 degrees and at larger angles.

Use the saved Random Forest and baseline calibration on validation tracks.
Requires the revised bethe_bloch_baseline_1m.py. The test set is not used.
"""
import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bethe_bloch_baseline_1m import (
    calculate_charge,
    classify_charge,
    tof_correction_ns,
)


def main():
    # Read the validation tracks and load the saved model.
    with open('data/split_1000000/validation.csv', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('Validation file is empty')
    saved = joblib.load('results/random_forest_1m/model.joblib')
    features = np.array([[float(r[f]) for f in saved['features']] for r in rows])
    rf = saved['model'].predict(features).astype(int)
    truth = np.array([int(r['z_candidate']) for r in rows])
    calibration = json.loads(Path('results/bethe_bloch_1m/calibration.json').read_text())
    if tof_correction_ns != calibration['tof_correction_ns']:
        raise ValueError('Timing corrections differ')
    peaks = {int(z): (p['mean'], p['sigma']) for z, p in calibration['peaks'].items()}
    scale = math.sqrt(calibration['energy_scale'])
    width = calibration['window_sigma']
    # Use the same charge calculation and windows as the baseline.
    physics = []
    for row in rows:
        charge = calculate_charge(row)
        prediction = classify_charge(charge, peaks, scale, width)
        physics.append(prediction)
    physics = np.array(physics)

    # Follow the angle conversion used in the C++ analysis.
    angles = np.degrees([float(row["theta_stored"]) for row in rows])
    if not np.all(np.isfinite(angles)) or np.any(angles < 0):
        raise ValueError("Angles must be finite and nonnegative")
    masks = [("Below 2 degrees", angles < 2),
             ("2 degrees or above", angles >= 2)]
    records = []
    lines = ["Exploratory validation comparison versus reconstructed angle",
             "Stored theta treated as radians, following MyAnalysis.C.",
             "Recall includes unclassified tracks in its true-charge denominator.",
             "Purity uses predicted-charge tracks in the SAME reconstructed-angle bin.",
             "Point estimates and counts only. Uncertainty intervals are not shown.",
             "Small denominators cannot establish reliable performance.", ""]
    methods = [("Bethe-Bloch", physics), ("Random Forest", rf)]
    # Count correct, true and predicted tracks in each angle bin.
    for bin_name, mask in masks:
        lines.append(bin_name)
        for name, prediction in methods:
            for z in range(1, 7):
                n_true = int(np.sum(mask & (truth == z)))
                n_pred = int(np.sum(mask & (prediction == z)))
                correct = int(np.sum(mask & (truth == z) & (prediction == z)))
                recall = correct / n_true if n_true else float("nan")
                purity = correct / n_pred if n_pred else float("nan")
                records.append(dict(angle_bin=bin_name, method=name, z=z,
                                    true_tracks=n_true, predicted_tracks=n_pred,
                                    correct_tracks=correct, recall=recall, purity=purity))
                rec_text = f"{100*recall:.2f}%" if n_true else "N/A"
                pur_text = f"{100*purity:.2f}%" if n_pred else "N/A"
                lines.append(f"  {name}, Z={z}: recall {correct}/{n_true} ({rec_text}); purity {correct}/{n_pred} ({pur_text})")
        lines.append("")

    output = Path("results/angle_comparison_validation_1m")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # Plot the percentages and show the counts beside each point.
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharey=True)
    colors = ["#2166ac", "#b35806"]
    for row_index, (bin_name, _) in enumerate(masks):
        for column, metric in enumerate(["recall", "purity"]):
            ax = axes[row_index, column]
            for method_index, (name, _) in enumerate(methods):
                subset = [r for r in records if r["angle_bin"] == bin_name and r["method"] == name]
                x = np.arange(1, 7) + (-0.12 if method_index == 0 else 0.12)
                values = np.array([r[metric] for r in subset]) * 100
                ax.plot(x, values, linestyle="none", marker="o" if method_index == 0 else "s",
                        color=colors[method_index], label=name)
                for xpos, value, record in zip(x, values, subset):
                    denominator = record["true_tracks"] if metric == "recall" else record["predicted_tracks"]
                    label = f"{record['correct_tracks']}/{denominator}" if denominator else "N/A"
                    y = value if np.isfinite(value) else 0
                    # Move the labels apart so they do not overlap.
                    ax.annotate(label, (xpos, y), xytext=(0, 9 if method_index == 0 else -16),
                                textcoords="offset points", ha="center", fontsize=8,
                                color=colors[method_index])
            ax.set_title(f"{bin_name}: {metric.capitalize()}")
            ax.set_xticks(range(1, 7), [f"Z={z}" for z in range(1, 7)])
            ax.set_ylim(-12, 118)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_ylabel(f"{metric.capitalize()} (%)")
            ax.grid(axis="y", alpha=0.25)
            ax.legend(loc="lower left", fontsize=9)
    fig.suptitle("Bethe-Bloch and Random Forest: 1M sample angle comparison", fontsize=15)
    fig.text(0.5, 0.025,
             "Labels: correct / denominator. N/A means no denominator, not zero performance. No uncertainty intervals shown.\n"
             "Reconstructed angle, assuming stored radians. Provisional MC labels. Small samples. Test set unused.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    Path("plots").mkdir(exist_ok=True)
    plot_path = Path("plots/angle_comparison_validation_1m.png")
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    report = "\n".join(lines) + "\nNo test data were opened. No model or calibration was fitted.\n"
    (output / "report.txt").write_text(report)
    print(report)
    print(f"Plot saved: {plot_path}")
    print(f"Counts and report saved: {output}")


if __name__ == "__main__":
    main()
