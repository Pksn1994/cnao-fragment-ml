import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import ROOT
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


train_path = Path("data/split_1000000/train.csv")

# Use the correction from MyAnalysis.C.
# Its meaning for this dataset still needs checking.
tof_correction_ns = 2.78

# Use the same constants as the C++ analysis.
c_cm_per_ns = 29.9792458
K = 0.307
rho = 1.023
thickness_cm = 0.6
material_z_over_a = 0.5417
electron_mass_mev = 0.511
excitation_energy_mev = 64.7e-6


def calculate_charge(row):
    de = float(row["de1_raw"]) + float(row["de2_raw"])
    tof = float(row["tof_stored"]) - tof_correction_ns
    length = float(row["length_stored"])

    if not all(math.isfinite(x) for x in [de, tof, length]):
        return None

    if de <= 0 or tof <= 0 or length <= 0:
        return None

    beta = length / (c_cm_per_ns * tof)
    if not 0 < beta < 1:
        return None

    gamma_squared = 1.0 / (1.0 - beta * beta)

    w_max = (
        2.0 * electron_mass_mev
        * beta * beta * gamma_squared
    )

    argument = (
        2.0 * electron_mass_mev
        * beta * beta * gamma_squared * w_max
        / excitation_energy_mev**2
    )

    if argument <= 0:
        return None

    bracket = 0.5 * math.log(argument) - beta * beta
    if bracket <= 0:
        return None

    # Calculate charge before applying the energy calibration.
    dedx = de / (rho * thickness_cm)

    charge_squared = (
        dedx * beta * beta
        / (K * material_z_over_a * bracket)
    )

    if not math.isfinite(charge_squared) or charge_squared <= 0:
        return None

    return math.sqrt(charge_squared)


def classify_charge(charge, peaks, charge_scale, window_sigma):
    if charge is None:
        return 0

    charge *= charge_scale
    accepted = []

    for z, (mean, sigma) in peaks.items():
        if abs(charge - mean) <= window_sigma * sigma:
            accepted.append(z)

    if not accepted:
        return 0

    # If windows overlap, choose the nearest mean, as in MyChargeComparison.C.
    return min(
        accepted,
        key=lambda z: abs(charge - peaks[z][0]),
    )


def main(output_folder, plot_file):
    output_dir = Path(output_folder)
    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} already exists. Choose a new --output-dir to keep the old results."
        )

    charges = {z: [] for z in range(1, 7)}
    invalid = Counter()
    total = Counter()

    with train_path.open(newline="") as handle:
        reader = csv.DictReader(handle)

        for row in reader:
            z = int(row["z_candidate"])
            total[z] += 1

            charge = calculate_charge(row)

            if charge is None:
                invalid[z] += 1
            else:
                charges[z].append(charge)


    print("Bethe-Bloch: initial training charge estimates")
    print(f"ToF correction assumed: {tof_correction_ns} ns")
    print("Energy scale: 1.0, not calibrated")
    print("Length assumed in cm and corrected ToF in ns.")
    print("Energy-loss units follow the existing code assumption.")
    print()
    print("Z | total | valid | invalid | 1% | median | 99%")

    for z in range(1, 7):
        values = np.array(charges[z])

        if len(values) == 0:
            print(f"{z} | {total[z]} | 0 | {invalid[z]} | no valid values")
            continue

        low, median, high = np.percentile(values, [1, 50, 99])

        print(
            f"{z} | {total[z]} | {len(values)} | {invalid[z]} | "
            f"{low:.4f} | {median:.4f} | {high:.4f}"
        )

    print()
    print("Training data only. Validation and test files were not loaded.")
    print("These estimates have not yet been calibrated or classified.")


    ROOT.gROOT.SetBatch(True)

    plot_path = Path(plot_file)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    # Store these objects so Python does not delete them early.
    root_objects = []

    print("\nInitial Gaussian fits, before energy calibration")
    print("Z | tracks in fit range | fitted mean | fitted sigma | status")

    for z, ax in zip(range(1, 7), axes.flat):
        values = np.array(charges[z])

        # Use the Z +/- 0.7 fit range from MyChargeComparison.C.
        low = max(0.0, z - 0.7)
        high = z + 0.7
        core = values[(values >= low) & (values <= high)]

        edges = np.linspace(low, high, 29)
        ax.hist(values, bins=edges, histtype="step", color="black")
        ax.set_title(f"Candidate Z = {z}, N = {len(values)}")
        ax.set_xlabel("Charge estimate before calibration")
        ax.set_ylabel("Training tracks")

        if len(core) < 50:
            print(f"{z} | {len(core)} | not fitted: too few tracks")
            continue

        hist = ROOT.TH1D(
            f"training_charge_z{z}", "", 28, low, high
        )
        hist.SetDirectory(0)

        for value in values:
            hist.Fill(float(value))

        mean_start = float(np.median(core))
        q16, q84 = np.percentile(core, [16, 84])
        sigma_start = max(0.03, float((q84 - q16) / 2))

        fit = ROOT.TF1(f"training_fit_z{z}", "gaus", low, high)
        fit.SetParameters(hist.GetMaximum(), mean_start, sigma_start)
        fit.SetParLimits(0, 0.0, max(10.0, 10 * hist.GetMaximum()))
        fit.SetParLimits(1, low, high)
        fit.SetParLimits(2, 0.005, 0.7)

        # Use a likelihood fit because some charge samples are small.
        # Empty bins are included in this fit.
        result = hist.Fit(fit, "LQRS0")
        status = int(result)

        mean = float(fit.GetParameter(1))
        sigma = float(fit.GetParameter(2))

        print(
            f"{z} | {len(core)} | {mean:.5f} | "
            f"{sigma:.5f} | {status}"
        )

        if status == 0:
            x = np.linspace(low, high, 300)
            y = np.array([fit.Eval(float(point)) for point in x])
            ax.plot(x, y, color="tab:red", label="Gaussian fit")
            ax.legend(fontsize=8)
        else:
            ax.text(
                0.05, 0.9, "Fit needs review",
                transform=ax.transAxes, color="tab:red"
            )

        root_objects.extend([hist, fit, result])

    fig.suptitle("Bethe-Bloch charge estimates: training data")
    fig.text(
        0.5, 0.02,
        "Before energy calibration. Assumed ToF correction: 2.78 ns. "
        "Candidate MC labels.",
        ha="center", fontsize=9
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)

    print(f"\nPlot saved: {plot_path.resolve()}")
    print("Fit status 0 means the optimiser converged.")
    print("The plot still needs inspection before accepting the fits.")
    print("Validation and test data were not loaded.")



    # Collect the mean and width from each training fit.
    training_fits = {}

    for index in range(0, len(root_objects), 3):
        fit = root_objects[index + 1]
        result = root_objects[index + 2]
        z = int(fit.GetName().split("_z")[-1])

        mean = float(fit.GetParameter(1))
        sigma = float(fit.GetParameter(2))

        if (
            int(result) != 0
            or not math.isfinite(mean)
            or not math.isfinite(sigma)
            or mean <= 0
            or not 0.0051 < sigma < 0.699
        ):
            raise RuntimeError(f"Training fit for Z={z} needs review")

        training_fits[z] = (mean, sigma)

    if set(training_fits) != set(range(1, 7)):
        raise RuntimeError("A valid training fit is needed for every charge")


    # For six sorted values, choose the fourth, as in MyChargeComparison.C.
    scale_factors = sorted(
        (z / training_fits[z][0]) ** 2
        for z in range(1, 7)
    )
    energy_scale = scale_factors[len(scale_factors) // 2]
    charge_scale = math.sqrt(energy_scale)

    # Charge changes by the square root of the energy scale.
    # Scale the fitted means and widths here, without fitting again.
    peaks = {
        z: (
            training_fits[z][0] * charge_scale,
            training_fits[z][1] * charge_scale,
        )
        for z in range(1, 7)
    }

    window_sigma = 4.0


    validation_path = Path("data/split_1000000/validation.csv")

    with train_path.open(newline="") as handle:
        train_events = {
            (row["source_file"], int(row["entry"]))
            for row in csv.DictReader(handle)
        }

    with validation_path.open(newline="") as handle:
        validation_rows = list(csv.DictReader(handle))

    validation_events = {
        (row["source_file"], int(row["entry"]))
        for row in validation_rows
    }

    if train_events & validation_events:
        raise RuntimeError("Training and validation events overlap")

    truth = np.array([
        int(row["z_candidate"]) for row in validation_rows
    ])

    baseline_prediction = np.array([
        classify_charge(calculate_charge(row), peaks, charge_scale, window_sigma)
        for row in validation_rows
    ])

    # Use the saved Random Forest to predict the same validation tracks.
    saved_rf = joblib.load(
        "results/random_forest_1m/model.joblib"
    )
    rf_inputs = np.array([
        [float(row[name]) for name in saved_rf["features"]]
        for row in validation_rows
    ])
    rf_prediction = saved_rf["model"].predict(rf_inputs)

    labels = list(range(1, 7))
    lines = [
        "Bethe-Bloch baseline: one-million-event validation results",
        f"Validation tracks: {len(truth)}",
        f"Assumed ToF correction: {tof_correction_ns} ns",
        f"Training-derived energy scale: {energy_scale:.6f}",
        f"Charge windows: mean +/- {window_sigma} sigma",
        "Overlapping windows: closest mean in absolute charge distance.",
        "Prediction 0 means unclassified.",
        "",
        "Calibrated training peaks: Z | mean | sigma",
    ]

    for z, (mean, sigma) in peaks.items():
        lines.append(f"{z} | {mean:.5f} | {sigma:.5f}")

    for name, prediction in [
        ("Bethe-Bloch", baseline_prediction),
        ("Random Forest", rf_prediction),
    ]:
        lines.extend([
            "",
            name,
            f"Accuracy on all validation tracks: "
            f"{accuracy_score(truth, prediction):.6f}",
            f"Macro-F1 for Z=1-6: "
            f"{f1_score(truth, prediction, labels=labels, average='macro', zero_division=0):.6f}",
            f"Unclassified tracks: {np.count_nonzero(prediction == 0)}",
            classification_report(
                truth,
                prediction,
                labels=labels,
                target_names=[f"Z={z}" for z in labels],
                digits=4,
                zero_division=0,
            ),
            "Confusion matrix: rows = candidate truth Z=1-6",
            "Columns = unclassified, Z=1, Z=2, Z=3, Z=4, Z=5, Z=6",
            str(confusion_matrix(
                truth, prediction, labels=[0] + labels
            )[1:, :]),
        ])

    lines.extend([
        "",
        "Calibration and windows use training data only.",
        "Adapted fits: minimum 50 tracks and 28 bins per fit range.",
        "The test set was not loaded.",
        "Candidate MC labels and timing conventions remain provisional.",
        "Recall applies to selected tracks, not total detector efficiency.",
    ])

    output_dir.mkdir(parents=True, exist_ok=False)

    report = "\n".join(lines)
    (output_dir / "validation_report.txt").write_text(report + "\n")

    calibration = {
        "tof_correction_ns": tof_correction_ns,
        "energy_scale": energy_scale,
        "window_sigma": window_sigma,
        "peaks": {
            str(z): {"mean": mean, "sigma": sigma}
            for z, (mean, sigma) in peaks.items()
        },
        "overlap_rule": "closest accepted mean by absolute distance",
    }

    (output_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n"
    )

    print("\n" + report)
    print(f"\nResults saved: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the adapted Bethe-Bloch baseline.")
    parser.add_argument("--output-dir", default="results/bethe_bloch_1m")
    parser.add_argument("--plot-path", default="plots/bethe_bloch_training_peaks_1m.png")
    args = parser.parse_args()
    main(args.output_dir, args.plot_path)
