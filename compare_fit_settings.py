"""Isolate fitting settings on the current common training/validation population.
This is not a rerun of the original C++ event loop. Both methods use the
Python baseline's ToF correction and selections. Test data are never opened.
Requires check_charge_equations.py beside this file.
"""
import csv
import json
import math
from pathlib import Path

import ROOT
from sklearn.metrics import accuracy_score, f1_score
from check_charge_equations import CPP_SOURCE, load_python_calculation


def main():
    ROOT.gROOT.SetBatch(True)
    if not ROOT.gInterpreter.Declare(CPP_SOURCE):
        raise RuntimeError("Could not compile extracted C++ functions")
    settings = load_python_calculation(Path("bethe_bloch_baseline.py"))
    offset = settings["tof_correction_ns"]
    calibration = json.loads(Path("results/bethe_bloch_v1/calibration.json").read_text())
    if offset != calibration["tof_correction_ns"]:
        raise RuntimeError("Timing corrections differ")
    with open("data/split_100000/train.csv", newline="") as handle:
        training = list(csv.DictReader(handle))
    with open("data/split_100000/validation.csv", newline="") as handle:
        validation = list(csv.DictReader(handle))
    train_ids = {(r["source_file"], r["entry"]) for r in training}
    validation_ids = {(r["source_file"], r["entry"]) for r in validation}
    if train_ids & validation_ids:
        raise RuntimeError("Training and validation events overlap")

    def cpp_charge(row, scale):
        return float(ROOT.CheckComparisonCharge(
            float(row["de1_raw"]) + float(row["de2_raw"]),
            float(row["tof_stored"]) - offset,
            float(row["length_stored"]), scale,
        ))

    objects = []

    def make_histograms(scale, stage):
        histograms = {}
        for z in range(1, 7):
            hist = ROOT.TH1D(f"fitcheck_{stage}_{z}", "", 400, 0.0, 10.0)
            hist.SetDirectory(0)
            histograms[z] = hist
            objects.append(hist)
        for row in training:
            charge = cpp_charge(row, scale)
            if math.isfinite(charge) and charge > 0:
                histograms[int(row["z_candidate"])].Fill(charge)
        return histograms

    def fit(hist, z, sigma_start, stage):
        if hist.GetEntries() < 1000:
            return None, "skipped: fewer than 1000 entries"
        low, high = max(0.0, z - 0.7), z + 0.7
        function = ROOT.TF1(f"fitcheck_gaussian_{stage}_{z}", "gaus", low, high)
        function.SetParameters(hist.GetMaximum(), float(z), sigma_start)
        # Same options and initial values as the supplied MyChargeComparison.C.
        status = int(hist.Fit(function, "RQ0"))
        objects.append(function)
        if status != 0:
            return None, f"fit failed: status {status}"
        mean = float(function.GetParameter(1))
        sigma = abs(float(function.GetParameter(2)))
        if not math.isfinite(mean) or not math.isfinite(sigma):
            raise RuntimeError(f"Non-finite fit for Z={z}")
        return (mean, sigma), "fit converged"

    raw = make_histograms(1.0, "raw")
    factors = []
    calibration_notes = []
    for z in range(1, 7):
        result, note = fit(raw[z], z, 0.25, "calibration")
        calibration_notes.append(f"Z={z}: {note}")
        if result is not None and result[0] > 0:
            factors.append((z / result[0]) ** 2)
    energy_scale = 1.0
    if len(factors) >= 2:
        factors.sort()
        energy_scale *= factors[len(factors) // 2]
        scale_note = "Calibration applied using upper-middle scale factor."
    else:
        scale_note = "Fewer than two usable factors: scale remains 1.0, as in C++."

    calibrated = make_histograms(energy_scale, "calibrated")
    cpp_peaks = {}
    fit_notes = []
    for z in range(1, 7):
        result, note = fit(calibrated[z], z, 0.2, "windows")
        if result is not None and result[1] > 1e-6:
            cpp_peaks[z] = result
            mean, sigma = result
            fit_notes.append(f"Z={z}: mean={mean:.6f}, sigma={sigma:.6f}")
        else:
            fit_notes.append(f"Z={z}: no window ({note})")

    adapted_peaks = {
        int(z): (p["mean"], p["sigma"])
        for z, p in calibration["peaks"].items()
    }

    def classify(charge, peaks, width):
        if not math.isfinite(charge) or charge <= 0:
            return 0
        accepted = [z for z in sorted(peaks)
                    if peaks[z][0] - width * peaks[z][1] <= charge
                    <= peaks[z][0] + width * peaks[z][1]]
        if not accepted:
            return 0
        return min(accepted, key=lambda z: abs(charge - peaks[z][0]))

    truth = [int(r["z_candidate"]) for r in validation]
    original_prediction = [classify(cpp_charge(r, energy_scale), cpp_peaks, 4.0)
                           for r in validation]
    adapted_prediction = []
    for row in validation:
        charge = settings["calculate_charge"](row)
        charge = -1.0 if charge is None else charge * math.sqrt(calibration["energy_scale"])
        adapted_prediction.append(classify(charge, adapted_peaks, calibration["window_sigma"]))

    lines = [
        "Fitting-settings comparison on common selected tracks",
        f"Training tracks: {len(training)}",
        f"Validation tracks: {len(validation)}",
        f"Common ToF correction: {offset} ns",
        "Original C++ fitting settings: 400 bins from 0 to 10, minimum 1000 entries, RQ0.",
        "Fit ranges Z +/- 0.7. Calibration seed sigma 0.25, window seed sigma 0.2.",
        "Histograms rebuilt and refitted after calibration. Windows mean +/- 4 sigma.",
        "", "Calibration fits:", *calibration_notes,
        f"Number of usable calibration factors: {len(factors)}",
        scale_note,
        f"Original-settings energy scale: {energy_scale:.12g}",
        f"Adapted-baseline energy scale: {calibration['energy_scale']:.12g}",
        "", "Original-settings windows:", *fit_notes,
    ]
    for name, prediction in [("Original C++ fitting settings", original_prediction),
                             ("Existing adapted Python baseline", adapted_prediction)]:
        lines += ["", name,
                  f"Accuracy: {accuracy_score(truth, prediction):.6f}",
                  f"Macro-F1 Z=1-6: {f1_score(truth, prediction, labels=list(range(1, 7)), average='macro', zero_division=0):.6f}",
                  f"Unclassified: {prediction.count(0)}"]
    lines += ["", "This isolates fitting settings on the SAME selected tracks and corrected ToF.",
              "It does not reproduce the original C++ event selection or timing inputs.",
              "Missing charge windows are part of the original minimum-statistics rule.",
              "Do not interpret this as a general ranking of physics versus ML.",
              "No test data were opened."]
    report = "\n".join(lines) + "\n"
    output = Path("results/fit_settings_check")
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.txt").write_text(report)
    print(report)
    print(f"Report saved: {output / 'comparison.txt'}")


if __name__ == "__main__":
    main()
