"""Compare charge equations on validation rows. Does not fit or open test data.
C++ function bodies are copied unchanged from the supplied source files.
Only their signatures are renamed so ROOT can compile them independently.
The Python function and constants are read from the local baseline using AST.
"""
import importlib.util
import csv
import json
import math
from pathlib import Path

import ROOT

# These are the C++ function bodies used in the original check.
CPP_SOURCE = r"""
#include <cmath>
double CheckMyAnalysisCharge(double dE_mev, double tof_ns, double trackLengthCm)
{
  const double c_cm_per_ns = 29.9792458;

  if (tof_ns <= 0.0) return -1.0;
  if (trackLengthCm <= 0.0) return -1.0;

  const double beta = trackLengthCm / (c_cm_per_ns * tof_ns);
  if (beta <= 0.0 || beta >= 1.0) return -1.0;

  const double gamma = 1.0 / std::sqrt(1.0 - beta * beta);
  const double K = 0.307;
  const double rho = 1.023;
  const double dx = 0.6;
  const double Zs_over_As = 0.5417;
  const double As_over_Zs = 1.0 / Zs_over_As;
  const double me_c2 = 0.511;
  const double I = 64.7e-6;

  const double Wmax = 2.0 * me_c2 * beta * beta * gamma * gamma;
  const double arg = (2.0 * me_c2 * beta * beta * gamma * gamma * Wmax) / (I * I);
  if (arg <= 0.0) return -1.0;

  const double bracket = 0.5 * std::log(arg) - beta * beta;
  if (bracket <= 0.0) return -1.0;

  const double dedx = dE_mev / (rho * dx);
  if (dedx <= 0.0) return -1.0;

  const double inside = dedx * (beta * beta * As_over_Zs / K) * (1.0 / bracket);
  if (inside <= 0.0) return -1.0;

  return std::sqrt(inside);
}

double CheckComparisonCharge(double dE_mev, double tof_ns, double trackLengthCm, double deScale)
{
  const double c_cm_per_ns = 29.9792458;

  if (tof_ns <= 0.0) return -1.0;
  if (trackLengthCm <= 0.0) return -1.0;

  const double beta = trackLengthCm / (c_cm_per_ns * tof_ns);
  if (beta <= 0.0 || beta >= 1.0) return -1.0;

  const double gamma = 1.0 / std::sqrt(1.0 - beta * beta);

  const double K = 0.307;
  const double rho = 1.023;
  const double dx = 0.6;
  const double Zs_over_As = 0.5417;
  const double As_over_Zs = 1.0 / Zs_over_As;

  const double me_c2 = 0.511;
  const double I = 64.7e-6;

  const double Wmax = 2.0 * me_c2 * beta * beta * gamma * gamma;
  const double arg = (2.0 * me_c2 * beta * beta * gamma * gamma * Wmax) / (I * I);
  if (arg <= 0.0) return -1.0;

  const double bracket = 0.5 * std::log(arg) - beta * beta;
  if (bracket <= 0.0) return -1.0;

  const double dedx = (dE_mev * deScale) / (rho * dx);
  if (dedx <= 0.0) return -1.0;

  const double inside = dedx * (beta * beta * As_over_Zs / K) * (1.0 / bracket);
  if (inside <= 0.0) return -1.0;

  return std::sqrt(inside);
}
"""


def load_python_calculation(path):
    # The revised baseline only runs its analysis when called from the terminal.
    spec = importlib.util.spec_from_file_location("charge_baseline", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the baseline from {path}")

    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    return vars(baseline)


def valid(value):
    return value is not None and math.isfinite(value) and value > 0


def main():
    namespace = load_python_calculation(Path("bethe_bloch_baseline.py"))
    if not ROOT.gInterpreter.Declare(CPP_SOURCE):
        raise RuntimeError("ROOT could not compile the C++ charge functions")

    calibration = json.loads(
        Path("results/bethe_bloch_v1/calibration.json").read_text()
    )
    scale = float(calibration["energy_scale"])
    offset = namespace["tof_correction_ns"]
    if not math.isclose(offset, calibration["tof_correction_ns"], abs_tol=1e-12):
        raise ValueError("Baseline and saved calibration use different ToF corrections")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid saved energy scale")

    stats = {
        f"{name}, {mode}": {
            "valid_pairs": 0, "both_invalid": 0,
            "validity_mismatches": 0, "outside_tolerance": 0,
            "max_absolute_difference": 0.0,
        }
        for name in ("MyAnalysis", "MyChargeComparison")
        for mode in ("raw", "calibrated")
    }
    rows = 0
    for row in csv.DictReader(Path("data/split_100000/validation.csv").open(newline="")):
        rows += 1
        de = float(row["de1_raw"]) + float(row["de2_raw"])
        tof = float(row["tof_stored"]) - offset
        length = float(row["length_stored"])
        python_raw = namespace["calculate_charge"](row)
        for mode, factor in (("raw", 1.0), ("calibrated", scale)):
            py = None if python_raw is None else python_raw * math.sqrt(factor)
            results = {
                "MyAnalysis": float(ROOT.CheckMyAnalysisCharge(de * factor, tof, length)),
                "MyChargeComparison": float(ROOT.CheckComparisonCharge(de, tof, length, factor)),
            }
            for name, cpp in results.items():
                item = stats[f"{name}, {mode}"]
                if valid(py) != valid(cpp):
                    item["validity_mismatches"] += 1
                elif not valid(py):
                    item["both_invalid"] += 1
                else:
                    item["valid_pairs"] += 1
                    difference = abs(py - cpp)
                    item["max_absolute_difference"] = max(
                        item["max_absolute_difference"], difference
                    )
                    if not math.isclose(py, cpp, rel_tol=1e-12, abs_tol=1e-12):
                        item["outside_tolerance"] += 1

    print(f"Validation tracks checked: {rows}")
    print(f"Common ToF correction: {offset} ns")
    print(f"Common energy scale: {scale:.12g}")
    for name, item in stats.items():
        print(f"\n{name}")
        for key, value in item.items():
            print(f"  {key}: {value}")
    passed = rows > 0 and all(
        s["validity_mismatches"] == 0 and s["outside_tolerance"] == 0
        for s in stats.values()
    )
    print("\nEquation comparison:", "PASS" if passed else "NEEDS REVIEW")
    print("Both C++ functions received the SAME corrected inputs as Python.")
    print("This does not validate original C++ event loops, fits, cuts or labels.")
    print("No fitting or classification was performed. Test data were not opened.")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
