"""Compare thesis charge-reconstruction settings with the saved Random Forest.

Fit on the broader calibration sample from assigned training events only.
Evaluate both methods on the existing selected validation tracks. This follows
the supplied C++ charge and fit rules, rather than rerunning thesis efficiency.
"""
import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
import ROOT
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

CPP_SOURCE = r"""
#include <cmath>
double ThesisCharge1M(double dE_mev, double tof_ns, double trackLengthCm)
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
"""


def read_rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def classify(charge, peaks):
    if not math.isfinite(charge) or charge <= 0:
        return 0
    # MyAnalysis returns the first matching window in ascending charge order.
    for z in sorted(peaks):
        mean, sigma = peaks[z]
        if mean - 4.0 * sigma <= charge <= mean + 4.0 * sigma:
            return z
    return 0


def main():
    output = Path('results/bethe_bloch_thesis_1m')
    if output.exists():
        raise FileExistsError(f'{output} already exists')
    ROOT.gROOT.SetBatch(True)
    if not ROOT.gInterpreter.Declare(CPP_SOURCE):
        raise RuntimeError('Cannot compile the thesis charge function')
    training = read_rows('data/thesis_calibration_train_1m.csv')
    validation = read_rows('data/split_1000000/validation.csv')
    selected_training = read_rows('data/split_1000000/train.csv')
    if not training or not validation or not selected_training:
        raise ValueError('An input dataset is empty')
    key = lambda row: (row['source_file'], int(row['entry']))
    training_ids = {key(r) for r in selected_training}
    if not {key(r) for r in training} <= training_ids:
        raise ValueError('Calibration contains events outside training')
    if training_ids & {key(r) for r in validation}:
        raise ValueError('Training and validation events overlap')
    del selected_training

    def charge(row, scale):
        value = float(ROOT.ThesisCharge1M(
            (float(row['de1_raw']) + float(row['de2_raw'])) * scale,
            float(row['tof_stored']) - 2.78, float(row['length_stored'])))
        if not math.isfinite(value):
            raise ValueError('Nonfinite charge from the thesis equation')
        return value

    objects = []

    def histograms(scale, stage):
        histos = {}
        for z in range(1, 7):
            hist = ROOT.TH1D(f'thesis_{stage}_{z}', '', 400, 0.0, 10.0)
            hist.SetDirectory(0)
            histos[z] = hist
            objects.append(hist)
        for row in training:
            value = charge(row, scale)
            if value > 0:
                histos[int(row['z_candidate'])].Fill(value)
        return histos

    def fit(hist, z, seed, stage):
        if hist.GetEntries() < 1000:
            return None, 'fewer than 1000 valid charge entries'
        low, high = max(0.0, z - 0.7), z + 0.7
        function = ROOT.TF1(f'thesis_fit_{stage}_{z}', 'gaus', low, high)
        function.SetParameters(hist.GetMaximum(), float(z), seed)
        objects.append(function)
        status = int(hist.Fit(function, 'RQ0'))
        if status != 0:
            return None, f'fit status {status}'
        mean = float(function.GetParameter(1))
        sigma = abs(float(function.GetParameter(2)))
        if not math.isfinite(mean) or not math.isfinite(sigma):
            raise ValueError(f'Nonfinite fit for Z={z}')
        return (mean, sigma), 'fit converged'

    raw = histograms(1.0, 'raw')
    factors = []
    notes = []
    for z in range(1, 7):
        result, note = fit(raw[z], z, 0.25, 'scale')
        notes.append(f'Calibration Z={z}: valid entries={int(raw[z].GetEntries())}, {note}')
        if result is not None and result[0] > 0:
            factors.append((z / result[0]) ** 2)
    factors.sort()
    energy_scale = factors[len(factors) // 2] if len(factors) >= 2 else 1.0
    calibrated = histograms(energy_scale, 'calibrated')
    peaks = {}
    for z in range(1, 7):
        result, note = fit(calibrated[z], z, 0.2, 'windows')
        if result is not None and result[1] > 1e-6:
            peaks[z] = result
            mean, sigma = result
            notes.append(f'Window Z={z}: mean={mean:.6f}, sigma={sigma:.6f}')
        else:
            notes.append(f'Window Z={z}: unavailable ({note})')

    truth = np.array([int(r['z_candidate']) for r in validation])
    physics = np.array([classify(charge(r, energy_scale), peaks) for r in validation])
    saved = joblib.load('results/random_forest_1m/model.joblib')
    features = np.array([[float(r[name]) for name in saved['features']] for r in validation])
    rf = saved['model'].predict(features).astype(int)
    lines = ['Thesis-settings baseline and Random Forest: 1M validation',
             f'Calibration input tracks: {len(training)}',
             f'Selected validation tracks: {len(validation)}',
             'ToF correction: 2.78 ns. Charge windows: mean +/- 4 sigma.',
             '400 histogram bins from 0 to 10. Minimum 1000 valid entries.',
             'Gaussian fit range Z +/- 0.7, option RQ0.',
             'Seed sigma: 0.25 for calibration, 0.2 after rebuilding histograms.',
             f'Usable scale factors: {len(factors)}; energy scale: {energy_scale:.12g}',
             'Upper-middle sorted scale factor used when at least two are available.',
             'Assignment: first accepted window in ascending Z order.', '', *notes]
    for name, prediction in [('Thesis-settings Bethe-Bloch', physics), ('Random Forest', rf)]:
        matrix = confusion_matrix(truth, prediction, labels=list(range(7)))[1:, :]
        lines += ['', name,
                  f'Accuracy: {accuracy_score(truth, prediction):.6f}',
                  f'Macro-F1 Z=1-6: {f1_score(truth, prediction, labels=list(range(1,7)), average="macro", zero_division=0):.6f}',
                  f'Unclassified: {int(np.sum(prediction == 0))}',
                  classification_report(truth, prediction, labels=list(range(1,7)),
                      target_names=[f'Z={z}' for z in range(1,7)], digits=4, zero_division=0),
                  'Confusion matrix: rows = candidate Z=1-6',
                  'Columns = unclassified, Z=1, Z=2, Z=3, Z=4, Z=5, Z=6', str(matrix)]
    lines += ['', 'Calibration uses the broader track population within assigned training events.',
              'Events absent from the existing split are not included.',
              'Both methods are evaluated on the same selected validation tracks.',
              'Recall uses selected reconstructed tracks, not all good MC particles.',
              'This is not a reproduction of thesis reconstruction efficiency or cross sections.',
              'No test data were loaded. The saved Random Forest was not retrained.']
    report = '\n'.join(lines) + '\n'
    output.mkdir(parents=True, exist_ok=False)
    calibration = dict(energy_scale=energy_scale, tof_correction_ns=2.78, window_sigma=4.0,
                       assignment='first accepted Z in ascending order',
                       calibration_population='broader tracks in assigned training events',
                       peaks={str(z): dict(mean=m, sigma=s) for z, (m,s) in peaks.items()})
    (output / 'calibration.json').write_text(json.dumps(calibration, indent=2) + '\n')
    (output / 'validation_report.txt').write_text(report)
    print(report)
    print(f'Results saved in: {output}')


if __name__ == '__main__':
    main()
