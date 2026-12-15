"""Look at validation tracks left unclassified by the Bethe-Bloch baseline.

Use the saved calibration and Random Forest. The test set is not used.
The detailed CSV includes event IDs and measurements and is kept locally.
Requires bethe_bloch_thesis_1m.py in the same folder.
"""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import ROOT
from bethe_bloch_thesis_1m import CPP_SOURCE, classify


def main():
    if not ROOT.gInterpreter.Declare(CPP_SOURCE):
        raise RuntimeError('Cannot compile the thesis charge function')
    tof_correction_ns = 2.78
    with open('data/split_1000000/validation.csv', newline='') as handle:
        rows = list(csv.DictReader(handle))
    calibration = json.loads(Path('results/bethe_bloch_thesis_1m/calibration.json').read_text())
    if tof_correction_ns != calibration['tof_correction_ns']:
        raise ValueError('Baseline and calibration timing corrections differ')
    energy_scale = float(calibration['energy_scale'])
    width = float(calibration['window_sigma'])
    if width != 4.0 or calibration['assignment'] != 'first accepted Z in ascending order':
        raise ValueError('Unexpected thesis window settings')
    peaks = {int(z): (float(p['mean']), float(p['sigma']))
             for z, p in calibration['peaks'].items()}
    if set(peaks) != set(range(1, 7)) or any(s <= 0 for m, s in peaks.values()):
        raise ValueError('Expected six valid saved charge windows')
    # Predict charges with the saved model, without training it again.
    saved = joblib.load('results/random_forest_1m/model.joblib')
    x = np.array([[float(r[name]) for name in saved['features']] for r in rows])
    predictions = saved['model'].predict(x)
    rejected = []
    invalid_count = 0
    # Keep tracks outside every saved window, or with an invalid calculation.
    for row, rf in zip(rows, predictions):
        value = float(ROOT.ThesisCharge1M(
            (float(row['de1_raw']) + float(row['de2_raw'])) * energy_scale,
            float(row['tof_stored']) - tof_correction_ns,
            float(row['length_stored']),
        ))
        charge = value if math.isfinite(value) and value > 0 else None
        if charge is None:
            accepted = []
            reason = 'invalid charge calculation'
            invalid_count += 1
        else:
            prediction = classify(charge, peaks)
            accepted = [prediction] if prediction else []
            reason = 'outside all fitted windows'
        if accepted:
            continue
        truth = int(row['z_candidate'])
        # Save the original measurements alongside the predictions.
        record = dict(row)
        record.update(
            baseline_prediction=0, rf_prediction=int(rf),
            rf_matches_candidate=int(int(rf) == truth),
            baseline_charge=charge if charge is not None else '',
            rejection_reason=reason,
            tof_corrected=float(row['tof_stored']) - tof_correction_ns,
            theta_degrees=math.degrees(float(row['theta_stored'])),
        )
        if charge is not None:
            mean, sigma = peaks[truth]
            # Find the closest window edge, not just the closest peak mean.
            nearest = min(peaks, key=lambda z: abs(charge - peaks[z][0]) - width * peaks[z][1])
            nearest_mean, nearest_sigma = peaks[nearest]
            record.update(
                candidate_peak_mean=mean, candidate_peak_sigma=sigma,
                candidate_standardized_distance=(charge - mean) / sigma,
                nearest_window_z=nearest,
                distance_outside_nearest_window=abs(charge - nearest_mean) - width * nearest_sigma,
            )
        else:
            record.update(candidate_peak_mean=peaks[truth][0], candidate_peak_sigma=peaks[truth][1],
                          candidate_standardized_distance='', nearest_window_z='',
                          distance_outside_nearest_window='')
        rejected.append(record)
    # Save the track details and a short summary.
    output = Path('results/unclassified_thesis_validation_1m')
    output.mkdir(parents=True, exist_ok=True)
    if rejected:
        with (output / 'tracks.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rejected[0]))
            writer.writeheader()
            writer.writerows(rejected)
    lines = [f'Validation tracks inspected: {len(rows)}',
             f'Thesis-settings Bethe-Bloch unclassified tracks: {len(rejected)}',
             f'Invalid charge calculations: {invalid_count}',
             f'Outside all windows: {len(rejected) - invalid_count}',
             f'RF predictions matching candidate labels among rejected tracks: {sum(r["rf_matches_candidate"] for r in rejected)}/{len(rejected)}',
             '', 'Candidate-label counts among rejected tracks:']
    truth_counts = Counter(int(r['z_candidate']) for r in rejected)
    rf_counts = Counter(r['rf_prediction'] for r in rejected)
    for z in range(1, 7):
        lines.append(f'  Z={z}: candidate={truth_counts[z]}, RF prediction={rf_counts[z]}')
    if rejected:
        lines += ['', 'Ranges among rejected tracks (not a comparison with accepted tracks):']
        for name in ['de1_raw', 'de2_raw', 'tof_stored', 'length_stored', 'theta_degrees', 'baseline_charge']:
            values = np.array([float(r[name]) for r in rejected if r[name] != ''])
            if values.size:
                lines.append(f'  {name}: min={values.min():.6f}, median={np.median(values):.6f}, max={values.max():.6f}')
        distances = np.array([float(r['candidate_standardized_distance']) for r in rejected
                              if r['candidate_standardized_distance'] != ''])
        lines += ['', f'Below candidate mean - {width:g} sigma: {np.sum(distances < -width)}',
                  f'Above candidate mean + {width:g} sigma: {np.sum(distances > width)}',
                  '', 'First 10 rejected tracks:',
                  'entry | track | candidate Z | RF Z | baseline charge | signed distance from candidate mean (sigma)']
        for r in rejected[:10]:
            charge = r['baseline_charge']
            distance = r['candidate_standardized_distance']
            charge_text = f'{charge:.6f}' if charge != '' else 'invalid'
            distance_text = f'{distance:.3f}' if distance != '' else 'N/A'
            lines.append(f"{r['entry']} | {r['track_id']} | {r['z_candidate']} | {r['rf_prediction']} | {charge_text} | {distance_text}")
    lines += ['', 'Distances use fitted sigma, not the uncertainty on a peak mean.',
              'An RF match to a provisional MC label does not independently validate that label.',
              'Angles follow the stored-radian convention in the existing C++ code.',
              'This inspection does not determine the physical cause of rejection.',
              'The detailed CSV includes local event identifiers and measurements.',
              'No training, calibration fitting or test-set access was performed.']
    report = '\n'.join(lines) + '\n'
    (output / 'report.txt').write_text(report)
    print(report)
    print(f'Results saved in: {output}')


if __name__ == '__main__':
    main()
