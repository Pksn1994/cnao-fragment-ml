"""Compare recall and purity for each charge on the validation set.

Estimate intervals by sampling whole events, keeping their tracks together.
Use the saved model and calibration. The test set is not used.
Uses the saved thesis-settings calibration and charge function.
"""
import csv
import json
import math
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
    if not rows:
        raise ValueError('Validation file is empty')
    saved = joblib.load('results/random_forest_1m/model.joblib')
    features = np.array([[float(r[f]) for f in saved['features']] for r in rows])
    rf = saved['model'].predict(features).astype(int)
    truth = np.array([int(r['z_candidate']) for r in rows])
    calibration = json.loads(Path('results/bethe_bloch_thesis_1m/calibration.json').read_text())
    if tof_correction_ns != calibration['tof_correction_ns']:
        raise ValueError('Timing corrections differ')
    peaks = {int(z): (p['mean'], p['sigma']) for z, p in calibration['peaks'].items()}
    energy_scale = float(calibration['energy_scale'])
    if calibration['window_sigma'] != 4.0:
        raise ValueError('Expected thesis windows of mean +/- 4 sigma')
    if calibration['assignment'] != 'first accepted Z in ascending order':
        raise ValueError('Unexpected saved window assignment rule')
    # Use the same calculation and windows as the baseline.
    physics = []
    for row in rows:
        charge = float(ROOT.ThesisCharge1M(
            (float(row['de1_raw']) + float(row['de2_raw'])) * energy_scale,
            float(row['tof_stored']) - tof_correction_ns,
            float(row['length_stored']),
        ))
        if not math.isfinite(charge):
            raise ValueError('Nonfinite thesis charge calculation')
        prediction = classify(charge, peaks)
        physics.append(prediction)
    physics = np.array(physics)

    # Give each event a number so its tracks stay together when sampled.
    event_map = {}
    event_index = []
    for row in rows:
        key = (row['source_file'], int(row['entry']))
        if key not in event_map:
            event_map[key] = len(event_map)
        event_index.append(event_map[key])
    event_index = np.array(event_index)
    n_events = len(event_map)
    # For each method and charge, count true, predicted and correct tracks per event.
    columns = []
    labels = []
    for name, prediction in [('Thesis-settings Bethe-Bloch', physics), ('Random Forest', rf)]:
        for z in range(1, 7):
            for mask in [truth == z, prediction == z,
                         (truth == z) & (prediction == z)]:
                columns.append(np.bincount(event_index, weights=mask.astype(int),
                                           minlength=n_events).astype(np.int64))
            labels.append((name, z))
    counts = np.stack(columns, axis=1)
    totals = counts.sum(axis=0).reshape(12, 3)
    point_recall = totals[:, 2] / totals[:, 0]
    point_purity = np.divide(totals[:, 2], totals[:, 1],
                             out=np.full(12, np.nan), where=totals[:, 1] > 0)
    # Sample the same events for both methods in each bootstrap repeat.
    n_bootstrap = 1000
    rng = np.random.default_rng(42)
    recalls = np.full((n_bootstrap, 12), np.nan)
    purities = np.full((n_bootstrap, 12), np.nan)
    print(f'Computing {n_bootstrap} event-bootstrap replicates... ', flush=True)
    for b in range(n_bootstrap):
        indices = rng.integers(0, n_events, size=n_events)
        sample = counts[indices].sum(axis=0).reshape(12, 3)
        recalls[b] = np.divide(sample[:, 2], sample[:, 0],
                               out=np.full(12, np.nan), where=sample[:, 0] > 0)
        purities[b] = np.divide(sample[:, 2], sample[:, 1],
                                out=np.full(12, np.nan), where=sample[:, 1] > 0)
    recall_ci = np.nanpercentile(recalls, [2.5, 97.5], axis=0)
    purity_ci = np.nanpercentile(purities, [2.5, 97.5], axis=0)

    # Save the metrics and intervals in the same format as before.
    output = Path('results/charge_metrics_thesis_validation_1m')
    output.mkdir(parents=True, exist_ok=True)
    records = []
    lines = [f'Validation tracks: {len(rows)}; events: {n_events}',
             'Approximate 95% percentile intervals from 1000 event-bootstrap replicates, seed 42.',
             'Recall = correct / candidate true-Z tracks, including unclassified failures.',
             'Purity = correct / tracks predicted as that Z.',
             'These are selected-track metrics using provisional MC labels.', '']
    for i, (name, z) in enumerate(labels):
        true_n, predicted_n, correct_n = map(int, totals[i])
        rec_lo, rec_hi = recall_ci[:, i]
        pur_lo, pur_hi = purity_ci[:, i]
        records.append(dict(method=name, z=z, true_tracks=true_n,
                            predicted_tracks=predicted_n, correct_tracks=correct_n,
                            recall=point_recall[i], recall_low=rec_lo, recall_high=rec_hi,
                            purity=point_purity[i], purity_low=pur_lo, purity_high=pur_hi,
                            valid_recall_replicates=int(np.isfinite(recalls[:, i]).sum()),
                            valid_purity_replicates=int(np.isfinite(purities[:, i]).sum())))
        lines.append(f'{name}, Z={z}, true={true_n}, predicted={predicted_n}, correct={correct_n}')
        lines.append(f'  Recall: {100*point_recall[i]:.2f}% (bootstrap interval {100*rec_lo:.2f}-{100*rec_hi:.2f}%)')
        lines.append(f'  Purity: {100*point_purity[i]:.2f}% (bootstrap interval {100*pur_lo:.2f}-{100*pur_hi:.2f}%)')
    lines += ['', f'Thesis-settings Bethe-Bloch accuracy: {np.mean(physics == truth):.6f}; unclassified: {np.sum(physics == 0)}',
              f'Random Forest accuracy: {np.mean(rf == truth):.6f}; unclassified: {np.sum(rf == 0)}',
              '', 'Limit: bootstrap intervals may collapse to 100%-100% when no failures were observed.',
              'This does NOT establish perfect performance or zero uncertainty, especially for rare charges.',
              'Intervals describe event sampling within this validation sample, not timing, label or calibration systematics.',
              'No test data were opened. No model or calibration was fitted.']
    report = '\n'.join(lines) + '\n'
    (output / 'report.txt').write_text(report)
    with (output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(report)
    print(f'Results saved in: {output}')


if __name__ == '__main__':
    main()
