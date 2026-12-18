"""Evaluate the fixed thesis baseline and Random Forest on the reserved 1M test set."""
import json
from pathlib import Path

import joblib
import numpy as np
import ROOT
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from bethe_bloch_thesis_1m import CPP_SOURCE, classify, read_rows


def main():
    output = Path('results/thesis_test_1m/report.txt')
    if output.exists():
        raise FileExistsError(f'Test report already exists: {output}')

    split = Path('data/split_1000000')
    rows = read_rows(split / 'test.csv')

    def event_ids(data):
        return {(row['source_file'], int(row['entry'])) for row in data}

    test_events = event_ids(rows)
    for name in ('train', 'validation'):
        if test_events & event_ids(read_rows(split / f'{name}.csv')):
            raise ValueError(f'Test events overlap with {name}')
    calibration_path = Path('results/bethe_bloch_thesis_1m/calibration.json')
    calibration = json.loads(calibration_path.read_text())
    if not rows or calibration['window_sigma'] != 4.0:
        raise ValueError('Expected test tracks and the original 4 sigma calibration')
    if calibration['assignment'] != 'first accepted Z in ascending order':
        raise ValueError('Unexpected charge assignment rule')
    if not ROOT.gInterpreter.Declare(CPP_SOURCE):
        raise RuntimeError('Cannot compile the thesis charge function')

    scale = calibration['energy_scale']
    offset = calibration['tof_correction_ns']
    charges = [
        float(ROOT.ThesisCharge1M(
            (float(row['de1_raw']) + float(row['de2_raw'])) * scale,
            float(row['tof_stored']) - offset,
            float(row['length_stored']),
        ))
        for row in rows
    ]
    if not np.isfinite(charges).all():
        raise ValueError('Nonfinite thesis charge calculation')

    labels = list(range(1, 7))
    truth = np.array([int(row['z_candidate']) for row in rows])
    saved = joblib.load('results/random_forest_1m/model.joblib')
    features = np.array([[float(row[name]) for name in saved['features']] for row in rows])
    rf = saved['model'].predict(features).astype(int)
    peaks = {int(z): (p['mean'], p['sigma']) for z, p in calibration['peaks'].items()}
    physics = np.array([classify(charge, peaks) for charge in charges])
    rejected = physics == 0
    recovered = np.count_nonzero(rejected & (rf == truth))
    comparisons = [('Thesis Bethe-Bloch, +/- 4 sigma', physics), ('Random Forest', rf)]
    lines = [f'Selected test events: {len(test_events)}',
             f'Selected test tracks: {len(rows)}',
             'Calibration, charge windows and Random Forest were fixed before testing.',
             f'RF matches among baseline rejections: {recovered}/{np.count_nonzero(rejected)}']
    for name, prediction in comparisons:
        matrix = confusion_matrix(truth, prediction, labels=[0] + labels)
        macro_f1 = f1_score(truth, prediction, labels=labels, average='macro', zero_division=0)
        lines += ['', name, f'Accuracy: {accuracy_score(truth, prediction):.6f}',
                  f'Macro-F1: {macro_f1:.6f}',
                  f'Unclassified: {np.count_nonzero(prediction == 0)}',
                  'Z | Correct | Candidate tracks | Predicted tracks | Recall | Purity']
        for z in labels:
            correct = matrix[z, z]
            actual = matrix[z, :].sum()
            predicted = matrix[:, z].sum()
            recall = f'{correct / actual:.2%}' if actual else 'N/A'
            purity = f'{correct / predicted:.2%}' if predicted else 'N/A'
            lines.append(f'{z} | {correct} | {actual} | {predicted} | {recall} | {purity}')

    output.parent.mkdir(parents=True, exist_ok=True)
    report = '\n'.join(lines) + '\n'
    with output.open('x') as handle:
        handle.write(report)
    print(report)
    print(f'Saved: {output}')


if __name__ == '__main__':
    main()
