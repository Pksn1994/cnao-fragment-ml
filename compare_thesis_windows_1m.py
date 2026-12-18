"""Compare three thesis charge-window widths on the existing validation set."""
import json
from pathlib import Path

import joblib
import numpy as np
import ROOT
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from bethe_bloch_thesis_1m import CPP_SOURCE, classify, read_rows


def main():
    rows = read_rows('data/split_1000000/validation.csv')
    calibration_path = Path('results/bethe_bloch_thesis_1m/calibration.json')
    calibration = json.loads(calibration_path.read_text())
    if not rows or calibration['window_sigma'] != 4.0:
        raise ValueError('Expected validation tracks and the original 4 sigma calibration')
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
    comparisons = [('Random Forest', saved['model'].predict(features).astype(int))]

    for width in (3, 4, 5):
        # The shared classifier applies four sigma, so rescale the width passed to it.
        peaks = {int(z): (p['mean'], p['sigma'] * (width / 4))
                 for z, p in calibration['peaks'].items()}
        prediction = np.array([classify(charge, peaks) for charge in charges])
        comparisons.append((f'Bethe-Bloch, +/- {width} sigma', prediction))

    lines = [f'Selected validation tracks: {len(rows)}',
             'The original thesis window is +/- 4 sigma.',
             'Calibration, assignment order and Random Forest model are fixed.']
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

    output = Path('results/thesis_window_check_1m/report.txt')
    output.parent.mkdir(parents=True, exist_ok=True)
    report = '\n'.join(lines) + '\n'
    output.write_text(report)
    print(report)
    print(f'Saved: {output}')


if __name__ == '__main__':
    main()
