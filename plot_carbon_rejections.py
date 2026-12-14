"""Plot candidate carbon tracks and the tracks rejected by the baseline.

Use the saved charge windows on validation tracks. The test set is not used.
Energy-loss units still need confirmation.
Requires the revised bethe_bloch_baseline.py.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bethe_bloch_baseline import calculate_charge, tof_correction_ns


def main():
    calibration = json.loads(Path('results/bethe_bloch_v1/calibration.json').read_text())
    if tof_correction_ns != calibration['tof_correction_ns']:
        raise ValueError('Timing corrections differ')
    scale = math.sqrt(calibration['energy_scale'])
    width = calibration['window_sigma']
    peaks = {int(z): (p['mean'], p['sigma']) for z, p in calibration['peaks'].items()}
    # Keep candidate Z=6 tracks for this plot.
    with open('data/split_100000/validation.csv', newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if int(r['z_candidate']) == 6]
    data = []
    invalid = 0
    # Apply the saved scale and windows without fitting them again.
    for row in rows:
        charge = calculate_charge(row)
        if charge is None:
            invalid += 1
            continue
        charge *= scale
        accepted = [z for z in sorted(peaks) if abs(charge-peaks[z][0]) <= width*peaks[z][1]]
        prediction = min(accepted, key=lambda z: abs(charge-peaks[z][0])) if accepted else 0
        de1, de2 = float(row['de1_raw']), float(row['de2_raw'])
        data.append((charge, de1, de2, math.degrees(float(row['theta_stored'])), prediction))
    values = np.array(data, dtype=float)
    if not len(values):
        raise ValueError('No valid candidate Z=6 tracks')
    charge, de1, de2, angle, prediction = values.T
    # Separate correct assignments, other charges and unclassified tracks.
    groups = [
        ('Assigned Z=6', prediction == 6, '#2166ac', 0.18, 8),
        ('Assigned another Z', (prediction != 6) & (prediction != 0), '#e08214', 0.9, 25),
        ('Unclassified', prediction == 0, '#b2182b', 0.8, 24),
    ]
    mean, sigma = peaks[6]
    low, high = mean-width*sigma, mean+width*sigma
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    hist_ax, energy_ax, angle_ax, asym_ax = axes.flat
    bins = np.linspace(min(charge.min(), low)-0.05, max(charge.max(), high)+0.05, 100)
    for label, mask, color, alpha, size in groups:
        n = int(mask.sum())
        legend = f'{label} (N={n})'
        if n:
            hist_ax.hist(charge[mask], bins=bins, histtype='step', color=color, label=legend, linewidth=1.5)
            energy_ax.scatter(de1[mask], de2[mask], color=color, s=size, alpha=alpha, label=legend)
            angle_ax.scatter(angle[mask], charge[mask], color=color, s=size, alpha=alpha)
            # Compare the layer difference with their total energy loss.
            total = de1[mask]+de2[mask]
            asymmetry = np.divide(de2[mask]-de1[mask], total,
                                  out=np.full(total.shape, np.nan), where=total != 0)
            asym_ax.scatter(asymmetry, charge[mask], color=color, s=size, alpha=alpha)
    hist_ax.axvspan(low, high, color='grey', alpha=0.15, label='Saved Z=6 window')
    hist_ax.axvline(high, color='black', linestyle='--', linewidth=1)
    hist_ax.set_yscale('log')
    hist_ax.set_xlabel('Calibrated Bethe-Bloch charge estimate')
    hist_ax.set_ylabel('Tracks per bin (log scale)')
    hist_ax.set_title('Charge estimates for candidate Z=6 tracks')
    hist_ax.legend(fontsize=8)
    energy_ax.set_xlabel('First-layer energy loss (stored units)')
    energy_ax.set_ylabel('Second-layer energy loss (stored units)')
    energy_ax.set_title('Energy loss in the two layers')
    energy_ax.legend(fontsize=8)
    angle_ax.set_xlabel('Reconstructed angle (degrees, assumed convention)')
    angle_ax.set_ylabel('Calibrated charge estimate')
    angle_ax.set_title('Charge estimate versus angle')
    asym_ax.set_xlabel('(Second-layer loss - first-layer loss) / sum')
    asym_ax.set_ylabel('Calibrated charge estimate')
    asym_ax.set_title('Charge estimate versus layer asymmetry')
    for ax in [angle_ax, asym_ax]:
        ax.axhspan(low, high, color='grey', alpha=0.12)
        ax.axhline(high, color='black', linestyle='--', linewidth=1)
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    fig.suptitle('Validation inspection: candidate carbon tracks and baseline rejections', fontsize=14)
    fig.text(0.5, 0.025,
             'All points have provisional candidate MC label Z=6. Groups use the unchanged adapted baseline.\n'
             'Energy-loss units unconfirmed. Angles follow the existing C++ convention. Test set unused.\n'
             'This plot shows associations and does not establish a physical cause or validate the MC labels.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    Path('plots').mkdir(exist_ok=True)
    output = Path('plots/carbon_rejections_validation.png')
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f'Candidate Z=6 validation tracks: {len(rows)}')
    print(f'Invalid charge calculations: {invalid}')
    for label, mask, *_ in groups:
        print(f'{label}: {int(mask.sum())}')
    print(f'Saved Z=6 window: {low:.6f} to {high:.6f}')
    print(f'Plot saved: {output}')
    print('No fitting or test-set access was performed.')


if __name__ == '__main__':
    main()
