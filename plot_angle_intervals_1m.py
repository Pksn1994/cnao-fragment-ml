"""Add 95% Wilson intervals to the saved angle comparison.

Read the saved counts without running the models again.
These intervals treat tracks as independent. They do not include correlations
within events or uncertainty in the labels, calibration and timing.
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest


def interval(correct, total):
    if total == 0:
        return float('nan'), float('nan')
    ci = binomtest(correct, total).proportion_ci(
        confidence_level=0.95, method='wilson'
    )
    return float(ci.low), float(ci.high)


def main():
    # Read the counts saved by compare_angle_bins_1m.py.
    directory = Path('results/angle_comparison_validation_1m')
    with (directory / 'metrics.csv').open(newline='') as handle:
        records = list(csv.DictReader(handle))
    # CSV values are strings, so convert the counts before calculating intervals.
    for r in records:
        for key in ['z', 'true_tracks', 'predicted_tracks', 'correct_tracks']:
            r[key] = int(r[key])
        for metric, denominator in [('recall', 'true_tracks'), ('purity', 'predicted_tracks')]:
            n = r[denominator]
            r[metric] = r['correct_tracks'] / n if n else float('nan')
            lo, hi = interval(r['correct_tracks'], n)
            r[f'{metric}_low'] = lo
            r[f'{metric}_high'] = hi

    # Save the interval limits alongside the existing counts.
    with (directory / 'metrics_wilson.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    bins = ['Below 2 degrees', '2 degrees or above']
    methods = ['Bethe-Bloch', 'Random Forest']
    colors = ['#2166ac', '#b35806']
    # Keep one row per angle bin and one column per metric.
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), sharey=True)
    for i, bin_name in enumerate(bins):
        for j, metric in enumerate(['recall', 'purity']):
            ax = axes[i, j]
            for k, method in enumerate(methods):
                subset = sorted([r for r in records if r['angle_bin'] == bin_name and r['method'] == method],
                                key=lambda r: r['z'])
                if [r['z'] for r in subset] != list(range(1, 7)):
                    raise ValueError(f'Missing or duplicate charge rows: {bin_name}, {method}')
                x = np.arange(1, 7) + (-0.14 if k == 0 else 0.14)
                y = np.array([r[metric] for r in subset]) * 100
                lo = np.array([r[f'{metric}_low'] for r in subset]) * 100
                hi = np.array([r[f'{metric}_high'] for r in subset]) * 100
                ax.errorbar(x, y, yerr=np.maximum(0, np.array([y-lo, hi-y])),
                            fmt='o' if k == 0 else 's', color=colors[k],
                            capsize=3, linestyle='none', label=method)
                for xpos, point, r in zip(x, y, subset):
                    denominator = r['true_tracks'] if metric == 'recall' else r['predicted_tracks']
                    label = f"{r['correct_tracks']}/{denominator}" if denominator else 'N/A'
                    # Move the count labels away from the points so they are easier to read.
                    ax.annotate(label, (xpos, point if np.isfinite(point) else 0),
                                xytext=(0, 10 if k == 0 else -18), textcoords='offset points',
                                ha='center', color=colors[k], fontsize=8)
            ax.set_title(f'{bin_name}: {metric.capitalize()}')
            ax.set_xticks(range(1, 7), [f'Z={z}' for z in range(1, 7)])
            ax.set_ylim(-8, 118)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_ylabel(f'{metric.capitalize()} (%)')
            ax.grid(axis='y', alpha=0.25)
            ax.legend(loc='lower left', fontsize=9)

    fig.suptitle('1M validation: charge identification versus reconstructed angle', fontsize=15)
    fig.text(0.5, 0.025,
             'Approximate 95% Wilson intervals: independent-track assumption. Within-event correlations and systematic uncertainties excluded.\n'
             'Labels: correct / denominator. N/A means no denominator. Small samples and provisional MC labels. Test set unused.\n'
             'Angle converted from stored radians following the existing C++ convention.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    Path('plots').mkdir(exist_ok=True)
    plot = Path('plots/angle_comparison_validation_intervals_1m.png')
    fig.savefig(plot, dpi=180)
    plt.close(fig)

    # Show why a small sample can have 100% recall and still a wide interval.
    lo, hi = interval(11, 11)
    print(f'Example: 11/11 = 100%, approximate 95% Wilson interval {100*lo:.1f}-{100*hi:.1f}%')
    print('These intervals assume independent tracks and exclude within-event correlations.')
    print('They supplement the event bootstrap; they do not establish an overall method winner.')
    print(f'Plot saved: {plot}')
    print(f'Interval table saved: {directory / "metrics_wilson.csv"}')


if __name__ == '__main__':
    main()
