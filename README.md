# CNAO Fragment-Charge Identification with Machine Learning

In my MSc thesis at the University of Bologna, I used ROOT and C++ to study carbon-ion fragmentation in the FOOT experiment. For this follow-up project, I trained a Random Forest to identify fragment charge from simulated CNAO detector measurements.

## Aim

I want to see how the Random Forest compares with the Bethe–Bloch method I used in my thesis for charges Z = 1–6. In particular, I look at which tracks fall outside the fitted charge windows and which charges the two methods mix up.

The main comparison now follows the charge equation, Gaussian fitting settings and charge-window assignment in my supplied `MyAnalysis.C` code. I also keep an adapted Python baseline as a supporting check. Both are evaluated against the same Random Forest on the same selected validation tracks.

The current sample covers the first one million MC events. I used validation to check the charge-window settings and evaluated the fixed methods on the reserved test set.

## Data and selection

The current work uses the `OuTree` tree in `CNAONOV_25_flat.root`. The ROOT data, generated track CSV files and trained model are kept locally.

The scripts contain my local input path. Anyone with authorised access to a compatible dataset would need to change it.

The candidate charge label follows the convention used in my existing analysis:

```python
twid = GLBtrackTWid[itr]
mcid = GLBtrackMCID[itr]
candidate_Z = MC_Charge[mcid]
```

The direct-index interpretation of `mcid` still needs confirmation from the dataset producer or matching documentation. I therefore call these candidate labels.

Dataset preparation requires:

- Consistent track-vector lengths and valid MC and TW indices.
- Candidate charge between 1 and 6.
- `MC_goodParticle == 1`, following my supervisor's guidance.
- A TW point used by only one reconstructed track in the event.
- Finite values for the saved measurements.

The good-particle selection is also described in Section 4.1.4 of my thesis. I still need the producer-level definition for this particular file. This selection applies only to MC data. The inspection scripts count tracks at different selection stages, so their totals can differ.

The first 100,000 events gave 83,804 selected tracks. Extending to one million events gave 838,875 selected tracks:

| Candidate Z | First 100,000 events | First 1,000,000 events |
|---|---:|---:|
| 1 | 950 | 9,585 |
| 2 | 1,629 | 16,262 |
| 3 | 252 | 2,314 |
| 4 | 150 | 1,448 |
| 5 | 338 | 3,222 |
| 6 | 80,485 | 806,044 |
| **Total** | **83,804** | **838,875** |

Carbon dominates the sample. This matters when comparing overall accuracy with results for the lighter charges.

## Measurements and splitting

The Random Forest uses four inputs:

| CSV column | ROOT branch | Measurement |
|---|---|---|
| `de1_raw` | `TWDe1Point` | First-layer energy loss |
| `de2_raw` | `TWDe2Point` | Second-layer energy loss |
| `tof_stored` | `TWTOF` | Stored time of flight |
| `length_stored` | `GLBtrackLength` | Reconstructed track length |

These are used as stored, without timing or energy-scale corrections in the Random Forest. `theta_stored`, from `GLBtrackTheta`, is used for the angle study and is not a model input. MC truth, matching IDs, event identifiers, reconstructed charge and `MC_goodParticle` are not predictive inputs.

Tracks are grouped by source file and event entry. The split uses seed 42. The first 10,000 inspected events are development data, so their selected tracks are kept in training and excluded from validation and testing.

| Set | 100k sample: tracks | 1M sample: events | 1M sample: tracks |
|---|---:|---:|---:|
| Training | 61,163 | 581,742 | 589,775 |
| Validation | 11,315 | 122,896 | 124,487 |
| Test | 11,326 | 122,897 | 124,613 |

When extending the sample, all 82,659 existing event assignments were preserved. New events with selected tracks were shuffled using seed 42 and assigned in 70/15/15 proportions. Related tracks remain together, and old test events remain reserved for testing.

I kept the test set separate during training and validation and used it for the final comparison.

## First exploratory plot

The initial plot uses 8,335 selected tracks from the first 10,000 events.

![Energy loss versus stored ToF](plots/energy_vs_tof_mc_10000.png)

Visible bands appear for the candidate charges. Unusual values have been retained for investigation. This plot does not confirm the MC matching convention or measurement units.

## Methods

### Random Forest

Both the 100k and 1M models use 100 trees, a maximum depth of 12, at least 2 samples per leaf, balanced class weights and seed 42. These settings have not been tuned.

I also plotted the upper levels of the first tree to understand its decisions. The thresholds are learned from training data. The displayed class values are weighted contributions, not ordinary track counts.

![First tree, upper levels](plots/first_tree.png)

### Thesis-settings Bethe–Bloch baseline: main comparison

This baseline follows my supplied thesis C++ reconstruction. It sums the two-layer energy losses and uses track length with `TWTOF - 2.78 ns` in the full Bethe–Bloch inversion. The source confirms this subtraction. Its physical timing convention and the stored branch units still need documentation for this MC file.

In my thesis, I chose a window of mean ±4σ around each Gaussian fit. A track outside every window is left unclassified.

The fitting procedure uses:

- 400 histogram bins between charge estimates 0 and 10.
- At least 1,000 valid charge entries for a charge histogram to be fitted.
- A Gaussian fit over Z ±0.7 with ROOT option `RQ0`.
- Initial sigma 0.25 for the energy-scale fit and 0.2 for the final window fit.
- The upper-middle sorted value of `(Z / fitted mean)²` as the energy-scale factor, provided at least two usable factors are available.
- Histograms rebuilt and refitted after applying the energy scale.
- The first accepted window in ascending Z order if windows overlap.

As in the C++ calibration loop, the calibration population does not apply the good-particle or unique-TW cuts. To keep validation independent of fitting, I read this broader population only within events already assigned to training. Events absent from the existing split are not added. The resulting input sample has 590,323 tracks before checking charge validity.

Both methods are evaluated on the existing selected validation tracks. This follows the thesis charge and fitting rules within the ML split. It does not rerun the full thesis analysis or reproduce its reconstruction-efficiency denominator.

### Adapted Bethe–Bloch baseline: supporting comparison

The baseline adds the two-layer energy losses and calculates speed from track length and corrected ToF. It uses a 2.78 ns subtraction from `MyAnalysis.C`. The physical timing convention still needs confirmation.

Initial Gaussian charge peaks and the energy scale are obtained from training data only. The fitted means and widths are scaled to define the calibrated windows, without a second fit. Tracks are accepted within mean ±4σ. If windows overlap, the closest accepted mean is chosen. Tracks outside every window remain unclassified.

For the adapted baseline, I used at least 50 tracks within the fit range, 28 bins and Gaussian likelihood fits. The original `MyChargeComparison.C` requires 1,000 histogram entries and uses different fitting settings. This is therefore an adaptation, rather than a full reproduction of the original analysis.

The following training-peak figure is from the earlier 100k adapted baseline.

![Training charge peaks before calibration](bethe_bloch_training_peaks.png)

## One-million-event validation results

The main comparison uses the same 124,487 selected validation tracks for both methods. Carbon accounts for 119,781 tracks, so accuracy alone gives an incomplete picture.

| Measure | Thesis-settings Bethe–Bloch | Random Forest |
|---|---:|---:|
| Accuracy | 99.12% | 99.89% |
| Macro-F1 | 0.9613 | 0.9688 |
| Unclassified tracks | 944 | 0 |
| Incorrect charge assignments | 149 | 137 |

Unclassified tracks count as failures in accuracy and recall. Always predicting Z = 6 gives 96.22% accuracy on this validation set.

![Thesis-settings baseline and Random Forest on 1M validation tracks](method_comparison_thesis_1m.png)

The full comparison is in the [validation report](thesis_validation_report_1m.txt).

Here, recall is the number of correct assignments divided by the number of selected tracks with that candidate MC charge. Purity is the number of correct assignments divided by the number predicted as that charge. Neither measure is total detector or reconstruction efficiency.

| Candidate Z | Baseline recall | RF recall | Baseline purity | RF purity |
|---|---:|---:|---:|---:|
| 1 | 96.99% | 99.10% | 99.84% | 99.77% |
| 2 | 99.28% | 99.36% | 99.49% | 99.45% |
| 3 | 100.00% | 100.00% | 96.46% | 95.93% |
| 4 | 100.00% | 100.00% | 77.82% | 83.59% |
| 5 | 99.78% | 99.56% | 88.33% | 88.13% |
| 6 | 99.14% | 99.91% | 100.00% | 100.00% |

Percentages are rounded. In particular, displayed 100.00% carbon purity does not mean that no incorrect carbon predictions occurred.

I used 1,000 whole-event bootstrap repeats with seed 42. The same sampled events are used for both methods in each repeat. For Z = 4 purity, the approximate 95% percentile intervals are 72.35–82.26% for the baseline and 78.70–87.73% for RF. They overlap. I have not yet calculated a paired interval for the difference between methods.

When no failures are observed, percentile bootstrap intervals can collapse to 100–100%. This does not establish zero uncertainty. These intervals describe event sampling within this validation sample and exclude label, timing and calibration uncertainties. See the [per-charge metrics report](thesis_charge_metrics_1m.txt) for the counts and intervals.

### Supporting adapted-baseline result

On the same 1M validation tracks, the adapted baseline gave 99.15% accuracy, macro-F1 0.9628, 915 unclassified tracks and 149 incorrect assignments. The RF result is unchanged. The main observed pattern remains when using the thesis fitting settings, although the baseline predictions are not identical.

The two-bin angle study completed so far uses the adapted baseline. Below 2°, Z = 4 purity was 63.8% for the adapted baseline and 72.2% for RF. At 2° or above, both gave 98.2%. This describes an association with reconstructed angle and does not establish a physical cause. I have not yet repeated this study with the thesis-settings baseline.

The corresponding local figure is `plots/angle_comparison_validation_intervals_1m.png`. Its approximate Wilson intervals treat tracks as independent and exclude within-event correlations, unlike the event bootstrap above.

### Tracks left unclassified by the thesis-settings baseline

All 944 rejected tracks have valid charge calculations and lie outside every fitted window. Their candidate MC charges are:

| Candidate Z | Unclassified tracks |
|---|---:|
| 1 | 28 |
| 2 | 3 |
| 3 | 0 |
| 4 | 0 |
| 5 | 1 |
| 6 | 912 |

Of these, 939 estimates are above their candidate-charge window and five are below it. RF matches the candidate label for 937 of the 944 tracks. This agreement does not independently validate the MC labels.

![Candidate carbon tracks under the thesis-settings baseline](carbon_rejections_thesis_validation_1m.png)

Among the 119,781 candidate carbon tracks, the baseline assigns 118,746 to Z = 6, assigns 123 to another charge and leaves 912 unclassified. Most unclassified carbon tracks form a high-charge tail, mainly at small reconstructed angles. Many also show unequal energy losses in the two layers. These observations do not determine the physical cause of rejection.

The summary is saved locally in `results/unclassified_thesis_validation_1m/report.txt`. The detailed `tracks.csv`, including event identifiers and measurements, stays local.

## Earlier 100k validation results

Both methods were evaluated on the same 11,315 selected tracks.

| Measure | Bethe–Bloch | Random Forest |
|---|---:|---:|
| Accuracy | 99.16% | 99.89% |
| Macro-F1 | 0.9772 | 0.9731 |
| Unclassified tracks | 85 | 0 |
| Incorrect charge assignments | 10 | 13 |

Unclassified tracks count as failures in accuracy and recall. Always predicting Z = 6 gives 95.93% accuracy on this validation set.

Random Forest has higher accuracy, while the baseline has slightly higher macro-F1. Neither method is better on every measure. The lighter-charge samples are small, including only 21 candidate Z = 4 tracks.

![Validation confusion matrices](method_comparison_validation.png)

The full comparison is in [validation_report.txt](validation_report.txt). The separate Random Forest figure is [random_forest_validation_confusion.png](random_forest_validation_confusion.png).

Here, **recall** means correct assignments divided by all selected tracks with that candidate true charge. **Purity**, or precision, means correct assignments divided by all tracks predicted as that charge. These are selected-track identification measures, not total detector or reconstruction efficiency.

I estimated intervals by resampling whole validation events 1,000 times. These preserve tracks from the same event, but intervals can collapse to 100–100% when no errors were observed. That does not establish perfect performance or zero uncertainty. The results are in [charge_metrics_validation.txt](charge_metrics_validation.txt).

## Earlier 100k checks against the C++ code

The Python charge equation was compared with the `ComputeCharge` function bodies extracted from `MyAnalysis.C` and `MyChargeComparison.C`. Both received the same inputs, corrected ToF and energy scale as Python.

All 11,315 validation tracks agreed within the chosen tolerance, before and after calibration. The largest absolute difference was about 2.7 × 10⁻¹⁵. This checks the calculation, not the original event loops, selections, calibration or MC labels.

The two C++ files use different rules for overlapping windows. No validation track entered multiple windows with the current saved calibration, so the rules gave the same predictions in this check.

I also applied the original C++ fitting settings to the current common training sample. Only Z = 2 and Z = 6 met the 1,000-entry requirement. Four classes therefore had no fitted windows. That diagnostic run gave 97.08% accuracy, macro-F1 0.3326 and 330 unclassified tracks. It does not reproduce the thesis results or show that one programming language is better.

Saved checks:

- [Charge-equation agreement](charge_equation_check.txt)
- [Overlapping-window check](overlap_rule_check.txt)
- [Fitting-settings comparison](fit_settings_comparison.txt)

## Earlier 100k angle comparison

Stored angles are converted from radians to degrees, following `MyAnalysis.C`. The dataset units still need independent confirmation.

I used two broad reconstructed-angle bins because several charge samples are small:

| Candidate Z | Below 2° | 2° or above |
|---|---:|---:|
| 1 | 13 | 103 |
| 2 | 30 | 195 |
| 3 | 11 | 24 |
| 4 | 10 | 11 |
| 5 | 49 | 14 |
| 6 | 10,695 | 160 |

![Recall and purity by angle with approximate Wilson intervals](plots/angle_comparison_validation_intervals.png)

The labels show correct tracks divided by the relevant total. Error bars are approximate 95% Wilson intervals, treating tracks as independent. They do not include correlations within events or uncertainty in timing, calibration or MC labels.

For example, 11/11 gives a measured recall of 100%, but its Wilson interval is about 74.1–100%. The sample is too small to establish perfect performance.

Most observed differences occur below 2° in this sample. The charge populations differ strongly between bins, so this is not enough to conclude that performance improves with angle. Counts and point estimates are in [angle_comparison_validation.txt](angle_comparison_validation.txt).

## Earlier 100k unclassified tracks

All 85 baseline rejections have candidate Z = 6 and valid charge calculations. Every estimate is above the upper carbon window, which ends at about 6.588. Their estimates range from 6.589 to 8.859.

Random Forest assigns Z = 6 to all 85, agreeing with the candidate labels. This agreement does not independently confirm those labels.

![Candidate carbon tracks and baseline rejections](plots/carbon_rejections_validation.png)

Many rejected tracks have large or unequal energy losses in the two layers. Most are at small reconstructed angles. These patterns do not establish the physical cause of rejection. A comparison of ToF and track length with accepted tracks remains to be done.

The summary is in [unclassified_validation_report.txt](unclassified_validation_report.txt). Individual track details are kept locally.

## Earlier 100k scripts

| Script | Purpose |
|---|---|
| `inspect_mc.py` | Check indices and candidate charge counts |
| `inspect_features.py` | Check measurement ranges and numerical validity |
| `plot_energy_tof.py` | Make the initial energy-loss versus ToF plot |
| `prepare_dataset.py` | Save selected tracks to CSV |
| `split_dataset.py` | Split tracks by source file and event |
| `train_random_forest.py` | Train the first model and evaluate validation tracks |
| `bethe_bloch_baseline.py` | Fit and evaluate the adapted physics baseline |
| `check_charge_equations.py` | Compare Python and extracted C++ charge functions |
| `compare_fit_settings.py` | Check the original fitting settings on the common sample |
| `compare_charge_metrics.py` | Calculate recall, purity and event-bootstrap intervals |
| `compare_angle_bins.py` | Calculate metrics in two angle bins |
| `inspect_unclassified_tracks.py` | Inspect baseline rejections and RF predictions |
| `plot_confusion_matrix.py` | Plot the Random Forest confusion matrix |
| `plot_method_comparison.py` | Plot both methods' confusion matrices |
| `plot_first_tree.py` | Display the upper levels of one trained tree |
| `plot_angle_intervals.py` | Add approximate Wilson intervals to the angle plot |
| `plot_carbon_rejections.py` | Plot measurements for candidate carbon tracks |

Initial inspection summaries are saved in `inspection_10000.txt` and `feature_summary_10000.txt`. Figures are in `plots/` and, for some earlier outputs, the repository's main folder.

## One-million-event scripts

| Script | Purpose |
|---|---|
| `prepare_dataset_1m.py` | Save selected tracks from the first million events |
| `split_dataset_1m.py` | Extend the split while preserving old event assignments |
| `train_random_forest_1m.py` | Train RF with the same initial settings |
| `bethe_bloch_baseline_1m.py` | Fit and evaluate the adapted baseline |
| `compare_charge_metrics_1m.py` | Adapted-baseline metrics and event-bootstrap intervals |
| `compare_angle_bins_1m.py` | Adapted-baseline and RF metrics in two angle bins |
| `plot_angle_intervals_1m.py` | Add approximate Wilson intervals |
| `plot_method_comparison_1m.py` | Plot the adapted-baseline comparison |
| `prepare_thesis_calibration_1m.py` | Read the broader calibration population within training events |
| `bethe_bloch_thesis_1m.py` | Fit and evaluate the thesis-settings baseline |
| `plot_method_comparison_thesis_1m.py` | Plot the main comparison |
| `compare_charge_metrics_thesis_1m.py` | Main per-charge metrics and event-bootstrap intervals |
| `inspect_unclassified_tracks_thesis_1m.py` | Inspect the 944 baseline rejections |
| `plot_carbon_rejections_thesis_1m.py` | Plot candidate carbon tracks and baseline assignments |
| `compare_thesis_windows_1m.py` | Compare three window widths on validation data |
| `evaluate_thesis_test_1m.py` | Evaluate the two fixed methods on the reserved test set |

## Environment and running

I use Ubuntu through WSL, Python 3.12 and ROOT 6.36.000, with NumPy, Matplotlib, scikit-learn, SciPy and joblib. PyROOT must be available to Ubuntu's Python before creating the environment.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install numpy matplotlib scikit-learn scipy joblib
```

After updating the local ROOT path, if needed, a fresh run starts with:

```bash
python inspect_mc.py
python inspect_features.py
python plot_energy_tof.py
python prepare_dataset.py
python split_dataset.py
python train_random_forest.py
python bethe_bloch_baseline.py
```

The inspection scripts read up to 10,000 events. Dataset preparation reads up to 100,000. Some scripts stop if their output already exists, so existing datasets, splits and models should be kept rather than regenerated during routine code edits.

The check and plotting scripts use the saved local outputs. Several import calculation functions from `bethe_bloch_baseline.py`, which runs its analysis only when called directly. `compare_fit_settings.py` also needs the extracted C++ functions in `check_charge_equations.py`. The angle-interval plot reads the counts saved by `compare_angle_bins.py`.

For the 1M extension, the preparation and training scripts use separate output paths. The thesis comparison then runs in this order:

```bash
python prepare_thesis_calibration_1m.py
python bethe_bloch_thesis_1m.py
python plot_method_comparison_thesis_1m.py
python compare_charge_metrics_thesis_1m.py
python inspect_unclassified_tracks_thesis_1m.py
python plot_carbon_rejections_thesis_1m.py
```

These commands require the existing 1M splits and saved RF model. Preparation and fitting stop if their output already exists. Do not rerun them just to edit comments or update this README. The report, inspection and plotting scripts use saved results without retraining.

## Charge-window check on validation data

I kept the calibration and Random Forest fixed and compared three choices for the Bethe–Bloch windows on the same validation tracks.

| Method | Accuracy | Macro-F1 | Unclassified tracks |
|---|---:|---:|---:|
| Bethe–Bloch ±3σ | 98.73% | 0.9611 | 1,451 |
| Bethe–Bloch ±4σ | 99.12% | 0.9613 | 944 |
| Bethe–Bloch ±5σ | 99.21% | 0.9502 | 758 |
| Random Forest | 99.89% | 0.9688 | 0 |

Widening the window from ±4σ to ±5σ reduced the number of unclassified tracks from 944 to 758. Z = 5 purity dropped from 88.33% to 77.47%. I kept ±4σ as the reference because it was the window I used in my thesis. [Window-width report](thesis_window_check_1m.txt)

## Reserved test results

I evaluated the saved ±4σ baseline and Random Forest on the same 124,613 selected tracks from 122,897 reserved events. The test script checks for overlap with the training and validation events.

| Measure | Thesis-settings Bethe–Bloch | Random Forest |
|---|---:|---:|
| Accuracy | 99.10% | 99.90% |
| Macro-F1 | 0.9709 | 0.9740 |
| Unclassified tracks | 988 | 0 |
| Z = 4 recall | 100.00% | 99.54% |
| Z = 4 purity | 85.83% | 89.30% |
| Z = 6 recall | 99.11% | 99.92% |

Random Forest matched the candidate Monte Carlo charge for 983 of the 988 tracks outside the Bethe–Bloch windows. For Z = 4, it correctly identified 217 of 218 tracks, compared with 218 of 218 for Bethe–Bloch. Its Z = 4 predictions had fewer tracks from other charges, which gave it higher purity. [Reserved test report](thesis_test_report_1m.txt)

The two scripts use the saved calibration and model:

```bash
python compare_thesis_windows_1m.py
python evaluate_thesis_test_1m.py
```

## Conclusion and remaining work

On the reserved Monte Carlo sample, Random Forest had higher accuracy and macro-F1. Much of the gain came from tracks outside the fitted Bethe–Bloch windows. I found that widening the baseline windows accepted more tracks on validation data, but it also lowered purity for some lighter charges.

The thesis-settings angle comparison also remains to be done. The existing 1M angle figures belong to the adapted-baseline comparison and should not be presented as thesis-settings results.

I use `MC_goodParticle == 1` following my supervisor's guidance and the selection described in my thesis. The supplied C++ source confirms the 2.78 ns subtraction and direct MC-index convention used here. I still need to check the branch units, timing convention and reconstruction version against the documentation for this file.

Experimental data are a possible later extension. Yields, cross sections and total reconstruction efficiency have not been evaluated in this ML project.

## About this project

I started this project after my MSc to practise Python and machine learning with a problem I knew from my thesis. The results are from my own analysis of the simulated sample.
