# CNAO Fragment-Charge Identification with Machine Learning

This is an ongoing project where I am learning to use machine learning for nuclear fragment-charge identification.

It builds on my MSc thesis on carbon-ion fragmentation in the FOOT experiment at the University of Bologna. In my thesis, I used ROOT/C++ to analyse Monte Carlo and experimental CNAO data.

## Aim

I want to compare a Random Forest with a Python adaptation of my Bethe–Bloch charge reconstruction for Z = 1–6. I am interested in where each method works well and where it makes mistakes.

The current results are from selected Monte Carlo tracks. The full comparison with my original C++ analysis is still ongoing.

## Work so far

- Inspected ROOT branches, matching indices and measurement ranges with PyROOT.
- Prepared selected tracks from the first 100,000 MC events.
- Made training, validation and test splits, keeping tracks from the same event together.
- Trained a first Random Forest and compared it with an adapted Bethe–Bloch baseline.
- Checked the Python charge equation against functions extracted from my C++ code.
- Compared fitting settings, per-charge recall and purity, and two broad angle bins.
- Inspected a tree from the forest and the tracks left unclassified by the baseline.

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

The definition of `MC_goodParticle` still needs to be documented. This selection applies only to MC data. The inspection scripts count tracks at different selection stages, so their totals can differ.

The first 100,000 events gave 83,804 selected tracks:

| Candidate Z | Tracks |
|---|---:|
| 1 | 950 |
| 2 | 1,629 |
| 3 | 252 |
| 4 | 150 |
| 5 | 338 |
| 6 | 80,485 |
| **Total** | **83,804** |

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

| Set | Tracks |
|---|---:|
| Training | 61,163 |
| Validation | 11,315 |
| Test | 11,326 |

The test set has not been used for evaluation or model selection.

## First exploratory plot

The initial plot uses 8,335 selected tracks from the first 10,000 events.

![Energy loss versus stored ToF](plots/energy_vs_tof_mc_10000.png)

Visible bands appear for the candidate charges. Unusual values have been retained for investigation. This plot does not confirm the MC matching convention or measurement units.

## Methods

### Random Forest

The first model uses 100 trees, a maximum depth of 12, at least 2 samples per leaf, balanced class weights and seed 42. These settings have not been tuned.

I also plotted the upper levels of the first tree to understand its decisions. The thresholds are learned from training data. The displayed class values are weighted contributions, not ordinary track counts.

![First tree, upper levels](plots/first_tree.png)

### Adapted Bethe–Bloch baseline

The baseline adds the two-layer energy losses and calculates speed from track length and corrected ToF. It uses a 2.78 ns subtraction from `MyAnalysis.C`. The physical timing convention still needs confirmation.

Initial Gaussian charge peaks and the energy scale are obtained from training data only. The fitted means and widths are scaled to define the calibrated windows, without a second fit. Tracks are accepted within mean ±4σ. If windows overlap, the closest accepted mean is chosen. Tracks outside every window remain unclassified.

For this sample, I used at least 50 tracks within the fit range, 28 bins and Gaussian likelihood fits. The original `MyChargeComparison.C` requires 1,000 histogram entries and uses different fitting settings. This is therefore an adaptation, rather than a full reproduction of the original analysis.

![Training charge peaks before calibration](bethe_bloch_training_peaks.png)

## Validation results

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

## Checks against the C++ code

The Python charge equation was compared with the `ComputeCharge` function bodies extracted from `MyAnalysis.C` and `MyChargeComparison.C`. Both received the same inputs, corrected ToF and energy scale as Python.

All 11,315 validation tracks agreed within the chosen tolerance, before and after calibration. The largest absolute difference was about 2.7 × 10⁻¹⁵. This checks the calculation, not the original event loops, selections, calibration or MC labels.

The two C++ files use different rules for overlapping windows. No validation track entered multiple windows with the current saved calibration, so the rules gave the same predictions in this check.

I also applied the original C++ fitting settings to the current common training sample. Only Z = 2 and Z = 6 met the 1,000-entry requirement. Four classes therefore had no fitted windows. That diagnostic run gave 97.08% accuracy, macro-F1 0.3326 and 330 unclassified tracks. It does not reproduce the thesis results or show that one programming language is better.

Saved checks:

- [Charge-equation agreement](charge_equation_check.txt)
- [Overlapping-window check](overlap_rule_check.txt)
- [Fitting-settings comparison](fit_settings_comparison.txt)

## First angle comparison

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

## Tracks left unclassified

All 85 baseline rejections have candidate Z = 6 and valid charge calculations. Every estimate is above the upper carbon window, which ends at about 6.588. Their estimates range from 6.589 to 8.859.

Random Forest assigns Z = 6 to all 85, agreeing with the candidate labels. This agreement does not independently confirm those labels.

![Candidate carbon tracks and baseline rejections](plots/carbon_rejections_validation.png)

Many rejected tracks have large or unequal energy losses in the two layers. Most are at small reconstructed angles. These patterns do not establish the physical cause of rejection. A comparison of ToF and track length with accepted tracks remains to be done.

The summary is in [unclassified_validation_report.txt](unclassified_validation_report.txt). Individual track details are kept locally.

## Files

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

## Conclusion from the first 100,000 events

This first study gave me a working comparison between Random Forest and an adapted Bethe–Bloch baseline. On the same 11,315 selected validation tracks, Random Forest had higher accuracy, 99.89% compared with 99.16%. The baseline had slightly higher macro-F1, 0.9772 compared with 0.9731. These results do not give one overall winner.

The baseline left 85 candidate carbon tracks unclassified because their calculated charges were above its fitted window. Random Forest assigned all 85 to Z = 6, matching their candidate MC labels. Many of these tracks had large or unequal energy losses in the two layers. I have not yet established the physical cause of these values.

The charge-equation check helped confirm that the Python and extracted C++ functions give the same estimates when they receive identical inputs. The fitting-settings check also showed why the current baseline must be described as an adaptation of the earlier analysis.

The lighter-charge validation samples are still small, especially after dividing them by angle. A measured recall of 100% in these samples does not establish perfect performance. The next step is to extend the sample to one million events and check whether the main findings remain consistent, using the same initial cuts and model settings and preserving the existing test holdout.

These conclusions apply to the selected MC validation tracks. Matching, units and timing assumptions still need confirmation. The test set remains unused.

## What remains

I use MC_goodParticle == 1 following my supervisor’s guidance, as in my previous MC analysis. I still need to document its physical definition and check the MC matching, measurement units, timing conventions and reconstruction version of the file.

I also want to understand the rejected tracks better, review uncertainties, and check sensitivity to calibration choices. More development data may be needed for the rare charges. Any extension must preserve the existing test holdout and keep related tracks together.

The test set will remain separate until the analysis choices are finished. Experimental data could help study simulation-to-data differences, but accuracy would need independent charge labels. Yields, cross-sections and total reconstruction efficiency have not been evaluated in this ML project.

## About this project

I am developing this project step by step to learn Python and ML and compare the methods fairly. This is a personal learning project and does not present official FOOT collaboration results.
