# CNAO Fragment-Charge Identification with Machine Learning

This is an ongoing project where I am learning to use machine learning for nuclear fragment-charge identification.

The project builds on my MSc thesis on carbon-ion fragmentation in the FOOT experiment at the University of Bologna. In my thesis, I used ROOT/C++ to analyse Monte Carlo and experimental CNAO data.

## Aim

I want to compare machine learning with my existing Bethe–Bloch-based charge reconstruction for Z = 1–6.

I am interested in whether ML can improve charge identification and where each method has difficulties. The comparison with the physics method has not been completed yet.

## Work completed

So far, I have:

- Used PyROOT to inspect the ROOT tree and relevant branches.
- Checked matching indices and measurement ranges.
- Made an exploratory energy-loss versus time-of-flight plot.
- Prepared a dataset from the first 100,000 MC events.
- Split the selected tracks into training, validation and test sets, keeping tracks from the same event together.
- Trained a first Random Forest model.
- Saved its validation report and confusion matrix.

## Data

The ROOT datasets and generated CSV files are stored locally and are not included in this repository.

The current work uses the `OuTree` tree in `CNAONOV_25_flat.root`. The scripts contain my local input path, which would need to be changed to run them with another authorised copy of the data.

The first 100,000 events produced 83,804 selected tracks:

| Candidate charge Z | Selected tracks |
|---|---:|
| 1 | 950 |
| 2 | 1,629 |
| 3 | 252 |
| 4 | 150 |
| 5 | 338 |
| 6 | 80,485 |
| **Total** | **83,804** |

Most tracks have candidate charge Z = 6. This imbalance is important when interpreting the results.

## Model inputs

The first Random Forest uses four measurements:

| CSV column | ROOT branch | Measurement |
|---|---|---|
| `de1_raw` | `TWDe1Point` | Energy loss in the first TW layer |
| `de2_raw` | `TWDe2Point` | Energy loss in the second TW layer |
| `tof_stored` | `TWTOF` | Stored time of flight |
| `length_stored` | `GLBtrackLength` | Reconstructed track length |

These values are used as stored. I have not applied a timing offset or an energy-scale correction in this model.

`GLBtrackTheta` is also saved so that I can later study performance versus angle. It is not an input to the first model.

MC truth quantities, event identifiers, matching IDs, reconstructed charge and `MC_goodParticle` are not model inputs.

## Candidate labels and track selection

The scripts follow the matching convention used in my existing analysis:

```python
twid = GLBtrackTWid[itr]
mcid = GLBtrackMCID[itr]
candidate_Z = MC_Charge[mcid]
```

The direct-index interpretation of `mcid` still needs independent confirmation from the dataset producer or matching documentation. I therefore refer to these as candidate labels.

For dataset preparation, I require:

- Consistent track-vector lengths.
- Valid MC and TW indices.
- Candidate charge between 1 and 6.
- `MC_goodParticle == 1`, following my supervisor's guidance.
- A TW point used by exactly one reconstructed track in the event.
- Finite energy-loss, ToF, track-length and angle values.

The physical definition of `MC_goodParticle` still needs to be documented. This flag is used only for selecting MC tracks.

## Exploratory plot

I first inspected 10,000 events and selected 8,335 tracks for the exploratory plot.

![Energy loss versus stored ToF](plots/energy_vs_tof_mc_10000.png)

The candidate charges form visible bands. Some unusual values are also present and have been kept for investigation.

This plot helped me inspect the data before training. It does not confirm the matching convention or the physical units.

## Training, validation and test sets

Tracks are grouped by source file and event entry before splitting. This keeps tracks from the same event in one set.

The split uses random seed 42. The first 10,000 events had already been inspected, so their selected tracks are kept in training and excluded from validation and testing.

| Set | Selected tracks |
|---|---:|
| Training | 61,163 |
| Validation | 11,315 |
| Test | 11,326 |
| **Total** | **83,804** |

The test set has been saved but has not been used for model evaluation or model selection.

## First Random Forest

For the first model, I used:

- 100 trees.
- Maximum tree depth of 12.
- Minimum of 2 samples per leaf.
- Balanced class weights.
- Random seed 42.

I evaluated it on the validation set.

| Validation measure | Result |
|---|---:|
| Accuracy | 99.89% |
| Macro-F1 | 0.9731 |
| Accuracy from always predicting Z = 6 | 95.93% |

The model made 13 incorrect predictions among 11,315 validation tracks.

### Results by candidate charge

| Candidate charge Z | Precision | Recall | F1-score | Validation tracks |
|---|---:|---:|---:|---:|
| 1 | 0.9915 | 1.0000 | 0.9957 | 116 |
| 2 | 1.0000 | 0.9956 | 0.9978 | 225 |
| 3 | 0.8974 | 1.0000 | 0.9459 | 35 |
| 4 | 0.9524 | 0.9524 | 0.9524 | 21 |
| 5 | 0.9000 | 1.0000 | 0.9474 | 63 |
| 6 | 1.0000 | 0.9990 | 0.9995 | 10,855 |

![First Random Forest validation confusion matrix](random_forest_validation_confusion.png)

The left panel shows track counts. The right panel shows percentages within each candidate true-charge class.

These are preliminary results using provisional MC labels. The lighter charges have small validation samples, especially Z = 4 with only 21 tracks. A recall of 100% in a small sample does not establish perfect performance.

The recall reported here applies to the selected tracks. It is not the total detector or reconstruction efficiency.

The full output is saved in [validation_report.txt](validation_report.txt).

## Things I still need to check

- The meaning and indexing convention of `GLBtrackMCID`.
- The physical definition of `MC_goodParticle`.
- Stored energy-loss, ToF, track-length and angle units.
- Timing conventions in MC and experimental data.
- The origin and reconstruction version of the MC file.

I also need to resolve the timing convention before implementing the physics comparison. The analysis versions I have reviewed do not all handle stored ToF in the same way.

The high validation scores do not yet show how the model will perform on experimental data or whether it improves on Bethe–Bloch reconstruction.

## Next steps

My next step is to study where the two methods make mistakes, including performance versus angle and the tracks left unclassified by the baseline.

For a fair comparison, I plan to:

- Fit the baseline energy scale and charge windows using training events only.
- Include rejected or unclassified baseline tracks in the results.
- Compare per-charge precision, recall, macro-F1 and confusion matrices.
- Study performance versus angle.
- Keep the test set separate until the model choices are finished.

I may also try logistic regression as a simpler model.

Experimental data could help me study differences between simulation and measurements. Accuracy on experimental data would need independent charge labels.

## Files

| File | Purpose |
|---|---|
| `inspect_mc.py` | Checks indices and counts candidate MC labels |
| `inspect_features.py` | Summarises measurement ranges |
| `plot_energy_tof.py` | Creates the exploratory scatter plot |
| `prepare_dataset.py` | Saves selected MC tracks to a local CSV file |
| `split_dataset.py` | Creates event-grouped training, validation and test sets |
| `train_random_forest.py` | Trains the first model and saves validation results |
| `plot_confusion_matrix.py` | Plots the model's validation confusion matrix |
| `inspection_10000.txt` | Saved initial MC inspection output |
| `feature_summary_10000.txt` | Saved initial feature summary |
| `validation_report.txt` | First Random Forest validation report |
| `random_forest_validation_confusion.png` | Validation confusion matrix |
| `plots/` | Initial exploratory figure |

## Environment and running

I use Ubuntu through WSL, Python 3.12 and ROOT 6.36.000, with NumPy, Matplotlib, scikit-learn and joblib.

PyROOT must be available to the Ubuntu Python installation before creating the environment.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install numpy matplotlib scikit-learn joblib
```

After changing the local dataset path, if needed, the initial inspection scripts can be run with:

```bash
python inspect_mc.py
python inspect_features.py
python plot_energy_tof.py
```

The dataset and first model are prepared with:

```bash
python prepare_dataset.py
python split_dataset.py
python train_random_forest.py
python plot_confusion_matrix.py
```

The preparation script currently reads up to 100,000 events. The split and training scripts use the locally generated files.

Some scripts stop if their output already exists to avoid replacing previous work. The trained model is saved locally and is not included in this repository.

## First comparison with Bethe–Bloch reconstruction

I have now added a first Bethe–Bloch baseline and compared it with the Random Forest on the same 11,315 validation tracks.

The baseline uses a 2.78 ns ToF correction from my existing `MyAnalysis.C`. This remains an assumption to confirm. The energy scale and Gaussian charge peaks are fitted using training data only.

I use charge windows of mean ±4σ. If more than one window accepts a track, I choose the closest fitted mean. Tracks outside all windows remain unclassified.

For this smaller sample, I allowed fits with at least 50 tracks instead of the 1,000 required in `MyChargeComparison`. This makes the baseline an adapted version of my earlier analysis.

| Validation measure | Bethe–Bloch | Random Forest |
|---|---:|---:|
| Overall accuracy | 99.16% | 99.89% |
| Macro-F1 | 0.9772 | 0.9731 |
| Unclassified tracks | 85 | 0 |
| Incorrect charge assignments | 10 | 13 |

Unclassified tracks count as failures in the overall accuracy.

The Random Forest has higher overall accuracy, while the baseline has a slightly higher macro-F1. The baseline leaves 85 candidate carbon tracks unclassified. These results do not give a clear winner across all measures.

The lighter-charge validation samples are still small. The label and timing conventions also need confirmation, so I treat this as a preliminary comparison. The test set has not been used.

![Training charge peaks](bethe_bloch_training_peaks.png)

![Validation comparison](method_comparison_validation.png)

The full comparison is saved in [validation_report.txt](validation_report.txt).

## About this project

I am developing this project step by step to learn ML and compare it fairly with a physics-based method.

This repository records my progress. It is a personal learning project and does not present official FOOT collaboration results.
