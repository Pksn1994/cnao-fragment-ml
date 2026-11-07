# CNAO Fragment-Charge Identification with Machine Learning

This is an ongoing project where I am learning to use machine learning for nuclear fragment-charge identification.

The project builds on my MSc thesis on carbon-ion fragmentation in the FOOT experiment at the University of Bologna. My thesis used ROOT/C++ to analyse Monte Carlo and experimental CNAO data.

## Aim

I want to compare machine learning with my existing Bethe–Bloch-based charge reconstruction for Z = 1–6.

The question is whether ML can improve charge identification, and under which conditions. I do not assume that ML will perform better.

## Current progress

So far, I have:

- Set up a separate Python environment in Ubuntu through WSL.
- Used PyROOT to inspect the ROOT tree and relevant branches.
- Checked matching-index bounds in a small MC sample.
- Inspected the first 10,000 events.
- Counted candidate charge labels.
- Plotted energy loss against stored time of flight.
- Checked the ranges and numerical validity of the proposed inputs.

No ML models have been trained yet.

## Data

The ROOT datasets are stored locally and are not included in this repository.

The current inspection uses the `OuTree` tree in `CNAONOV_25_flat.root`. The original file remains in its existing location.

The scripts currently contain my local input path. Anyone with authorised access to a compatible dataset would need to change that path.

## Measurements

The initial ML inputs will be:

- `TWDe1Point`: energy loss in the first TW layer.
- `TWDe2Point`: energy loss in the second TW layer.
- `TWTOF`: stored time of flight.
- `GLBtrackLength`: reconstructed track length.

`GLBtrackTheta` will first be used to study performance versus angle. Adding it as an input is planned as a separate comparison.

MC truth quantities, matching IDs, reconstructed charge and `MC_goodParticle` will not be predictive inputs.

## Candidate labels and selection

The existing analysis uses:

    twid = GLBtrackTWid[itr]
    mcid = GLBtrackMCID[itr]
    candidate_Z = MC_Charge[mcid]

The inspection scripts follow this convention and check vector bounds. The direct-index interpretation of `mcid` still needs independent confirmation from the dataset producer or matching documentation.

For the exploratory MC plots, I require:

- Valid MC and TW indices.
- Candidate charge between 1 and 6.
- `MC_goodParticle == 1`, following my supervisor's guidance.
- A TW point used by exactly one reconstructed track in the event.
- Finite plotted measurements.

The physical definition of `MC_goodParticle` still needs to be documented. This flag applies only to MC data.

The inspection scripts print counts at different selection stages, so their totals can differ.

## First exploratory sample

In the first 10,000 events, the plotting selection gives:

| Candidate charge Z | Selected tracks |
|---|---:|
| 1 | 69 |
| 2 | 163 |
| 3 | 23 |
| 4 | 14 |
| 5 | 30 |
| 6 | 8,036 |
| Total | 8,335 |

Carbon dominates this sample. The lighter classes, especially Z = 4, have too few examples for a reliable six-class comparison at this stage.

All five inspected measurements are finite and positive for these 8,335 tracks. This does not establish their physical correctness.

## Exploratory plot

![Energy loss versus stored ToF](plots/energy_vs_tof_mc_10000.png)

The candidate charges form visible bands in energy loss and ToF. Some unusual values are also present and have been retained for investigation.

This plot is an exploratory check. It does not measure classification accuracy or prove that the matching convention is correct.

## Points still to verify

- The meaning and indexing convention of `GLBtrackMCID`.
- The physical definition of `MC_goodParticle`.
- Stored energy-loss, ToF, track-length and angle units.
- Timing conventions in MC and experimental data.
- The origin and reconstruction version of the MC file.

The existing MC analysis subtracts 2.78 ns from stored ToF before charge reconstruction. It also applies a truth-based energy scale.

The current exploratory plot uses stored ToF without subtraction and raw energy-loss values.

## Planned comparison

I plan to begin with logistic regression and random forests.

The physics baseline will use my existing Bethe–Bloch reconstruction and fitted charge windows. Its truth-based energy calibration and peak fits must use training events only.

For evaluation, I plan to:

- Keep related tracks from the same event in the same split.
- Use file/run and event identifiers where needed.
- Keep test events separate from calibration and model selection.
- Apply the same evaluation population to ML and the baseline.
- Report per-charge precision, recall, macro-F1 and confusion matrices.
- Study performance versus angle.
- Include baseline rejected or unclassified tracks in the comparison.
- Distinguish classification recall from total detector/reconstruction efficiency.

The first 10,000 inspected events are development data and will be excluded from the final test set.

Experimental data may help study model behaviour and simulation-to-data differences. It cannot establish accuracy without independent charge labels.

## Files

| File | Purpose |
|---|---|
| `inspect_mc.py` | Checks indices and counts candidate MC labels |
| `inspect_features.py` | Summarises measurement ranges |
| `plot_energy_tof.py` | Creates the exploratory scatter plot |
| `inspection_10000.txt` | Saved MC inspection output |
| `feature_summary_10000.txt` | Saved feature summary |
| `plots/` | Exploratory figures |

## Environment and running

The current setup uses Ubuntu through WSL, ROOT 6.36.000, Python, NumPy and Matplotlib.

PyROOT must be available to the Ubuntu Python installation before creating the environment.

Create and activate the environment:

    python3 -m venv --system-site-packages .venv
    source .venv/bin/activate
    python -m pip install numpy matplotlib

After updating the local dataset path if needed, run:

    python inspect_mc.py
    python inspect_features.py
    python plot_energy_tof.py

These scripts currently inspect only the first 10,000 events.

## About this project

I am developing this project step by step to learn ML and understand how to compare it fairly with a physics-based method.

This repository records my progress. It is a personal learning project and does not present official FOOT collaboration results.
