"""Check measurement ranges in the first 10,000 MC events."""

import math
from collections import Counter

import ROOT
import numpy as np


def main():
    file_path = "/home/footuser/foot_analysis_tutorial/data/CNAONOV_25_flat.root"

    root_file = ROOT.TFile.Open(file_path, "READ")
    if not root_file or root_file.IsZombie():
        raise RuntimeError("Cannot open ROOT file")

    tree = root_file.Get("OuTree")
    if not tree:
        raise RuntimeError("Cannot find OuTree")

    branches = [
        "GLBtracks", "GLBtrackTWid", "GLBtrackMCID",
        "GLBtrackLength", "GLBtrackTheta", "TWPoints",
        "TWDe1Point", "TWDe2Point", "TWTOF",
        "MC_Charge", "MC_goodParticle"
    ]

    # Read only the branches needed for this check.
    tree.SetBranchStatus("*", 0)
    for name in branches:
        if not tree.GetBranch(name):
            raise RuntimeError(f"Missing branch: {name}")
        tree.SetBranchStatus(name, 1)

    values = {
        "dE1 (raw)": [],
        "dE2 (raw)": [],
        "ToF (stored)": [],
        "Length (stored)": [],
        "Theta (stored)": []
    }
    counts = Counter()
    charges = Counter()

    n_events = min(10000, int(tree.GetEntries()))

    for entry in range(n_events):
        if tree.GetEntry(entry) <= 0:
            raise RuntimeError(f"Cannot read entry {entry}")

        n_tracks = int(tree.GLBtracks)
        track_vectors = [
            tree.GLBtrackTWid, tree.GLBtrackMCID,
            tree.GLBtrackLength, tree.GLBtrackTheta
        ]
        if any(len(v) != n_tracks for v in track_vectors):
            counts["events with track-vector mismatch"] += 1
            continue

        # Count TW usage before applying the MC selection.
        tw_counts = Counter(
            int(twid) for twid in tree.GLBtrackTWid
            if 0 <= int(twid) < int(tree.TWPoints)
        )

        for itr in range(n_tracks):
            twid = int(tree.GLBtrackTWid[itr])
            mcid = int(tree.GLBtrackMCID[itr])

            if not 0 <= mcid < len(tree.MC_Charge):
                continue
            if not 0 <= mcid < len(tree.MC_goodParticle):
                continue
            if int(tree.MC_goodParticle[mcid]) != 1:
                continue

            # The direct-index MC matching still needs confirmation.
            z = int(tree.MC_Charge[mcid])
            if not 1 <= z <= 6:
                continue

            if not 0 <= twid < int(tree.TWPoints):
                continue
            if any(twid >= len(v) for v in [
                tree.TWDe1Point, tree.TWDe2Point, tree.TWTOF
            ]):
                continue
            if tw_counts[twid] != 1:
                continue

            row = [
                float(tree.TWDe1Point[twid]),
                float(tree.TWDe2Point[twid]),
                float(tree.TWTOF[twid]),
                float(tree.GLBtrackLength[itr]),
                float(tree.GLBtrackTheta[itr])
            ]

            # Count selected tracks before checking each measurement.
            counts["selected tracks"] += 1
            charges[z] += 1

            # Keep finite values for each feature and count the invalid ones.
            for name, value in zip(values, row):
                if math.isfinite(value):
                    values[name].append(value)
                else:
                    counts[f"nonfinite: {name}"] += 1

    print(f"\nEvents inspected: {n_events}")
    for name, count in counts.items():
        print(f"{name}: {count}")

    print("\nFeature ranges, finite values only")
    print("Feature | N | min | 1% | median | 99% | max | <= 0")

    for name, data in values.items():
        if not data:
            print(f"{name}: no finite values")
            continue

        array = np.array(data)
        low, median, high = np.percentile(array, [1, 50, 99])
        print(
            f"{name} | {len(array)} | {array.min():.5g} | "
            f"{low:.5g} | {median:.5g} | {high:.5g} | "
            f"{array.max():.5g} | {np.count_nonzero(array <= 0)}"
        )

    print("\nSelected candidate charges:")
    for z in range(1, 7):
        print(f"Z={z}: {charges[z]}")

    root_file.Close()


if __name__ == "__main__":
    main()
