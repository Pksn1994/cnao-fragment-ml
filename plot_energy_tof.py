"""Plot stored ToF against summed energy loss for the first 10,000 MC events."""

import math
from collections import Counter
from pathlib import Path

import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    file_path = "/home/footuser/foot_analysis_tutorial/data/CNAONOV_25_flat.root"

    root_file = ROOT.TFile.Open(file_path, "READ")
    if not root_file or root_file.IsZombie():
        raise RuntimeError("Cannot open the ROOT file")

    tree = root_file.Get("OuTree")
    if not tree:
        raise RuntimeError("Cannot find OuTree")

    branches = [
        "GLBtracks", "GLBtrackTWid", "GLBtrackMCID", "TWPoints",
        "TWDe1Point", "TWDe2Point", "TWTOF",
        "MC_Charge", "MC_goodParticle"
    ]

    tree.SetBranchStatus("*", 0)
    for name in branches:
        if not tree.GetBranch(name):
            raise RuntimeError(f"Missing branch: {name}")
        tree.SetBranchStatus(name, 1)

    # Keep separate ToF and energy-loss lists for each charge.
    tof_values = {z: [] for z in range(1, 7)}
    energy_values = {z: [] for z in range(1, 7)}
    counts = Counter()

    n_events = min(10000, int(tree.GetEntries()))

    for entry in range(n_events):
        if tree.GetEntry(entry) <= 0:
            raise RuntimeError(f"Cannot read entry {entry}")

        n_tracks = int(tree.GLBtracks)
        if (
            len(tree.GLBtrackTWid) != n_tracks
            or len(tree.GLBtrackMCID) != n_tracks
        ):
            counts["events with track-vector mismatch"] += 1
            continue

        # Count TW usage before applying the MC cuts.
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

            # Use the existing MC matching convention, which still needs confirmation.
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
                counts["selected tracks rejected for shared TW"] += 1
                continue

            tof = float(tree.TWTOF[twid])
            energy = (
                float(tree.TWDe1Point[twid])
                + float(tree.TWDe2Point[twid])
            )

            if not (math.isfinite(tof) and math.isfinite(energy)):
                counts["nonfinite measurement pairs"] += 1
                continue

            tof_values[z].append(tof)
            energy_values[z].append(energy)

    root_file.Close()

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["tab:blue", "tab:orange", "tab:green",
              "tab:red", "tab:purple", "tab:brown"]

    # Draw carbon first so the less common charges remain visible.
    for z in [6, 5, 4, 3, 2, 1]:
        ax.scatter(
            tof_values[z],
            energy_values[z],
            s=12,
            alpha=0.5,
            color=colors[z - 1],
            label=f"Candidate Z={z} (n={len(tof_values[z])})"
        )

    ax.set_xlabel("Stored TWTOF (no offset subtracted, units pending)")
    ax.set_ylabel("TWDe1Point + TWDe2Point (raw units)")
    ax.set_title("Exploratory MC sample: first 10,000 events")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    fig.text(
        0.5, 0.01,
        "MC_goodParticle = 1, valid indices, unique TW. "
        "MC matching convention pending confirmation.",
        ha="center", fontsize=8
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])

    output_dir = Path("plots")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "energy_vs_tof_mc_10000.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    print(f"Events inspected: {n_events}")
    for z in range(1, 7):
        print(f"Candidate Z={z}: {len(tof_values[z])} plotted tracks")
    for name, count in counts.items():
        print(f"{name}: {count}")
    print(f"Plot saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
