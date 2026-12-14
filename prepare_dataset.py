"""Save selected tracks from the first 100,000 MC events to a CSV file."""

import csv
import math
from collections import Counter
from pathlib import Path

import ROOT


def main():
    file_path = "/home/footuser/foot_analysis_tutorial/data/CNAONOV_25_flat.root"

    event_limit = 100000
    output_path = Path(f"data/mc_sample_{event_limit}.csv")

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

    # Read only the branches used to select and save tracks.
    tree.SetBranchStatus("*", 0)
    for name in branches:
        if not tree.GetBranch(name):
            raise RuntimeError(f"Missing branch: {name}")
        tree.SetBranchStatus(name, 1)

    n_events = min(event_limit, int(tree.GetEntries()))
    counts = Counter()
    charges = Counter()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Use "x" so an existing dataset is not overwritten.
    with output_path.open("x", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow([
            "source_file", "entry", "track_id", "tw_id", "mc_id",
            "de1_raw", "de2_raw", "tof_stored", "length_stored",
            "theta_stored", "z_candidate"
        ])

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

            # Count TW usage before applying the MC cuts.
            tw_counts = Counter(
                int(twid) for twid in tree.GLBtrackTWid
                if 0 <= int(twid) < int(tree.TWPoints)
            )

            for itr in range(n_tracks):
                counts["tracks checked"] += 1

                twid = int(tree.GLBtrackTWid[itr])
                mcid = int(tree.GLBtrackMCID[itr])

                if not (
                    0 <= mcid < len(tree.MC_Charge)
                    and mcid < len(tree.MC_goodParticle)
                ):
                    counts["invalid MC index"] += 1
                    continue

                if int(tree.MC_goodParticle[mcid]) != 1:
                    counts["not MC good particle"] += 1
                    continue

                # Follow the existing analysis; the matching still needs confirmation.
                z = int(tree.MC_Charge[mcid])
                if not 1 <= z <= 6:
                    counts["charge outside 1 to 6"] += 1
                    continue

                tw_vectors = [
                    tree.TWDe1Point, tree.TWDe2Point, tree.TWTOF
                ]

                if not (
                    0 <= twid < int(tree.TWPoints)
                    and all(twid < len(v) for v in tw_vectors)
                ):
                    counts["invalid TW index"] += 1
                    continue

                if tw_counts[twid] != 1:
                    counts["shared TW point"] += 1
                    continue

                measurements = [
                    float(tree.TWDe1Point[twid]),
                    float(tree.TWDe2Point[twid]),
                    float(tree.TWTOF[twid]),
                    float(tree.GLBtrackLength[itr]),
                    float(tree.GLBtrackTheta[itr])
                ]

                # Keep finite stored values without calibration or outlier cuts.
                if not all(math.isfinite(x) for x in measurements):
                    counts["nonfinite measurement"] += 1
                    continue

                writer.writerow([
                    Path(file_path).name, entry, itr, twid, mcid,
                    *measurements, z
                ])

                counts["saved tracks"] += 1
                charges[z] += 1

            if (entry + 1) % 10000 == 0:
                print(f"Read {entry + 1} of {n_events} events", flush=True)

    root_file.Close()

    print(f"\nEvents inspected: {n_events}")
    for name, count in counts.items():
        print(f"{name}: {count}")

    print("\nSaved candidate charges:")
    for z in range(1, 7):
        print(f"Z={z}: {charges[z]}")

    print(f"\nSaved to: {output_path.resolve()}")
    print("Entries 0 to 9999 are development events, excluded from final testing.")
    print("Split by source_file and entry so related tracks stay together.")
    print("IDs and truth labels must not be used as model inputs.")


if __name__ == "__main__":
    main()
"""Save selected tracks from the first 100,000 MC events to a CSV file."""

import csv
import math
from collections import Counter
from pathlib import Path

import ROOT


def main():
    file_path = "/home/footuser/foot_analysis_tutorial/data/CNAONOV_25_flat.root"

    event_limit = 100000
    output_path = Path(f"data/mc_sample_{event_limit}.csv")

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

    # Read only the branches used to select and save tracks.
    tree.SetBranchStatus("*", 0)
    for name in branches:
        if not tree.GetBranch(name):
            raise RuntimeError(f"Missing branch: {name}")
        tree.SetBranchStatus(name, 1)

    n_events = min(event_limit, int(tree.GetEntries()))
    counts = Counter()
    charges = Counter()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Use "x" so an existing dataset is not overwritten.
    with output_path.open("x", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow([
            "source_file", "entry", "track_id", "tw_id", "mc_id",
            "de1_raw", "de2_raw", "tof_stored", "length_stored",
            "theta_stored", "z_candidate"
        ])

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

            # Count TW usage before applying the MC cuts.
            tw_counts = Counter(
                int(twid) for twid in tree.GLBtrackTWid
                if 0 <= int(twid) < int(tree.TWPoints)
            )

            for itr in range(n_tracks):
                counts["tracks checked"] += 1

                twid = int(tree.GLBtrackTWid[itr])
                mcid = int(tree.GLBtrackMCID[itr])

                if not (
                    0 <= mcid < len(tree.MC_Charge)
                    and mcid < len(tree.MC_goodParticle)
                ):
                    counts["invalid MC index"] += 1
                    continue

                if int(tree.MC_goodParticle[mcid]) != 1:
                    counts["not MC good particle"] += 1
                    continue

                # Follow the existing analysis; the matching still needs confirmation.
                z = int(tree.MC_Charge[mcid])
                if not 1 <= z <= 6:
                    counts["charge outside 1 to 6"] += 1
                    continue

                tw_vectors = [
                    tree.TWDe1Point, tree.TWDe2Point, tree.TWTOF
                ]

                if not (
                    0 <= twid < int(tree.TWPoints)
                    and all(twid < len(v) for v in tw_vectors)
                ):
                    counts["invalid TW index"] += 1
                    continue

                if tw_counts[twid] != 1:
                    counts["shared TW point"] += 1
                    continue

                measurements = [
                    float(tree.TWDe1Point[twid]),
                    float(tree.TWDe2Point[twid]),
                    float(tree.TWTOF[twid]),
                    float(tree.GLBtrackLength[itr]),
                    float(tree.GLBtrackTheta[itr])
                ]

                # Keep finite stored values without calibration or outlier cuts.
                if not all(math.isfinite(x) for x in measurements):
                    counts["nonfinite measurement"] += 1
                    continue

                writer.writerow([
                    Path(file_path).name, entry, itr, twid, mcid,
                    *measurements, z
                ])

                counts["saved tracks"] += 1
                charges[z] += 1

            if (entry + 1) % 10000 == 0:
                print(f"Read {entry + 1} of {n_events} events", flush=True)

    root_file.Close()

    print(f"\nEvents inspected: {n_events}")
    for name, count in counts.items():
        print(f"{name}: {count}")

    print("\nSaved candidate charges:")
    for z in range(1, 7):
        print(f"Z={z}: {charges[z]}")

    print(f"\nSaved to: {output_path.resolve()}")
    print("Entries 0 to 9999 are development events, excluded from final testing.")
    print("Split by source_file and entry so related tracks stay together.")
    print("IDs and truth labels must not be used as model inputs.")


if __name__ == "__main__":
    main()
