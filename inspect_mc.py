"""Check matching indices and candidate charge counts in 10,000 MC events."""

from collections import Counter

import ROOT


def main():
    file_path = "/home/footuser/foot_analysis_tutorial/data/CNAONOV_25_flat.root"

    root_file = ROOT.TFile.Open(file_path, "READ")
    if not root_file or root_file.IsZombie():
        raise RuntimeError("Cannot open the ROOT file")

    tree = root_file.Get("OuTree")
    if not tree:
        raise RuntimeError("Cannot find OuTree")

    branches = [
        "ev", "GLBtracks", "GLBtrackTWid", "GLBtrackMCID",
        "GLBtrackLength", "GLBtrackTheta", "TWPoints",
        "TWDe1Point", "TWDe2Point", "TWTOF",
        "MC_Charge", "MC_goodParticle"
    ]

    # Read only the branches used in this check.
    tree.SetBranchStatus("*", 0)
    for name in branches:
        if not tree.GetBranch(name):
            raise RuntimeError(f"Missing branch: {name}")
        tree.SetBranchStatus(name, 1)

    n_events = min(10000, int(tree.GetEntries()))
    counts = Counter()
    charges = Counter()
    good_charges = Counter()
    examples = []

    for entry in range(n_events):
        if tree.GetEntry(entry) <= 0:
            raise RuntimeError(f"Cannot read entry {entry}")

        counts["events"] += 1
        n_tracks = int(tree.GLBtracks)

        track_vectors = [
            tree.GLBtrackTWid, tree.GLBtrackMCID,
            tree.GLBtrackLength, tree.GLBtrackTheta
        ]

        if any(len(v) != n_tracks for v in track_vectors):
            counts["events with track-vector size mismatch"] += 1
            continue

        # Count how many tracks use each valid TW point.
        tw_counts = Counter(
            int(twid) for twid in tree.GLBtrackTWid
            if 0 <= int(twid) < int(tree.TWPoints)
        )

        for itr in range(n_tracks):
            counts["tracks checked"] += 1
            twid = int(tree.GLBtrackTWid[itr])
            mcid = int(tree.GLBtrackMCID[itr])

            mc_ok = 0 <= mcid < len(tree.MC_Charge)
            tw_ok = (
                0 <= twid < int(tree.TWPoints)
                and twid < len(tree.TWDe1Point)
                and twid < len(tree.TWDe2Point)
                and twid < len(tree.TWTOF)
            )

            if not mc_ok:
                counts["invalid MC indices"] += 1
            if not tw_ok:
                counts["invalid TW indices"] += 1
            if not (mc_ok and tw_ok):
                continue

            counts["tracks with valid indices"] += 1
            # Use the existing matching convention, which still needs confirmation.
            z = int(tree.MC_Charge[mcid])

            if not 1 <= z <= 6:
                counts["matched charges outside 1-6"] += 1
                continue

            charges[z] += 1

            # Count goodParticle tracks separately, without removing the others.
            if mcid < len(tree.MC_goodParticle):
                if int(tree.MC_goodParticle[mcid]) == 1:
                    good_charges[z] += 1
            else:
                counts["missing goodParticle index"] += 1

            # Record shared TW points rather than rejecting them here.
            if tw_counts[twid] > 1:
                counts["Z 1-6 tracks sharing a TW point"] += 1

            if len(examples) < 5:
                examples.append((
                    entry, int(tree.ev), itr, twid, mcid, z,
                    float(tree.TWDe1Point[twid]),
                    float(tree.TWDe2Point[twid]),
                    float(tree.TWTOF[twid]),
                    float(tree.GLBtrackLength[itr]),
                    float(tree.GLBtrackTheta[itr])
                ))

    print("\nInspection summary")
    for name, count in counts.items():
        print(f"{name}: {count}")

    print("\nCandidate labels using MC_Charge[mcid]")
    print("Z | valid matched tracks | also MC_goodParticle == 1")
    for z in range(1, 7):
        print(f"{z} | {charges[z]} | {good_charges[z]}")

    print("\nFirst five Z 1-6 examples, stored values")
    print("entry, ev, track, twid, mcid, Z, dE1, dE2, ToF, length, theta")
    for example in examples:
        print(example)

    print("\nIndex checks do not prove the MC matching convention.")
    root_file.Close()


if __name__ == "__main__":
    main()
