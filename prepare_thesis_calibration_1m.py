"""Read the thesis calibration tracks from the assigned training events.

Keep valid MC and TW associations without the good-particle or unique-TW cuts.
Events absent from the existing split are left out. Validation and test events
are not read from the ROOT tree.
"""
import csv
from pathlib import Path

import ROOT


def main():
    root_path = Path('/home/footuser/foot_analysis_tutorial/data/CNAONOV_25_flat.root')
    output = Path('data/thesis_calibration_train_1m.csv')
    if output.exists():
        raise FileExistsError(f'{output} already exists')

    # Use the existing training assignments without changing the split.
    with Path('data/split_1000000/train.csv').open(newline='') as handle:
        events = {(r['source_file'], int(r['entry'])) for r in csv.DictReader(handle)}
    if not events or {source for source, entry in events} != {root_path.name}:
        raise ValueError('Expected training events from the configured ROOT file')
    entries = sorted(entry for source, entry in events)

    root_file = ROOT.TFile.Open(str(root_path), 'READ')
    if not root_file or root_file.IsZombie():
        raise RuntimeError('Cannot open the ROOT file')
    try:
        tree = root_file.Get('OuTree')
        if not tree:
            raise RuntimeError('Cannot find OuTree')
        length_name = next((name for name in ['GLBtrackLenght', 'GLBtrackLength']
                            if tree.GetBranch(name)), None)
        if length_name is None:
            raise RuntimeError('Cannot find the track-length branch')
        branches = ['GLBtracks', 'GLBtrackTWid', 'GLBtrackMCID', 'TWPoints',
                    'TWDe1Point', 'TWDe2Point', 'TWTOF', 'MC_Charge', length_name]
        tree.SetBranchStatus('*', 0)
        for name in branches:
            if not tree.GetBranch(name):
                raise RuntimeError(f'Missing branch: {name}')
            tree.SetBranchStatus(name, 1)
        if entries[0] < 0 or entries[-1] >= int(tree.GetEntries()):
            raise ValueError('Training entry is outside the ROOT tree')

        output.parent.mkdir(parents=True, exist_ok=True)
        counts = {z: 0 for z in range(1, 7)}
        with output.open('x', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['source_file', 'entry', 'track_id', 'tw_id', 'mc_id',
                             'de1_raw', 'de2_raw', 'tof_stored', 'length_stored',
                             'z_candidate'])
            for index, entry in enumerate(entries):
                if tree.GetEntry(entry) <= 0:
                    raise RuntimeError(f'Cannot read entry {entry}')
                lengths = getattr(tree, length_name)
                for track in range(int(tree.GLBtracks)):
                    if track >= len(tree.GLBtrackTWid) or track >= len(tree.GLBtrackMCID):
                        continue
                    twid = int(tree.GLBtrackTWid[track])
                    mcid = int(tree.GLBtrackMCID[track])
                    if not 0 <= mcid < len(tree.MC_Charge):
                        continue
                    z = int(tree.MC_Charge[mcid])
                    if not 1 <= z <= 6 or not 0 <= twid < int(tree.TWPoints):
                        continue
                    if any(twid >= len(v) for v in [tree.TWDe1Point, tree.TWDe2Point, tree.TWTOF]):
                        continue
                    length = float(lengths[track]) if track < len(lengths) else -1.0
                    tof = float(tree.TWTOF[twid])
                    # These are the input checks used by the C++ calibration loop.
                    if tof - 2.78 <= 0 or length <= 0:
                        continue
                    writer.writerow([root_path.name, entry, track, twid, mcid,
                                     float(tree.TWDe1Point[twid]), float(tree.TWDe2Point[twid]),
                                     tof, length, z])
                    counts[z] += 1
                if (index + 1) % 50000 == 0:
                    print(f'Read {index + 1} of {len(entries)} training events', flush=True)
    finally:
        root_file.Close()

    print(f'Training events read: {len(entries)}')
    for z, count in counts.items():
        print(f'Z={z}: {count} calibration input tracks')
    print(f'Saved: {output}')
    print('Good-particle and unique-TW cuts were not applied to this calibration sample.')
    print('Charge validity will be checked when filling the calibration histograms.')
    print('Only events already assigned to training were included.')
    print('No validation or test events were read from the ROOT tree.')


if __name__ == '__main__':
    main()
