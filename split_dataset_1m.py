"""Extend the existing event splits to the one-million-event sample."""

import csv
import random
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


def event_key(row):
    return row['source_file'], int(row['entry'])


def main():
    input_path = Path('data/mc_sample_1000000.csv')
    old_dir = Path('data/split_100000')
    output_dir = Path('data/split_1000000')
    names = ['train', 'validation', 'test']
    if output_dir.exists():
        raise FileExistsError(f'{output_dir} already exists')

    # Keep every old event in its existing split. Only read its identifiers.
    assignment = {}
    old_columns = None
    for name in names:
        with (old_dir / f'{name}.csv').open(newline='') as handle:
            reader = csv.DictReader(handle)
            if old_columns is None:
                old_columns = reader.fieldnames
            elif reader.fieldnames != old_columns:
                raise ValueError('The old split files have different columns')
            for row in reader:
                key = event_key(row)
                if key in assignment and assignment[key] != name:
                    raise ValueError(f'An old event appears in two splits: {key}')
                assignment[key] = name

    old_events = set(assignment)
    if not old_events:
        raise ValueError('No old event assignments found')
    if any(entry >= 100000 for source, entry in old_events):
        raise ValueError('The old splits contain entries outside the 100k sample')
    if any(assignment[key] != 'train' for key in old_events if key[1] < 10000):
        raise ValueError('Development events must stay in training')

    # Collect event IDs in a first pass, without storing all track measurements.
    seen_old = set()
    new_events = set()
    total_rows = 0
    with input_path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        if columns != old_columns:
            raise ValueError('The new dataset columns differ from the old splits')
        for row in reader:
            total_rows += 1
            key = event_key(row)
            if key in old_events:
                seen_old.add(key)
            elif key[1] < 100000:
                raise ValueError(f'An event in the first 100k has no old assignment: {key}')
            elif key[1] >= 1000000:
                raise ValueError('An event lies outside the first million entries')
            else:
                new_events.add(key)
    if seen_old != old_events:
        raise ValueError('Some old events are missing from the new dataset')

    # Apply the same fractions and seed to the new events only.
    new_events = sorted(new_events)
    random.Random(42).shuffle(new_events)
    train_end = int(0.70 * len(new_events))
    validation_end = int(0.85 * len(new_events))
    for key in new_events[:train_end]:
        assignment[key] = 'train'
    for key in new_events[train_end:validation_end]:
        assignment[key] = 'validation'
    for key in new_events[validation_end:]:
        assignment[key] = 'test'

    event_counts = Counter(assignment.values())
    track_counts = Counter()
    charge_counts = {name: Counter() for name in ['train', 'validation']}
    output_dir.mkdir(parents=True, exist_ok=False)

    # Read the dataset again and write tracks in their original order.
    with ExitStack() as stack:
        writers = {}
        for name in names:
            handle = stack.enter_context((output_dir / f'{name}.csv').open('x', newline=''))
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writers[name] = writer
        handle = stack.enter_context(input_path.open(newline=''))
        for row in csv.DictReader(handle):
            name = assignment[event_key(row)]
            writers[name].writerow(row)
            track_counts[name] += 1
            if name in charge_counts:
                charge_counts[name][int(row['z_candidate'])] += 1

    if sum(track_counts.values()) != total_rows:
        raise RuntimeError('Not all input tracks were written')

    # Save event assignments without charge labels or measurements.
    with (output_dir / 'event_splits.csv').open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source_file', 'entry', 'split'])
        for key in sorted(assignment):
            writer.writerow([key[0], key[1], assignment[key]])

    lines = [
        'One-million-event split complete.',
        f'Existing event assignments preserved: {len(old_events)}',
        f'New events assigned: {len(new_events)}',
        'Each event belongs to one split. Development events remain in training.',
        f'Total selected tracks: {total_rows}',
    ]
    for name in ['train', 'validation']:
        lines += ['', f'{name}: {event_counts[name]} events, {track_counts[name]} tracks']
        for z in range(1, 7):
            lines.append(f'Z={z}: {charge_counts[name][z]}')
    lines += ['', f'Test set reserved: {event_counts["test"]} events, {track_counts["test"]} tracks.',
              'Test labels were not used for splitting or reported.',
              'Old test events remain reserved for testing. No model evaluation was performed.',
              f'Files saved in: {output_dir.resolve()}']
    report = '\n'.join(lines) + '\n'
    (output_dir / 'split_summary.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
