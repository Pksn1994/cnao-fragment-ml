"""Split selected tracks by event, keeping development events in training."""

import csv
import random
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


def main():
    input_path = Path("data/mc_sample_100000.csv")
    output_dir = Path("data/split_100000")

    with input_path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        columns = reader.fieldnames
        rows = list(reader)

    # Group tracks by source file and event so they stay in the same split.
    events = sorted({
        (row["source_file"], int(row["entry"]))
        for row in rows
    })

    # Keep previously inspected events in training.
    development_events = {
        event for event in events if event[1] < 10000
    }
    remaining_events = [
        event for event in events if event[1] >= 10000
    ]

    # A fixed seed makes the split repeatable.
    random.Random(42).shuffle(remaining_events)

    n_events = len(remaining_events)
    train_end = int(0.70 * n_events)
    validation_end = int(0.85 * n_events)

    train_events = development_events | set(
        remaining_events[:train_end]
    )
    validation_events = set(
        remaining_events[train_end:validation_end]
    )
    test_events = set(
        remaining_events[validation_end:]
    )

    assert not train_events & validation_events
    assert not train_events & test_events
    assert not validation_events & test_events
    assert train_events | validation_events | test_events == set(events)

    split_for_event = {}
    for name, event_set in [
        ("train", train_events),
        ("validation", validation_events),
        ("test", test_events)
    ]:
        for event in event_set:
            split_for_event[event] = name

    # Stop if this split folder already exists.
    output_dir.mkdir(parents=True, exist_ok=False)

    track_counts = Counter()
    charge_counts = {
        name: Counter() for name in ["train", "validation", "test"]
    }

    # ExitStack closes all three output files when this block finishes.
    with ExitStack() as stack:
        writers = {}
        for name in charge_counts:
            output_file = stack.enter_context(
                (output_dir / f"{name}.csv").open("x", newline="")
            )
            writer = csv.DictWriter(output_file, fieldnames=columns)
            writer.writeheader()
            writers[name] = writer

        for row in rows:
            event = (row["source_file"], int(row["entry"]))
            name = split_for_event[event]
            writers[name].writerow(row)
            track_counts[name] += 1
            charge_counts[name][int(row["z_candidate"])] += 1

    print("Split complete. No event appears in more than one set.")
    print(f"Development events assigned to training: {len(development_events)}")

    # Inspect training and validation only. Keep test results for the end.
    for name, event_set in [
        ("train", train_events),
        ("validation", validation_events)
    ]:
        print(f"\n{name}: {len(event_set)} events, {track_counts[name]} tracks")
        for z in range(1, 7):
            print(f"Z={z}: {charge_counts[name][z]}")

    print(f"\nTest set saved with {track_counts['test']} tracks.")
    print("Do not use test.csv for calibration or model selection.")
    print(f"Files saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
