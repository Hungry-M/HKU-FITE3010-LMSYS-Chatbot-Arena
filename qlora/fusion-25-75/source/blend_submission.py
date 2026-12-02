"""Write the fixed Kaggle fusion from two submission-format probability files."""

import argparse
import csv
import math
from pathlib import Path


COLUMNS = ("id", "winner_model_a", "winner_model_b", "winner_tie")


def read_test_ids(path):
    csv.field_size_limit(max(csv.field_size_limit(), 100_000_000))
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"Missing id in {path}")
        ids = [row["id"] for row in reader]
    if not ids or not all(ids) or len(ids) != len(set(ids)):
        raise ValueError(f"Expected unique, nonempty IDs in {path}")
    return ids


def read_probabilities(path, expected_ids):
    probabilities = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader, [])) != COLUMNS:
            raise ValueError(f"Unexpected probability columns in {path}")
        for sample_id, *fields in reader:
            values = tuple(map(float, fields))
            total = sum(values)
            if (sample_id in probabilities or len(values) != 3
                    or any(not math.isfinite(p) or p < 0 or p > 1 for p in values)
                    or abs(total - 1) > 1e-6):
                raise ValueError(f"Invalid or duplicate prediction for {sample_id} in {path}")
            probabilities[sample_id] = tuple(p / total for p in values)
    if probabilities.keys() != expected_ids:
        raise ValueError(f"Prediction IDs differ from test IDs in {path}")
    return probabilities


def write_blend(test, gemma, qwen_r, output):
    ids = read_test_ids(test)
    gemma_probabilities = read_probabilities(gemma, set(ids))
    qwen_probabilities = read_probabilities(qwen_r, set(ids))
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMNS)
        for sample_id in ids:
            mixed = [0.25 * g + 0.75 * q for g, q in zip(gemma_probabilities[sample_id], qwen_probabilities[sample_id])]
            writer.writerow([sample_id, *mixed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("test", "gemma", "qwen_r", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    write_blend(args.test, args.gemma, args.qwen_r, args.output)
