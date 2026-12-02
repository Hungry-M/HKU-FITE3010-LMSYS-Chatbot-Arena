"""Audit pinned Arena releases and prepare a distinct 140k training input."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, canonicalize_prompt, prompt_groups
from arena.development import make_development_split

WINNERS = {"model_a": 0, "model_b": 1, "tie": 2, "both_bad": 2, "tie (bothbad)": 2}
KAGGLE_TRAIN_SHA256 = "0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2"
KAGGLE_TEST_SAMPLE_SHA256 = "4d6a47208951532a0b6bf862a75531806270f4782afc342125fd399682d09957"
MIRROR_REVISION = "f4007b7680870839aa568f19c6eb589e5604e6aa"
MIRROR_SUMS_SHA256 = "d481c5e1f8b705a542371152ee9517f2dba5ce4d3ea692e9358f2b83e0107117"
SHARDS = {
    "100k": ["arena-explorer-preference-100k.parquet"],
    "140k": [f"train-{index:05d}-of-00007.parquet" for index in range(7)],
}


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_messages(conversation) -> tuple[list[str], list[str]]:
    if not conversation or len(conversation) % 2:
        raise ValueError("unpaired_turns")
    turns = []
    for index, message in enumerate(conversation):
        expected = "assistant" if index % 2 else "user"
        if not message or message.get("role") != expected:
            raise ValueError("unexpected_role_order")
        content = message.get("content")
        if isinstance(content, list):
            if not all(part and part.get("type") == "text" and isinstance(part.get("text"), str)
                       for part in content):
                raise ValueError("non_text_content")
            content = "\n".join(part["text"] for part in content)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty_content")
        turns.append(content)
    return turns[::2], turns[1::2]


def normalize_battle(row: dict) -> tuple[str, str, str, int]:
    if row.get("winner") not in WINNERS:
        raise ValueError("unknown_winner")
    users_a, answers_a = text_messages(row["conversation_a"])
    users_b, answers_b = text_messages(row["conversation_b"])
    if users_a != users_b:
        raise ValueError("side_prompt_mismatch")
    return json_text(users_a), json_text(answers_a), json_text(answers_b), WINNERS[row["winner"]]


def battle_key(group: str, a: str, b: str) -> tuple[bytes, int]:
    def answer_key(encoded: str) -> bytes:
        turns = json.loads(encoded)
        if not isinstance(turns, list):
            raise ValueError("expected_response_turn_list")
        normalized = [" ".join(str(turn).split()) for turn in turns]
        return hashlib.sha256(json_text(normalized).encode("utf-8")).digest()

    sides = answer_key(a), answer_key(b)
    digest = hashlib.sha256(hashlib.sha256(group.encode("utf-8")).digest() + b"".join(sorted(sides)))
    return digest.digest(), int(sides[0] > sides[1])


def release_rows(root: Path, release: str):
    import pyarrow.parquet as pq

    id_field = "question_id" if release == "100k" else "id"
    time_field = "tstamp" if release == "100k" else "timestamp"
    columns = [id_field, time_field, "winner", "conversation_a", "conversation_b"]
    if release == "140k":
        columns += ["evaluation_session_id", "evaluation_order"]
    for name in SHARDS[release]:
        source = root / f"arena-human-preference-{release}" / "data" / name
        for batch in pq.ParquetFile(source).iter_batches(batch_size=256, columns=columns):
            for row in batch.to_pylist():
                yield row, row[id_field], row[time_field]


def verify_arena_shards(root: Path, releases) -> None:
    sums_path = root / "SHA256SUMS"
    if sha256(sums_path) != MIRROR_SUMS_SHA256:
        raise ValueError("expected the checksum list from the pinned mirror revision")
    sums = dict(line.split(maxsplit=1)[::-1] for line in sums_path.read_text(encoding="ascii").splitlines())
    for release in releases:
        for name in SHARDS[release]:
            relative = f"arena-human-preference-{release}/data/{name}"
            if sha256(root / relative) != sums[relative]:
                raise ValueError(f"source checksum mismatch: {relative}")


def audit_release(root: Path, release: str, group_flags: dict, original_keys: set, other_keys: set):
    counts, raw_labels, rejects, ids = Counter(), Counter(), Counter(), set()
    minimum = maximum = None
    keys = set()
    candidates = {}
    conflicts = set()
    for row, row_id, stamp in release_rows(root, release):
        counts["rows"] += 1
        raw_labels[str(row["winner"])] += 1
        if not row_id:
            counts["missing_ids"] += 1
        elif row_id in ids:
            counts["duplicate_ids"] += 1
        ids.add(row_id)
        if stamp is None:
            counts["missing_timestamp"] += 1
        else:
            stamp = datetime.fromtimestamp(stamp, timezone.utc) if release == "100k" else stamp.replace(tzinfo=timezone.utc)
            minimum = stamp if minimum is None else min(minimum, stamp)
            maximum = stamp if maximum is None else max(maximum, stamp)
            if "2024-07-30" <= stamp.date().isoformat() <= "2024-08-05":
                counts["rows_during_kaggle_private_collection_dates"] += 1
        try:
            prompt, a, b, label = normalize_battle(row)
        except ValueError as error:
            rejects[str(error)] += 1
            continue
        counts["normalized"] += 1
        group = canonicalize_prompt(prompt)
        group_flags_found = group_flags.get(group, set())
        for split_name in group_flags_found:
            counts[f"shared_55k_{split_name}_prompt"] += 1
        key, swapped = battle_key(group, a, b)
        if key in original_keys:
            counts["exact_pair_also_in_55k"] += 1
        if key in other_keys:
            counts["exact_pair_also_in_100k"] += 1
        if key in keys:
            counts["repeated_pair_within_release"] += 1
        keys.add(key)
        if release == "140k" and row_id and row["evaluation_session_id"] and row["evaluation_order"] == 1:
            counts["initial_votes_with_session"] += 1
            if not group_flags_found and key not in original_keys:
                counts["initial_votes_without_kaggle_overlap"] += 1
                canonical_label = (1 - label) if swapped and label < 2 else label
                previous = candidates.setdefault(key, (row_id, canonical_label))
                if previous[1] != canonical_label:
                    conflicts.add(key)
    report = {
        "counts": dict(counts), "raw_labels": dict(raw_labels), "normalization_excluded": dict(rejects),
        "first_timestamp_utc": minimum.isoformat() if minimum else None,
        "last_timestamp_utc": maximum.isoformat() if maximum else None,
    }
    if release == "140k":
        if counts["duplicate_ids"]:
            raise ValueError("140k vote IDs must be unique to export the audited selection")
        report["conflicting_repeat_pairs_excluded"] = len(conflicts)
        report["eligible_unique_pairs"] = len(candidates) - len(conflicts)
    return report, keys, {row_id for key, (row_id, _) in candidates.items() if key not in conflicts}


def write_140k(root: Path, selected_ids: set[str], destination: Path) -> dict:
    counts = Counter()
    remaining = selected_ids.copy()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, mode="w", encoding="utf-8", newline="",
                                         delete=False) as stream:
            tmp_path = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\r\n")
            writer.writerow(("id", *PROMPT_COLUMNS, *LABEL_COLUMNS))
            for row, row_id, _ in release_rows(root, "140k"):
                if row_id not in remaining:
                    continue
                prompt, a, b, label = normalize_battle(row)
                writer.writerow((f"arena140k:{row_id}", prompt, a, b, *(int(i == label) for i in range(3))))
                remaining.remove(row_id)
                counts[LABEL_COLUMNS[label]] += 1
        if remaining or sum(counts.values()) != len(selected_ids) or set(counts) != set(LABEL_COLUMNS):
            raise ValueError("prepared dataset does not match the audited selection")
        digest = sha256(tmp_path)
        # The distinct output path is checked again so a previous preparation remains intact.
        if destination.exists():
            raise FileExistsError(destination)
        tmp_path.rename(destination)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return {"rows": sum(counts.values()), "label_counts": dict(counts), "sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle-dir", required=True, type=Path)
    parser.add_argument("--arena-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New aggregate JSON file")
    parser.add_argument("--prepared-140k", type=Path, help="Write eligible training rows as a separate CSV")
    args = parser.parse_args()
    if args.output.exists() or (args.prepared_140k and args.prepared_140k.exists()):
        parser.error("output files must be new")
    if args.prepared_140k and args.output.resolve() == args.prepared_140k.resolve():
        parser.error("audit and training output must be different files")
    source = args.kaggle_dir / "train.csv"
    test_sample = args.kaggle_dir / "test.csv"
    if sha256(source) != KAGGLE_TRAIN_SHA256 or sha256(test_sample) != KAGGLE_TEST_SAMPLE_SHA256:
        raise ValueError("expected the original Kaggle training and public sample CSVs")
    verify_arena_shards(args.arena_dir, SHARDS)
    columns = (*PROMPT_COLUMNS, *LABEL_COLUMNS)
    original = pd.read_csv(source, usecols=columns)
    protocol = json.loads((ROOT / "configs" / "ml_v1.json").read_bytes())
    split = make_development_split(original, **{name: protocol[name] for name in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    flags: dict[str, set[str]] = {}
    for group, is_holdout in zip(split.groups, split.holdout):
        flags.setdefault(group, set()).add("holdout" if is_holdout else "development")
    for group, fold in zip(split.groups[~split.holdout], split.folds):
        if fold == 0:
            flags[group].add("f0_validation")
    sample = pd.read_csv(test_sample, usecols=["prompt"])
    for group in prompt_groups(sample["prompt"]):
        flags.setdefault(group, set()).add("public_sample")
    original_keys = set()
    for group, (a, b) in zip(split.groups, original[["response_a", "response_b"]].itertuples(index=False, name=None)):
        try:
            original_keys.add(battle_key(group, a, b)[0])
        except (TypeError, ValueError):
            # Empty or non-JSON legacy answers remain covered by the prompt audit.
            continue

    result = {"protocol": protocol["protocol"], "mirror_revision": MIRROR_REVISION,
              "kaggle_train_sha256": KAGGLE_TRAIN_SHA256, "kaggle_rows": len(original),
              "kaggle_unique_normalizable_pairs": len(original_keys)}
    other = set()
    for release in SHARDS:
        result[release], other, selected_ids = audit_release(args.arena_dir, release, flags, original_keys, other)
    if args.prepared_140k:
        result["prepared_140k"] = write_140k(args.arena_dir, selected_ids, args.prepared_140k)
    payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
