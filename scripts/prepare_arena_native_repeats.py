"""Audit first votes that the conservative Arena 140k extension omitted."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import pandas as pd

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, canonicalize_prompt, prompt_groups
from arena.development import make_development_split
from scripts.prepare_arena_releases import (
    KAGGLE_TEST_SAMPLE_SHA256,
    KAGGLE_TRAIN_SHA256,
    MIRROR_REVISION,
    battle_key,
    normalize_battle,
    release_rows,
    sha256,
    verify_arena_shards,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle-dir", required=True, type=Path)
    parser.add_argument("--arena-dir", required=True, type=Path)
    parser.add_argument("--strict-csv", required=True, type=Path)
    parser.add_argument("--strict-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.audit.exists() or args.output.resolve() == args.audit.resolve():
        parser.error("choose two distinct new output paths")

    original_path = args.kaggle_dir / "train.csv"
    sample_path = args.kaggle_dir / "test.csv"
    strict_audit = json.loads(args.strict_audit.read_bytes())
    strict_sha = strict_audit["prepared_140k"]["sha256"]
    if (sha256(original_path) != KAGGLE_TRAIN_SHA256 or sha256(sample_path) != KAGGLE_TEST_SAMPLE_SHA256
            or strict_audit["mirror_revision"] != MIRROR_REVISION
            or sha256(args.strict_csv) != strict_sha):
        raise ValueError("unexpected Arena or Kaggle snapshot")
    verify_arena_shards(args.arena_dir, ("140k",))

    original = pd.read_csv(original_path, usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
    protocol = json.loads((ROOT / "configs" / "ml_v1.json").read_bytes())
    split = make_development_split(original, **{name: protocol[name] for name in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    holdout_groups = set(split.groups[split.holdout])
    development_groups = set(split.groups[~split.holdout])
    public_sample_groups = set(prompt_groups(pd.read_csv(sample_path, usecols=["prompt"])["prompt"]))
    original_pairs = set()
    unknown_pairs = set()
    for group, a, b in zip(split.groups, original["response_a"], original["response_b"]):
        try:
            original_pairs.add(battle_key(group, a, b)[0])
        except (TypeError, ValueError):
            unknown_pairs.add(group)
    strict = pd.read_csv(args.strict_csv, usecols=["id"])["id"]
    strict_ids = {str(vote_id).removeprefix("arena140k:") for vote_id in strict}
    if len(strict_ids) != strict_audit["prepared_140k"]["rows"] or not strict.str.startswith("arena140k:").all():
        raise ValueError("the conservative extension does not have the expected unique vote IDs")

    first_votes = []
    vote_ids = set()
    for row, vote_id, stamp in release_rows(args.arena_dir, "140k"):
        if vote_id in vote_ids:
            raise ValueError("the pinned release must have unique vote IDs")
        vote_ids.add(vote_id)
        session = row["evaluation_session_id"]
        if vote_id and session and row["evaluation_order"] == 1:
            first_votes.append((session, stamp, vote_id))
    session_counts = Counter(session for session, _, _ in first_votes)
    first_vote_metadata = {vote_id: (session, stamp) for session, stamp, vote_id in first_votes}
    if not strict_ids <= first_vote_metadata.keys():
        raise ValueError("strict IDs must refer to first votes in the pinned release")

    counts = Counter()
    conservative_pair_times = {}
    omitted = {}
    for row, vote_id, stamp in release_rows(args.arena_dir, "140k"):
        if vote_id not in first_vote_metadata:
            continue
        try:
            prompt, a, b, label = normalize_battle(row)
        except ValueError:
            continue
        group = canonicalize_prompt(prompt)
        if group in holdout_groups or group in public_sample_groups:
            counts["held_out_prompt"] += 1
            continue
        pair, orientation = battle_key(group, a, b)
        session = row["evaluation_session_id"]
        if vote_id in strict_ids:
            conservative_pair_times[pair] = stamp
            continue
        if not stamp or session_counts[session] != 1 or group in unknown_pairs or pair in original_pairs:
            counts["ambiguous_observation"] += 1
            continue
        kind = "same_prompt_different_pair" if group in development_groups else "independent_vote_same_pair"
        canonical_label = 1 - label if orientation and label < 2 else label
        omitted.setdefault(pair, []).append((stamp, session, vote_id, kind, canonical_label))

    selected = {}
    for pair, observations in omitted.items():
        times = Counter(stamp for stamp, *_ in observations)
        if any(count > 1 for count in times.values()) or conservative_pair_times.get(pair) in times:
            counts["indistinguishable_repeat"] += len(observations)
            continue
        if pair not in conservative_pair_times and observations[0][3] != "same_prompt_different_pair":
            if len(observations) < 2 or len({vote[-1] for vote in observations}) < 2:
                counts["unconfirmed_omission"] += len(observations)
                continue
            counts["restored_disagreement_pairs"] += 1
        for _, _, vote_id, kind, _ in observations:
            counts[kind] += 1
            selected[vote_id] = kind

    if not selected:
        raise ValueError("the Arena audit found no eligible omitted votes")
    remaining = selected.copy()
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\r\n")
        writer.writerow(("id", "kind", *PROMPT_COLUMNS, *LABEL_COLUMNS))
        for row, vote_id, _ in release_rows(args.arena_dir, "140k"):
            kind = remaining.pop(vote_id, None)
            if kind is not None:
                prompt, a, b, label = normalize_battle(row)
                writer.writerow((f"arena140k:{vote_id}", kind, prompt, a, b, *(int(i == label) for i in range(3))))
    if remaining:
        raise ValueError("not all audited votes were found in the pinned release")
    report = {
        "mirror_revision": MIRROR_REVISION,
        "kaggle_train_sha256": KAGGLE_TRAIN_SHA256,
        "strict_extension_sha256": strict_sha,
        "rows": len(selected),
        "sha256": sha256(args.output),
        "counts": dict(counts),
    }
    with args.audit.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
