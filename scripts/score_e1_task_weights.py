"""Screen task-dependent sparse weights on the frozen F0 predictions."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from scripts.score_e1_length_weights import (
    CALIBRATION_FOLDS, ROOT, SHRINKAGE_PROMPT_GROUPS, read_f0_export,
    screen_group_weights, summarize_subsets,
)
from arena.data import ID_COLUMN, PROMPT_COLUMNS


CLASSIFIER_SHA256 = "abad0a5542bee5788e0255da7649f38b80c7493e0026775e95f2a93bd71d3380"


def load_classifier(path):
    source = path.read_bytes()
    if sha256(source).hexdigest() != CLASSIFIER_SHA256:
        raise ValueError("The shared classifier differs from the frozen Fusion v1 input")
    classifier = ModuleType("frozen_task_groups")
    exec(compile(source, str(path), "exec"), classifier.__dict__)
    return classifier


def decode_turns(value):
    if value is None or pd.isna(value):
        return [], True
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return [value], True
    if isinstance(decoded, list) and all(isinstance(turn, str) for turn in decoded):
        return decoded, False
    if isinstance(decoded, list):
        return [str(turn) for turn in decoded if turn is not None], True
    return ([] if decoded is None else [str(decoded)]), True


def assign_groups(train, source_rows, ids, classifier):
    selected_rows = set(source_rows + 1)
    rows = pd.read_csv(train, usecols=[ID_COLUMN, *PROMPT_COLUMNS], dtype={ID_COLUMN: "string"},
                       skiprows=lambda index: index != 0 and index not in selected_rows)
    if rows[ID_COLUMN].tolist() != ids.tolist():
        raise ValueError("The selected raw rows do not match the frozen F0 IDs in order")

    lengths, tasks, prompts, fallback_fields = [], [], [], dict.fromkeys(PROMPT_COLUMNS, 0)
    for row in rows.loc[:, list(PROMPT_COLUMNS)].itertuples(index=False, name=None):
        fields = []
        for name, value in zip(PROMPT_COLUMNS, row, strict=True):
            turns, used_fallback = decode_turns(value)
            fallback_fields[name] += used_fallback
            fields.append(turns)
        prompt, a, b = fields
        length = classifier.length_group(prompt, a, b)
        if length != classifier.length_group(prompt, b, a):
            raise ValueError("The length rule changed under an A/B swap")
        lengths.append(length)
        tasks.append(classifier.task_group(prompt))
        prompts.append(next((turn for turn in reversed(prompt) if turn.strip()), ""))
    return np.array(lengths), np.array(tasks), prompts, fallback_fields


def blind_review(ids, tasks, prompts, names):
    review = {}
    for name in names:
        candidates = sorted(np.flatnonzero(tasks == name), key=lambda i: sha256(f"ml-f0-review:{ids[i]}".encode()).digest())
        review[name] = [" ".join(prompts[index].split())[:200] for index in candidates[:4]]
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "receipt", "train", "classifier", "output", "groups"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    classifier = load_classifier(args.classifier)
    data, branches, labels, prompts, source_rows, seed, report, export = read_f0_export(
        args.archive, args.receipt, args.train, ROOT / "configs/ml_v1.json",
    )
    ids = data.index
    lengths, tasks, raw_prompts, fallback = assign_groups(args.train, source_rows, ids, classifier)
    names = classifier.TASK_GROUPS
    masks = {name: tasks == name for name in names}
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    if args.audit_only:
        print(json.dumps({"rows": len(tasks), "fallback_fields": fallback, "task_counts": counts,
                          "preview": blind_review(ids, tasks, raw_prompts, names)}, ensure_ascii=False, indent=2))
        return
    buckets = np.full(len(tasks), -1, dtype=int)
    for index, name in enumerate(names):
        buckets[masks[name]] = index
    if (buckets < 0).any():
        raise ValueError("A frozen F0 row has no task group")
    assignments = pd.DataFrame({"sample_id": ids, "fold": "F0", "length_group": lengths, "task_group": tasks,
                                "grouping_version": classifier.GROUPING_VERSION})
    assignments.to_csv(args.groups, index=False, lineterminator="\n")
    result = {"scope": "F0 task-weight cross-fit screening", "probability_job_id": report["job_id"],
              "branch_csv_sha256": export["sha256"], "assignment_sha256": sha256(args.groups.read_bytes()).hexdigest(),
              "classifier_sha256": CLASSIFIER_SHA256, "grouping_version": classifier.GROUPING_VERSION,
              "validation_rows": len(labels), "prompt_groups": len(set(prompts)), "source_fallback_fields": fallback,
              "length_edges": list(classifier.LENGTH_LIMITS), "task_counts": counts, "cross_fit_folds": CALIBRATION_FOLDS,
              "shrinkage_prompt_groups": SHRINKAGE_PROMPT_GROUPS, "fixed_sparse_weight": 0.10, "heads": {}}
    subsets = {**masks, **{name: lengths == name for name in classifier.LENGTH_GROUPS},
               "a_win": labels == 0, "b_win": labels == 1, "tie": labels == 2}
    for head in ("ovr", "streamed"):
        loss, comparisons, fits = screen_group_weights(branches["tree"], branches[head], labels, prompts,
                                                       buckets, names, seed=seed, policy="task")
        result["heads"][head] = {"log_loss": {name: float(values.mean()) for name, values in loss.items()},
                                  "comparisons": comparisons, "subsets": summarize_subsets(subsets, loss, prompts),
                                  "fit_audits": fits}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"task_counts": counts, "length_counts": assignments["length_group"].value_counts().to_dict(),
                      "heads": {name: head["comparisons"] for name, head in result["heads"].items()}}, indent=2))


if __name__ == "__main__":
    main()
