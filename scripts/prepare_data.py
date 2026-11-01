"""Audit competition data and write a reusable prompt-grouped fold manifest."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arena.data import (  # noqa: E402
    LABEL_COLUMNS,
    PROMPT_COLUMNS,
    labels_from_one_hot,
    load_competition_data,
    prompt_groups,
)
from arena.splits import make_group_folds  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def length_summary(series: pd.Series) -> dict[str, float]:
    lengths = series.fillna("").astype(str).str.len()
    quantiles = lengths.quantile([0.5, 0.9, 0.99])
    return {
        "mean": float(lengths.mean()),
        "median": float(quantiles.loc[0.5]),
        "p90": float(quantiles.loc[0.9]),
        "p99": float(quantiles.loc[0.99]),
        "max": float(lengths.max()),
    }


def main() -> None:
    raw_dir = Path("data/raw")
    train, test, sample = load_competition_data(raw_dir)
    labels = labels_from_one_hot(train)
    groups = prompt_groups(train["prompt"])

    files = {
        name: {
            "bytes": (raw_dir / name).stat().st_size,
            "sha256": sha256(raw_dir / name),
        }
        for name in ("train.csv", "test.csv", "sample_submission.csv")
    }

    group_counts = pd.Series(groups).value_counts()
    missing = {
        name: int(count)
        for name, count in train.isna().sum().items()
        if count > 0
    }
    test_missing = {
        name: int(count)
        for name, count in test.isna().sum().items()
        if count > 0
    }

    folds = make_group_folds(
        groups,
        labels,
        n_splits=5,
        seed=42,
    )
    manifest = pd.DataFrame(
        {
            "id": train["id"].to_numpy(),
            "label": labels,
            "fold": folds,
            "group_key": groups,
        }
    )
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "fold_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    fold_labels = {
        str(index): np.bincount(
            labels[folds == index],
            minlength=3,
        ).tolist()
        for index in range(5)
    }
    fold_rows = {
        str(index): int((folds == index).sum())
        for index in range(5)
    }

    audit = {
        "files": files,
        "train": {
            "rows": int(len(train)),
            "columns": train.columns.tolist(),
            "missing": missing,
            "label_counts": np.bincount(labels, minlength=3).tolist(),
        },
        "test": {
            "rows": int(len(test)),
            "columns": test.columns.tolist(),
            "missing": test_missing,
            "ids_match_sample": bool(
                set(test["id"].astype(str)) == set(sample["id"].astype(str))
            ),
        },
        "prompts": {
            "rows": int(len(train)),
            "unique_exact": int(train["prompt"].nunique()),
            "unique_canonical": int(group_counts.size),
            "rows_in_multi_row_groups": int(
                group_counts[group_counts > 1].sum()
            ),
            "multi_row_groups": int((group_counts > 1).sum()),
            "max_rows_per_group": int(group_counts.max()),
        },
        "text_lengths": {
            column: length_summary(train[column])
            for column in PROMPT_COLUMNS
        },
        "folds": {
            "n_splits": 5,
            "seed": 42,
            "grouped_by": "canonical prompt",
            "rows_per_fold": fold_rows,
            "label_counts_per_fold": fold_labels,
            "manifest": str(manifest_path).replace("\\", "/"),
        },
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    audit_path = reports_dir / "data_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Train rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Labels [A, B, tie]: {audit['train']['label_counts']}")
    print(
        "Prompt groups: "
        f"{group_counts.size:,} unique, {audit['prompts']['multi_row_groups']:,} repeated"
    )
    print(f"Fold rows: {fold_rows}")
    print(f"Wrote {manifest_path}")
    print(f"Wrote {audit_path}")


if __name__ == "__main__":
    main()
