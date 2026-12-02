"""Build the offline E1 extension Notebook and an attachment with numeric data only."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

ATTACHMENT = "arena140k-e1-v1.npz"
INPUT_SLUG = "fite3010-arena140k-v1-e1-features"
NB_SLUG = "fite3010-lmsys-e1-55k-plus-140k-v1"

RUN_SOURCE = '''import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

competition_dirs = (
    Path("/kaggle/input/competitions/lmsys-chatbot-arena"),
    Path("/kaggle/input/lmsys-chatbot-arena"),
)
configured_input = os.environ.get("LMSYS_INPUT_DIR")
data_dir = Path(configured_input) if configured_input else next(
    (path for path in competition_dirs if (path / "train.csv").is_file() and (path / "test.csv").is_file()),
    None,
)
if data_dir is None:
    raise FileNotFoundError("Attach the LMSYS competition data")
attachment_paths = (
    Path("/kaggle/input/datasets") / OWNER / DATASET_SLUG / ATTACHMENT_NAME,
    Path("/kaggle/input") / DATASET_SLUG / ATTACHMENT_NAME,
)
configured_attachment = os.environ.get("LMSYS_140K_FEATURES")
attachment = Path(configured_attachment) if configured_attachment else next(
    (path for path in attachment_paths if path.is_file()), None,
)
if attachment is None:
    raise FileNotFoundError("Attach the audited 140k E1 feature dataset")
if hashlib.sha256(attachment.read_bytes()).hexdigest() != ATTACHMENT_SHA256:
    raise ValueError("The 140k feature attachment differs from the pinned experiment")

train = pd.read_csv(data_dir / "train.csv", usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
test = pd.read_csv(data_dir / "test.csv", usecols=("id", *PROMPT_COLUMNS))
if len(train) != 57477 or test["id"].isna().any() or not test["id"].is_unique:
    raise ValueError("Unexpected competition inputs")
labels = labels_from_one_hot(train)
train_features, names = pair_features(*(train[column] for column in PROMPT_COLUMNS))
test_features, test_names = pair_features(*(test[column] for column in PROMPT_COLUMNS))
if names != test_names or len(names) != 80:
    raise ValueError("Unexpected frozen E1 feature schema")
with np.load(attachment, allow_pickle=False) as source:
    features = source["features"]
    external_labels = source["labels"]
    if (source["names"].tolist() != names or features.shape != (107581, len(names))
            or features.dtype != np.float32 or not np.isfinite(features).all()
            or external_labels.shape != (107581,) or not np.isin(external_labels, [0, 1, 2]).all()):
        raise ValueError("Malformed audited feature attachment")
    train_features = pd.concat([train_features, pd.DataFrame(features, columns=names)], ignore_index=True)
    labels = np.concatenate([labels, external_labels])
model = make_model()
model.fit(train_features, labels)
if not np.array_equal(model.classes_, np.arange(len(LABEL_COLUMNS))):
    raise ValueError("Unexpected model class order")
probabilities = np.asarray(model.predict_proba(test_features), dtype=float)
submission = pd.DataFrame(probabilities, columns=PROBABILITY_COLUMNS)
submission.insert(0, "id", test["id"].to_numpy())
validate_submission(submission, test["id"])
working = Path(os.environ.get("LMSYS_WORKING_DIR", "/kaggle/working"))
submission.to_csv(working / "submission.csv", index=False)
print(f"Training rows: {len(labels):,}. Prediction rows: {len(submission):,}.")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--feature-workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.feature_workers < 1:
        parser.error("use a new output directory and positive feature worker count")

    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import numpy as np
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot
    from arena.parallel_text_features import extract_pair_features
    from scripts.build_kaggle_notebook import _code_cell, build_notebook
    from scripts.prepare_arena_releases import MIRROR_REVISION, sha256

    audit = json.loads((args.prepared / "audit.json").read_bytes())
    prepared_csv = args.prepared / "train-extension.csv"
    if audit["mirror_revision"] != MIRROR_REVISION or sha256(prepared_csv) != audit["prepared_140k"]["sha256"]:
        raise ValueError("the 140k extension differs from the audited snapshot")
    extension = pd.read_csv(prepared_csv, usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
    labels = labels_from_one_hot(extension)
    if len(labels) != 107_581:
        raise ValueError("unexpected 140k extension row count")
    features = extract_pair_features(extension, workers=args.feature_workers)
    attachment_dir = args.output / "dataset"
    notebook_dir = args.output / "notebook"
    attachment_dir.mkdir(parents=True)
    notebook_dir.mkdir()
    attachment = attachment_dir / ATTACHMENT
    np.savez_compressed(attachment, features=features.to_numpy(), labels=labels, names=np.asarray(features.columns, dtype=str))
    constants = {
        "OWNER": args.owner, "DATASET_SLUG": INPUT_SLUG,
        "ATTACHMENT_NAME": ATTACHMENT, "ATTACHMENT_SHA256": sha256(attachment),
    }
    notebook = build_notebook()
    notebook["cells"][0]["source"] = [
        "# FITE3010 LMSYS E1 with Arena 140k v1\n\n",
        "Frozen E1 trained on the official 55k plus 107,581 audited first votes. "
        "The extension contains only 80 numeric E1 features and the vote labels. "
        "[Arena 140k release](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k). "
        "The preparation uses the `prepare_arena_releases.py` snapshot and selection rules.\n",
    ]
    preamble = "\n".join(f"{name} = {value!r}" for name, value in constants.items())
    notebook["cells"][-1] = _code_cell(preamble + "\n\n" + RUN_SOURCE, "run")
    notebook_path = notebook_dir / "submit_e1_arena140k.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{args.owner}/{NB_SLUG} using {args.owner}/{INPUT_SLUG} ({len(labels):,} rows)\n{sha256(attachment)}")


if __name__ == "__main__":
    main()
