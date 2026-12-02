"""Generate the offline Kaggle notebook for the frozen E1 character candidate."""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lan_runner.run_tfidf_char_ablation import CHAR_OPTIONS
from scripts import compare_e1_char_svd as experiment
from scripts.build_kaggle_notebook import _code_cell, build_notebook

NOTEBOOK_PATH = ROOT / "notebooks" / "submit_e1_arena140k_char_svd.ipynb"

INPUT_SOURCE = '''import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

configured_input = os.environ.get("LMSYS_INPUT_DIR")
competition_dirs = (
    Path("/kaggle/input/competitions/lmsys-chatbot-arena"),
    Path("/kaggle/input/lmsys-chatbot-arena"),
)
data_dir = Path(configured_input) if configured_input else next(
    (path for path in competition_dirs if (path / "test.csv").is_file()), None,
)
if data_dir is None:
    raise FileNotFoundError("Attach the LMSYS competition data")
'''

ATTACHMENT_SOURCE = '''
configured_features = os.environ.get("LMSYS_CHAR_SVD_FEATURES")
if configured_features:
    attachment = Path(configured_features)
else:
    matches = list(Path("/kaggle/input").rglob(ATTACHMENT_NAME))
    if len(matches) != 1:
        raise FileNotFoundError("Attach exactly one audited character SVD training input")
    attachment = matches[0]
'''

LOAD_SOURCE = '''digest = hashlib.sha256()
with attachment.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
if digest.hexdigest() != ATTACHMENT_SHA256:
    raise ValueError("The character feature attachment differs from the pinned experiment")

test = pd.read_csv(data_dir / "test.csv", usecols=("id", *PROMPT_COLUMNS))
if not len(test) or test["id"].isna().any() or not test["id"].is_unique:
    raise ValueError("Unexpected competition test IDs")
with np.load(attachment, allow_pickle=False) as source:
    features, labels, names = source["features"], source["labels"], source["names"].tolist()
    vocabulary = {term: i for i, term in enumerate(source["terms"].tolist())}
    idf, components = source["idf"], source["components"]
if (features.shape != (165058, 176) or features.dtype != np.float32 or not np.isfinite(features).all()
        or len(names) != 176 or len(set(names)) != 176 or labels.shape != (len(features),)
        or not np.array_equal(np.unique(labels), [0, 1, 2]) or len(vocabulary) != 20000
        or idf.shape != (20000,) or components.shape != (32, 20000)
        or not np.isfinite(idf).all() or not np.isfinite(components).all()):
    raise ValueError("Unexpected character SVD attachment schema")

'''

FIT_SOURCE = '''model = make_model()
model.fit(pd.DataFrame(features, columns=names), labels)
'''

PREDICT_FEATURES_SOURCE = '''if not np.array_equal(model.classes_, np.arange(3)):
    raise ValueError("Unexpected model class order")
del features, labels
predictions = []
for start in range(0, len(test), 256):
    block = test.iloc[start:start + 256]
    numeric, numeric_names = pair_features(*(block[column] for column in PROMPT_COLUMNS))
    if numeric_names != names[:80]:
        raise ValueError("E1 feature schema differs from training")
    projected = []
    for matrix in count_batch(tuple(block[column] for column in PROMPT_COLUMNS), vocabulary):
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1
        matrix.data *= idf[matrix.indices]
        projected.append(normalize(matrix, norm="l2", copy=False) @ components.T)
'''

PREDICT_ORIGINAL_SOURCE = '''    values = pd.DataFrame(np.column_stack([numeric.to_numpy(), *projected]), columns=names)
    predictions.append(model.predict_proba(values))
'''

WRITE_SUBMISSION_SOURCE = '''submission = pd.DataFrame(np.concatenate(predictions), columns=PROBABILITY_COLUMNS)
submission.insert(0, "id", test["id"].to_numpy())
validate_submission(submission, test["id"])
working = Path(os.environ.get("LMSYS_WORKING_DIR", "/kaggle/working"))
submission.to_csv(working / "submission.csv", index=False)
print(f"Training rows: 165,058; prediction rows: {len(submission):,}")
'''

PREDICT_SOURCE = PREDICT_FEATURES_SOURCE + PREDICT_ORIGINAL_SOURCE + WRITE_SUBMISSION_SOURCE
RUN_SOURCE = INPUT_SOURCE.rstrip("\n") + ATTACHMENT_SOURCE + LOAD_SOURCE + FIT_SOURCE + PREDICT_SOURCE


def counter_source() -> str:
    counter = inspect.getsource(experiment.count_batch)
    counter = counter.replace("    from arena.text_features import decode_text\n", "")
    counter = counter.replace("    from lan_runner.run_tfidf_char_ablation import CHAR_OPTIONS\n", "")
    return f"CHAR_OPTIONS = {CHAR_OPTIONS!r}\n\n{counter}"


def build_char_notebook(attachment_sha256: str) -> dict:
    if re.fullmatch(r"[0-9a-f]{64}", attachment_sha256) is None:
        raise ValueError("Expected a lowercase SHA-256 digest")
    notebook = build_notebook()
    notebook["cells"][0]["source"] = [
        "# LMSYS expanded E1 with character SVD\n\n",
        "Fit the frozen E1 classifier on all 165,058 training rows. The audited ",
        "attachment contains training features, labels and training-fitted TF-IDF/SVD parameters. ",
        "Kaggle test text is transformed in batches with those parameters.\n",
    ]
    notebook["cells"].insert(-1, _code_cell(counter_source(), "character"))
    config = f"ATTACHMENT_NAME = 'arena140k-e1-char-svd-v1.npz'\nATTACHMENT_SHA256 = {attachment_sha256!r}\n\n"
    notebook["cells"][-1] = _code_cell(config + RUN_SOURCE, "run")
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attachment-sha256", required=True)
    parser.add_argument("--output", type=Path, default=NOTEBOOK_PATH)
    args = parser.parse_args()
    notebook = build_char_notebook(args.attachment_sha256)
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
