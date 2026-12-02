"""Generate a Kaggle preparation notebook from pinned public training sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.build_kaggle_notebook import _code_cell, build_notebook
from scripts.prepare_arena_releases import KAGGLE_TRAIN_SHA256, SHARDS
from scripts.prepare_e1_char_svd_submission import ATTACHMENT_NAME, EXTENSION_SHA256

FILES = [*sorted((ROOT / "src/arena").glob("*.py")), *[ROOT / name for name in (
    "scripts/prepare_e1_char_svd_submission.py", "scripts/compare_e1_char_svd.py", "scripts/prepare_arena_releases.py",
    "scripts/arena_char_workers.py", "lan_runner/run_tfidf_char_ablation.py", "lan_runner/lan_ml_api.py",
)]]

SOURCE = '''import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
import numpy as np

def download(url, output, expected):
    digest = hashlib.sha256()
    output.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, output.open("wb") as stream:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            stream.write(block)
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Public source checksum mismatch: {output.name}")

working = Path("/kaggle/working")
manifests = list(Path("/kaggle/input").rglob("arena140k-char-svd-selection.npz"))
if len(manifests) != 1:
    raise ValueError("Attach the audited Arena selection dataset")
if hashlib.sha256(manifests[0].read_bytes()).hexdigest() != SELECTION_SHA256:
    raise ValueError("Arena selection checksum mismatch")
with np.load(manifests[0], allow_pickle=False) as source:
    wanted = np.unpackbits(source["rows"])[:135634].astype(bool)
    early = np.unpackbits(source["early"])[:107581].astype(bool)
if (int(wanted.sum()), int(early.sum())) != (107581, 87621):
    raise ValueError("Unexpected Arena selection counts")

with TemporaryDirectory(prefix="arena-char-prep-") as directory:
    root = Path(directory)
    for name, contents in SOURCES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
    sys.path[:0] = [str(root), str(root / "src")]
    from scripts.prepare_arena_releases import release_rows, write_140k
    from scripts.prepare_e1_char_svd_submission import prepare_attachment

    train = root / "train.csv"
    download("https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k/resolve/18c298340948c0e7f7727399fd459cca6ce0ca6f/train.csv",
             train, TRAIN_SHA256)
    for name, sha in SHARD_HASHES.items():
        download("https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k/resolve/6322995ab34d7c2693e3f47dd13fa5caa0789a74/data/" + name,
                 root / "arena-human-preference-140k" / "data" / name, sha)
    selected = {row_id for keep, (_, row_id, _) in zip(wanted, release_rows(root, "140k"), strict=True) if keep}
    extension = root / "train-extension.csv"
    if write_140k(root, selected, extension)["sha256"] != EXTENSION_SHA256:
        raise ValueError("The reconstructed extension differs from the audited CSV")
    report = prepare_attachment(train, extension, early, working / ATTACHMENT_NAME, workers=4)
(working / "char-svd-attachment.json").write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
print(report)
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena-dir", type=Path, required=True)
    parser.add_argument("--extension-csv", type=Path, required=True)
    parser.add_argument("--time-assignments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    from scripts.prepare_arena_releases import sha256, verify_arena_shards

    verify_arena_shards(args.arena_dir, ("140k",))
    if sha256(args.extension_csv) != EXTENSION_SHA256:
        raise ValueError("not the audited Arena extension")
    ordered_ids = pd.read_csv(args.extension_csv, usecols=["id"])["id"].tolist()
    ids = set(ordered_ids)
    ordered_shards = SHARDS["140k"]
    paths = {name: args.arena_dir / "arena-human-preference-140k" / "data" / name for name in ordered_shards}
    raw_ids = ["arena140k:" + value for path in paths.values()
               for value in pq.read_table(path, columns=["id"])["id"].to_pylist()]
    keep = [value in ids for value in raw_ids]
    assignments = np.load(args.time_assignments, allow_pickle=False)
    if ([value for value, chosen in zip(raw_ids, keep, strict=True) if chosen] != ordered_ids
            or len(raw_ids) != 135_634 or assignments.shape != (107_581,) or int((assignments == 1).sum()) != 87_621):
        raise ValueError("the selection must recreate the original extension and time partition")
    args.output.mkdir(exist_ok=False)
    selection = args.output / "arena140k-char-svd-selection.npz"
    np.savez_compressed(selection, rows=np.packbits(keep), early=np.packbits(assignments == 1))
    config = {
        "SELECTION_SHA256": hashlib.sha256(selection.read_bytes()).hexdigest(), "TRAIN_SHA256": KAGGLE_TRAIN_SHA256,
        "SHARD_HASHES": {name: sha256(path) for name, path in paths.items()}, "EXTENSION_SHA256": EXTENSION_SHA256,
        "ATTACHMENT_NAME": ATTACHMENT_NAME,
        "SOURCES": {path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8") for path in FILES},
    }
    notebook = build_notebook()
    notebook["cells"] = [_code_cell("\n".join(f"{key} = {value!r}" for key, value in config.items()) + "\n\n" + SOURCE, "prepare")]
    (args.output / "prepare_e1_arena140k_char_svd.ipynb").write_text(json.dumps(notebook, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
