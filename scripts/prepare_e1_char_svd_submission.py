"""Build numeric training features and the projection for the E1 SVD submission."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

EXTENSION_SHA256 = "e8194aaa216bedde3d986e4c861c3d6ff522aa88cd3280799f5434071b635b45"
ATTACHMENT_NAME = "arena140k-e1-char-svd-v1.npz"


def prepare_attachment(train_path: Path, extension_path: Path, early_mask, output: Path, *, workers: int,
                       scratch_dir: Path | None = None) -> dict:
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    import numpy as np
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot
    from scripts.arena_char_workers import extract_independent
    from scripts.compare_e1_char_svd import fit_projection, fit_vocabulary
    from scripts.prepare_arena_releases import KAGGLE_TRAIN_SHA256, sha256

    if sha256(train_path) != KAGGLE_TRAIN_SHA256 or sha256(extension_path) != EXTENSION_SHA256:
        raise ValueError("unexpected training data snapshots")
    columns = (*PROMPT_COLUMNS, *LABEL_COLUMNS)
    official = pd.read_csv(train_path, usecols=columns)
    external = pd.read_csv(extension_path, usecols=columns)
    if (len(official), len(external)) != (57_477, 107_581):
        raise ValueError("unexpected training row counts")
    if early_mask is None:
        vocabulary = fit_vocabulary(official, np.arange(len(official)))
    else:
        if int(early_mask.sum()) != 87_621:
            raise ValueError("unexpected historical vocabulary subset")
        vocabulary = fit_vocabulary(external, np.flatnonzero(early_mask))
    training = pd.concat([official, external], ignore_index=True)
    del official, external
    labels = labels_from_one_hot(training)
    with TemporaryDirectory(prefix="e1-char-training-", dir=scratch_dir) as temporary:
        scratch = Path(temporary)
        if scratch_dir is not None and shutil.disk_usage(scratch).free < 6 * 1024**3:
            raise OSError("character feature extraction requires at least 6 GiB of scratch space")
        numeric, counts, _ = extract_independent(training, vocabulary, scratch, workers, batch_rows=256)
        del training
        if scratch_dir is not None:
            required = sum(8 * field.nnz for field in counts) + 384 * 1024**2
            if shutil.disk_usage(scratch).free < required:
                del counts
                raise OSError("insufficient scratch space for character SVD projection")
        projected, idf, components = fit_projection(counts, np.arange(len(labels)), scratch)
        del counts
    features = np.column_stack([numeric.to_numpy(), projected])
    names = [*numeric.columns, *(f"char_svd_{i}" for i in range(projected.shape[1]))]
    terms = [term for term, _ in sorted(vocabulary.items(), key=lambda item: item[1])]
    if features.shape != (165_058, 176) or len(terms) != 20_000 or features.dtype != np.float32:
        raise ValueError("unexpected numeric attachment schema")
    with output.open("xb") as stream:
        np.savez_compressed(stream, features=features, labels=labels.astype(np.int8), names=np.asarray(names, dtype=str),
                            terms=np.asarray(terms, dtype=str), idf=idf, components=components)
    return {"sha256": sha256(output), "training_rows": len(labels), "feature_count": len(names),
            "vocabulary_size": len(terms), "train_sha256": KAGGLE_TRAIN_SHA256, "extension_sha256": EXTENSION_SHA256}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--extension-csv", type=Path, required=True)
    vocabulary = parser.add_mutually_exclusive_group(required=True)
    vocabulary.add_argument("--time-assignments", type=Path)
    vocabulary.add_argument("--official-vocabulary", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scratch-dir", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("use positive workers and a new output")
    import numpy as np

    earlier = None if args.official_vocabulary else np.load(args.time_assignments, allow_pickle=False) == 1
    print(json.dumps(prepare_attachment(args.train_csv, args.extension_csv, earlier, args.output, workers=args.workers,
                                        scratch_dir=args.scratch_dir)))


if __name__ == "__main__":
    main()
