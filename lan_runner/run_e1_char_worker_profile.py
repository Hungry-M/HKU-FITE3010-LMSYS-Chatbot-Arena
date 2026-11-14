"""Benchmark independent feature subprocesses on fixed Arena 140k rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
sys.path[:0] = [str(ROOT), str(RUNTIME), str(RUNTIME / "src")]

import lan_ml_api as api

TASK = "E1_CHAR_WORKER_PROFILE"


def fingerprint(folder: Path, blocks: int) -> str:
    import numpy as np

    digest = hashlib.sha256()
    for index in range(blocks):
        with np.load(folder / f"{index:05d}.npz", allow_pickle=False) as arrays:
            for name in sorted(arrays.files):
                value = arrays[name]
                digest.update(f"{name}:{value.dtype}:{value.shape}\n".encode("ascii"))
                digest.update(value.tobytes())
    return digest.hexdigest()


def profile(train_csv: Path) -> dict:
    import numpy as np
    import pandas as pd

    from arena.data import PROMPT_COLUMNS
    from scripts.arena_char_workers import run_shards, write_input_blocks
    from scripts.compare_e1_char_svd import fit_vocabulary

    extension = train_csv.parent / "arena140k-v1" / "train-extension.csv"
    if api.sha256(extension) != "e8194aaa216bedde3d986e4c861c3d6ff522aa88cd3280799f5434071b635b45":
        raise ValueError("extension_hash_mismatch")
    # Use actual 140k text with the same fixed vocabulary as the ablation.
    assignments = np.load(RUNTIME / "time-assignments.npy", allow_pickle=False)
    source = pd.read_csv(extension, usecols=PROMPT_COLUMNS)
    vocabulary = fit_vocabulary(source, np.flatnonzero(assignments == 1))
    rows = source.iloc[:8_192].copy()
    del source
    logical = os.cpu_count() or 1
    small = 1_024
    batch = 256
    with TemporaryDirectory(prefix="fite3010-worker-profile-") as temporary:
        root = Path(temporary)
        terms = root / "vocabulary.json"
        terms.write_text(json.dumps(vocabulary), encoding="ascii")
        small_blocks = write_input_blocks(rows.iloc[:small], root / "small", batch)
        serial = run_shards(root / "small", root / "serial-check", terms, small_blocks, 1)
        parallel = run_shards(root / "small", root / "parallel-check", terms, small_blocks, 2)
        expected = fingerprint(root / "serial-check", small_blocks)
        if fingerprint(root / "parallel-check", small_blocks) != expected:
            raise RuntimeError("small_batch_features_differ")
        blocks = write_input_blocks(rows, root / "input", batch)
        configs = sorted({1, min(4, logical), min(8, logical)})
        repeats = {workers: [] for workers in configs}
        common = None
        for attempt, workers in enumerate([*configs, *reversed(configs)]):
            output = root / f"repeat-{attempt}"
            result = run_shards(root / "input", output, terms, blocks, workers)
            digest = fingerprint(output, blocks)
            if common is None:
                common = digest
            elif digest != common:
                raise RuntimeError("benchmark_features_differ")
            repeats[workers].append(result)
            for item in output.iterdir():
                item.unlink()
            output.rmdir()
    baseline = median(run["elapsed_seconds"] for run in repeats[1])
    return {
        "status": "complete", "logical_cpus": logical, "small_rows": small, "benchmark_rows": len(rows),
        "batch_rows": batch, "exact_feature_match": True, "small_check": [serial, parallel],
        "runs": [{"workers": w, "samples": runs,
                  "median_seconds": median(x["elapsed_seconds"] for x in runs),
                  "speedup": baseline / median(x["elapsed_seconds"] for x in runs),
                  "mean_host_cpu_percent": float(np.mean([x["mean_host_cpu_percent"] for x in runs])),
                  "sampled_peak_worker_rss_bytes": max(x["sampled_peak_worker_rss_bytes"] for x in runs),
                  "sum_worker_peak_rss_bytes": max(x["sum_worker_peak_rss_bytes"] for x in runs)}
                 for w, runs in repeats.items()],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-machine-id", required=True)
    args = parser.parse_args()
    train = args.train_csv.resolve(strict=True)
    probe = api.preflight(ROOT, train)
    api.armed(probe, True, args.expected_machine_id)
    started = perf_counter()
    try:
        metrics = profile(train)
    except Exception as error:
        frame = error.__traceback__
        while frame.tb_next is not None:
            frame = frame.tb_next
        metrics = {"status": "failed", "exception": type(error).__name__, "line": frame.tb_lineno,
                   "module": Path(frame.tb_frame.f_code.co_filename).name,
                   "winerror": getattr(error, "winerror", None)}
    result = {**probe, "task": TASK, "elapsed_seconds": perf_counter() - started,
              "runner_sha256": api.sha256(Path(__file__)), "development_metrics": metrics}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    main()
