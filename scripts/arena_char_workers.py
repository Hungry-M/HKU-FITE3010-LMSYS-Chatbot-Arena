"""Extract ordered E1 and character count blocks using independent Python processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def write_input_blocks(frame, input_dir: Path, batch_rows: int) -> int:
    """Create identical input blocks for either execution mode."""
    from arena.data import PROMPT_COLUMNS

    input_dir.mkdir()
    fields = frame.loc[:, list(PROMPT_COLUMNS)]
    for index, start in enumerate(range(0, len(frame), batch_rows)):
        block = fields.iloc[start:start + batch_rows]
        (input_dir / f"{index:05d}.json").write_text(
            block.to_json(orient="values", force_ascii=False), encoding="utf-8",
        )
    return (len(frame) + batch_rows - 1) // batch_rows


def extract_blocks(input_dir: Path, output_dir: Path, vocabulary: Path, indexes: list[int]) -> None:
    import numpy as np
    import pandas as pd

    from arena.data import PROMPT_COLUMNS
    from arena.parallel_text_features import extract_pair_features
    from scripts.compare_e1_char_svd import count_batch

    terms = json.loads(vocabulary.read_bytes())
    for index in indexes:
        rows = json.loads((input_dir / f"{index:05d}.json").read_bytes())
        frame = pd.DataFrame(rows, columns=PROMPT_COLUMNS)
        e1 = extract_pair_features(frame)
        fields = tuple(frame[col] for col in PROMPT_COLUMNS)
        arrays = {"e1": e1.to_numpy(), "names": np.asarray(e1.columns, dtype=str)}
        for i, matrix in enumerate(count_batch(fields, terms)):
            arrays[f"data{i}"] = matrix.data
            arrays[f"indices{i}"] = matrix.indices
            arrays[f"indptr{i}"] = matrix.indptr
        np.savez(output_dir / f"{index:05d}.npz", **arrays)


def working_set(pid: int | None = None) -> tuple[int, int]:
    """Read current and peak resident working set on Windows."""
    import ctypes as C
    from ctypes import wintypes as W

    class Counters(C.Structure):
        _fields_ = [("cb", W.DWORD), ("PageFaultCount", W.DWORD)] + [
            (name, C.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (W.DWORD, W.BOOL, W.DWORD)
    kernel.OpenProcess.restype = W.HANDLE
    kernel.CloseHandle.argtypes = (W.HANDLE,)
    kernel.GetCurrentProcess.restype = W.HANDLE
    query = C.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = (W.HANDLE, C.POINTER(Counters), W.DWORD)
    handle = kernel.GetCurrentProcess() if pid is None else kernel.OpenProcess(0x410, False, pid)
    if not handle:
        return 0, 0
    try:
        counters = Counters()
        counters.cb = C.sizeof(counters)
        if not query(handle, C.byref(counters), counters.cb):
            return 0, 0
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    finally:
        if pid is not None:
            kernel.CloseHandle(handle)


def run_shards(input_dir: Path, output_dir: Path, vocabulary: Path, blocks: int, workers: int) -> dict:
    """Launch ordinary subprocesses with file I/O and no multiprocessing pipes."""
    output_dir.mkdir()
    count = min(workers, blocks)
    processes = []
    peak = 0
    started = perf_counter()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    try:
        for shard in range(count):
            cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(input_dir), str(output_dir),
                   str(vocabulary), str(shard), str(count), str(blocks)]
            processes.append(subprocess.Popen(
                cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ))
        while True:
            active = [job for job in processes if job.poll() is None]
            if any(job.returncode not in (None, 0) for job in processes):
                raise RuntimeError("independent_feature_worker_failed")
            if not active:
                break
            if sys.platform == "win32":
                peak = max(peak, sum(working_set(job.pid)[0] for job in active))
            sleep(0.25)
    finally:
        for job in processes:
            if job.poll() is None:
                job.kill()
        for job in processes:
            job.wait()
    elapsed = perf_counter() - started
    reports = [json.loads((output_dir / f"worker-{index}.json").read_text()) for index in range(count)]
    cpu = sum(report["cpu_seconds"] for report in reports)
    return {"workers": count, "elapsed_seconds": elapsed, "worker_cpu_seconds": cpu,
            "mean_cpu_cores": cpu / elapsed, "mean_host_cpu_percent": 100 * cpu / (elapsed * (os.cpu_count() or 1)),
            "sampled_peak_worker_rss_bytes": peak,
            "sum_worker_peak_rss_bytes": sum(report["peak_rss_bytes"] for report in reports)}


def extract_independent(frame, vocabulary: dict, scratch: Path, workers: int, batch_rows: int):
    """Bound temporary shard files and reassemble the original row order."""
    from tempfile import TemporaryDirectory

    import numpy as np
    import pandas as pd
    from scipy.sparse import csr_matrix

    from arena.data import PROMPT_COLUMNS

    destination = [(scratch / f"{field}.values", scratch / f"{field}.indices") for field in PROMPT_COLUMNS]
    offsets = [[0] for _ in destination]
    # Cap each worker wave at 4,096 rows, including serialized text and sparse outputs.
    wave_rows = 4_096
    features = np.empty((len(frame), 80), dtype=np.float32)
    names = None
    stages = []
    with TemporaryDirectory(prefix="shards-", dir=scratch) as temporary:
        root = Path(temporary)
        terms = root / "vocabulary.json"
        terms.write_text(json.dumps(vocabulary), encoding="ascii")
        for start in range(0, len(frame), wave_rows):
            with TemporaryDirectory(dir=root) as wave:
                src, dst = Path(wave) / "input", Path(wave) / "output"
                blocks = write_input_blocks(frame.iloc[start:start + wave_rows], src, batch_rows)
                stages.append(run_shards(src, dst, terms, blocks, workers))
                row = start
                for index in range(blocks):
                    with np.load(dst / f"{index:05d}.npz", allow_pickle=False) as arrays:
                        e1 = arrays["e1"]
                        schema = arrays["names"].tolist()
                        if names is None:
                            names = schema
                        if schema != names or e1.shape[1] != 80:
                            raise ValueError("unexpected E1 shard feature schema")
                        features[row:row + len(e1)] = e1
                        row += len(e1)
                        for i, ((values, indices), pointer) in enumerate(zip(destination, offsets, strict=True)):
                            with values.open("ab") as data_file, indices.open("ab") as index_file:
                                arrays[f"data{i}"].tofile(data_file)
                                arrays[f"indices{i}"].tofile(index_file)
                            pointer.extend(arrays[f"indptr{i}"][1:].astype(np.int64) + pointer[-1])
                if row != min(start + wave_rows, len(frame)):
                    raise ValueError("independent shards changed the row count")
    counts = tuple(csr_matrix(
        (np.memmap(values, mode="r", dtype=np.float32), np.memmap(indices, mode="r", dtype=np.int32),
         np.asarray(pointer, dtype=np.int32)), shape=(len(frame), len(vocabulary)), copy=False,
    ) for (values, indices), pointer in zip(destination, offsets, strict=True))
    cpu = sum(stage["worker_cpu_seconds"] for stage in stages)
    wall = sum(stage["elapsed_seconds"] for stage in stages)
    metrics = {"workers": workers, "waves": len(stages), "worker_elapsed_seconds": wall,
               "mean_host_cpu_percent": 100 * cpu / (wall * (os.cpu_count() or 1)),
               "max_sum_worker_peak_rss_bytes": max(stage["sum_worker_peak_rss_bytes"] for stage in stages)}
    return pd.DataFrame(features, columns=names), counts, metrics


if __name__ == "__main__":
    src, dst, vocab = map(Path, sys.argv[1:4])
    worker, stride, total = map(int, sys.argv[4:])
    start_cpu = process_time()
    extract_blocks(src, dst, vocab, list(range(worker, total, stride)))
    stats = {"cpu_seconds": process_time() - start_cpu,
             "peak_rss_bytes": working_set()[1] if sys.platform == "win32" else 0}
    (dst / f"worker-{worker}.json").write_text(json.dumps(stats), encoding="ascii")
