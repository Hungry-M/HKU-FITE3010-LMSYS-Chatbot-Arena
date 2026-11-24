"""Extract ordered E1 and character count blocks using independent Python processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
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


def extract_blocks(input_dir: Path, output_dir: Path, terms: dict, indexes: list[int], *, prompt_literals=False) -> None:
    import numpy as np
    import pandas as pd

    from arena.data import PROMPT_COLUMNS
    from arena.parallel_text_features import extract_pair_features
    from scripts.compare_e1_char_svd import count_batch

    for index in indexes:
        rows = json.loads((input_dir / f"{index:05d}.json").read_bytes())
        frame = pd.DataFrame(rows, columns=PROMPT_COLUMNS)
        e1 = extract_pair_features(frame)
        if prompt_literals:
            from scripts.prompt_literal_features import extract_prompt_literals

            e1 = pd.concat([e1, extract_prompt_literals(frame)], axis=1)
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


def wave_metrics(output_dir, count, started, peak):
    elapsed = perf_counter() - started
    reports = [json.loads((output_dir / f"worker-{index}.json").read_text()) for index in range(count)]
    cpu = sum(report["cpu_seconds"] for report in reports)
    return {"workers": count, "elapsed_seconds": elapsed, "worker_cpu_seconds": cpu,
            "mean_cpu_cores": cpu / elapsed, "mean_host_cpu_percent": 100 * cpu / (elapsed * (os.cpu_count() or 1)),
            "sampled_peak_worker_rss_bytes": peak,
            "sum_worker_peak_rss_bytes": sum(report["peak_rss_bytes"] for report in reports)}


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
    return wave_metrics(output_dir, count, started, peak)


@contextmanager
def persistent_shards(vocabulary, workers, *, prompt_literals=False):
    """Reuse Python imports across waves, with the file format shared by both modes."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    processes = []

    def dispatch(input_dir, output_dir, _vocabulary, blocks, _workers):
        output_dir.mkdir()
        started = perf_counter()
        count = min(blocks, workers)
        pending = {index for index in range(count)}
        peak = 0
        command = (json.dumps([str(input_dir), str(output_dir), count, blocks]) + "\n").encode("ascii")
        for job in processes[:count]:
            job.stdin.write(command)
            job.stdin.flush()
        while pending:
            if any(job.poll() is not None for job in processes):
                raise RuntimeError("persistent feature worker exited before the wave completed")
            pending = {index for index in pending if not (output_dir / f"worker-{index}.json").is_file()}
            if sys.platform == "win32":
                peak = max(peak, sum(working_set(job.pid)[0] for job in processes))
            if pending:
                sleep(0.15)
        return wave_metrics(output_dir, count, started, peak)

    try:
        for shard in range(workers):
            command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--persistent", str(vocabulary), str(shard)]
            if prompt_literals:
                command.append("--prompt-literals")
            processes.append(subprocess.Popen(
                command,
                env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ))
        yield dispatch
    finally:
        for job in processes:
            try:
                job.stdin.close()
            except BrokenPipeError:
                pass
        for job in processes:
            try:
                job.wait(timeout=3)
            except subprocess.TimeoutExpired:
                job.kill()
                job.wait()


def run_worker(src, dst, terms, worker, stride, total, *, prompt_literals=False):
    start_cpu = process_time()
    extract_blocks(src, dst, terms, list(range(worker, total, stride)), prompt_literals=prompt_literals)
    stats = {"cpu_seconds": process_time() - start_cpu,
             "peak_rss_bytes": working_set()[1] if sys.platform == "win32" else 0}
    report = dst / f"worker-{worker}.json"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(json.dumps(stats), encoding="ascii")
    temporary.replace(report)


def extract_independent(frame, vocabulary: dict, scratch: Path, workers: int, batch_rows: int, *,
                        persistent=False, prompt_literals=False):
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
    feature_count = 80
    if prompt_literals:
        from scripts.prompt_literal_features import LITERAL_COLUMNS

        if not persistent:
            raise ValueError("Prompt literals require the persistent extractor")
        feature_count += len(LITERAL_COLUMNS)
    features = np.empty((len(frame), feature_count), dtype=np.float32)
    names = None
    stages = []
    with TemporaryDirectory(prefix="shards-", dir=scratch) as temporary:
        root = Path(temporary)
        terms = root / "vocabulary.json"
        terms.write_text(json.dumps(vocabulary), encoding="ascii")
        wave_runner = persistent_shards(terms, workers, prompt_literals=prompt_literals) if persistent else nullcontext(run_shards)
        with wave_runner as run_wave:
            for start in range(0, len(frame), wave_rows):
                with TemporaryDirectory(dir=root) as wave:
                    src, dst = Path(wave) / "input", Path(wave) / "output"
                    blocks = write_input_blocks(frame.iloc[start:start + wave_rows], src, batch_rows)
                    stages.append(run_wave(src, dst, terms, blocks, workers))
                    row = start
                    for index in range(blocks):
                        with np.load(dst / f"{index:05d}.npz", allow_pickle=False) as arrays:
                            e1 = arrays["e1"]
                            schema = arrays["names"].tolist()
                            if names is None:
                                names = schema
                            if schema != names or e1.shape[1] != feature_count:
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
                if persistent and (len(stages) % 8 == 0 or row == len(frame)):
                    print(f"Character counts: {row:,}/{len(frame):,}", flush=True)
    counts = tuple(csr_matrix(
        (np.memmap(values, mode="r", dtype=np.float32), np.memmap(indices, mode="r", dtype=np.int32),
         np.asarray(pointer, dtype=np.int32)), shape=(len(frame), len(vocabulary)), copy=False,
    ) for (values, indices), pointer in zip(destination, offsets, strict=True))
    cpu = sum(stage["worker_cpu_seconds"] for stage in stages)
    wall = sum(stage["elapsed_seconds"] for stage in stages)
    metrics = {"workers": workers, "waves": len(stages), "worker_elapsed_seconds": wall,
               "mean_host_cpu_percent": 100 * cpu / (wall * (os.cpu_count() or 1)),
               "max_sum_worker_peak_rss_bytes": max(stage["sum_worker_peak_rss_bytes"] for stage in stages)}
    if persistent:
        metrics["worker_reuse"] = True
        metrics["mean_worker_cpu_cores"] = cpu / wall
    return pd.DataFrame(features, columns=names), counts, metrics


if __name__ == "__main__":
    if sys.argv[1] == "--persistent":
        terms = json.loads(Path(sys.argv[2]).read_bytes())
        worker = int(sys.argv[3])
        for command in sys.stdin.buffer:
            src, dst, stride, total = json.loads(command)
            run_worker(Path(src), Path(dst), terms, worker, stride, total, prompt_literals="--prompt-literals" in sys.argv[4:])
    else:
        src, dst, vocab = map(Path, sys.argv[1:4])
        worker, stride, total = map(int, sys.argv[4:])
        run_worker(src, dst, json.loads(vocab.read_bytes()), worker, stride, total)
