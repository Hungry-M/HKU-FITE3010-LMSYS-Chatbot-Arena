"""Lock Bonsai teacher rows and build matched hard/KD targets once scored."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "distill-pilot"
sys.path.insert(0, str(HERE.parent / "qwen-r-f0-pair"))
TEXT = ["prompt", "response_a", "response_b"]
LABEL_COLUMNS = ("winner_model_a", "winner_model_b", "winner_tie")
TARGETS = ["target_a", "target_b", "target_tie"]
SEED = 143800
MODEL = "empero-ai/Qwen3.8-9B-Distill"
REVISION = "0934f3d2327ff2df2197495278c4c46ae5a56bd9"


def student_plan():
    return {
        "model": MODEL, "revision": REVISION, "labels": ["A", "B", "tie"],
        "initial_adapter": {
            "adapter_model.safetensors": "4acfef26afeb0007521b6c834b4dca27b4df6347a69fceca048c34132d93d264",
            "adapter_config.json": "0943ba5b1cce24924ab9868037c1f7952fbe78152597c1d90bbfe303b67d6df9",
        },
        "quantization": "NF4", "compute_dtype": "fp16",
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": .05,
        "lr": .00001, "weight_decay": .01, "warmup_fraction": .05,
        "training_tokens": 1024,
        "acceptance": {"tokens": 1536, "orders": "ab_ba_mean", "reference": "baseline", "schedule": "near8192"},
        "microbatch_per_card": 1, "effective_batch": 16, "epochs": 1,
        "steps_per_arm": 256, "seed": 42,
        "arms": {"hard": {"teacher_weight": 0.0}, "kd": {"teacher_weight": .5, "temperature": 1.0}},
    }


def load_frames():
    from score import STAGED, read_official, require

    ref = HERE.parent / "qwen-r-f0-pair/arena-project-experiment-datasets.zip"
    audit = json.loads((HERE / "verified-report.json").read_bytes())
    require(file_sha(ref), audit["reproduction_archive_sha256"], "teacher training archive")
    with ZipFile(ref) as package:
        csv_sha = json.loads(package.read("manifests/qwen-r-baseline-receipt.json"))["training_csv_sha256"]
        train = package.read("manifests/official-f0-train.txt").decode().splitlines()
        official_eval = package.read("manifests/official-f0-validation.txt").decode().splitlines()
        official = read_official(ROOT / "lmsys-chatbot-arena-dataset/train.csv", set(train) | set(official_eval), csv_sha)
        external = pd.read_json(BytesIO(package.read(STAGED + "external_train.jsonl")), lines=True,
                                dtype={"id": str}).set_index("id", verify_integrity=True)
        external_eval = pd.read_json(BytesIO(package.read(STAGED + "external_eval.jsonl")), lines=True,
                                     dtype={"id": str}).set_index("id", verify_integrity=True)
    cols = list(LABEL_COLUMNS)
    official_train = official.loc[train, TEXT].assign(label=official.loc[train, cols].to_numpy().argmax(axis=1))
    official_test = official.loc[official_eval, TEXT].assign(label=official.loc[official_eval, cols].to_numpy().argmax(axis=1))
    return audit, official_train, external[TEXT + ["label"]], official_test, external_eval[TEXT + ["label"]]


def select(rows, per_bin, seed):
    available = rows.copy()
    available["length"] = available[TEXT].fillna("").apply(lambda column: column.str.len()).sum(axis=1)
    available = available.sort_values("length", kind="stable")
    chosen = [available.iloc[positions].sample(n=per_bin, random_state=seed + i)
              for i, positions in enumerate(np.array_split(np.arange(len(available)), 4))]
    return pd.concat(chosen).drop(columns="length")


def write_csv(frame, name, directory=OUT):
    path = directory / name
    frame.to_csv(path, index_label="id", lineterminator="\n")
    return file_sha(path)


def file_sha(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def build():
    from score import canonicalize_prompt, require

    OUT.mkdir(exist_ok=True)
    audit, off, ext, off_eval, ext_eval = load_frames()
    excluded = set(off_eval.prompt.map(canonicalize_prompt)) | set(ext_eval.prompt.map(canonicalize_prompt))
    blocks = []
    for name, frame in (("official_f0_train", off), ("arena100k_train", ext)):
        groups = frame.prompt.map(canonicalize_prompt)
        available = frame.loc[~groups.isin(excluded) & ~groups.duplicated()]
        chosen = select(available, 512, SEED).assign(source=name)
        blocks.append(chosen)
        excluded.update(chosen.prompt.map(canonicalize_prompt))
    training = pd.concat(blocks, verify_integrity=True).sample(frac=1, random_state=SEED)
    require(len(training), 4096, "pilot training rows")
    require(training.prompt.map(canonicalize_prompt).nunique(), 4096, "distinct training prompt groups")
    validation = pd.concat((select(off_eval, 256, SEED + 8).assign(source="official_eval"),
                            select(ext_eval, 256, SEED + 16).assign(source="external_eval")), verify_integrity=True)
    require(set(training.index) & set(validation.index), set(), "training/validation IDs")
    lock = {"teacher": {"farm_job": 143800, "adapter_sha256": audit["adapter_sha256"], "tokens": 1536, "orders": "ab_ba_mean"},
            "student": student_plan(),
            "train_rows": len(training), "train_sources": training.source.value_counts().to_dict(),
            "validation_rows": len(validation), "validation_sources": validation.source.value_counts().to_dict(),
            "sample_seed": SEED, "files": {"teacher-input.csv": write_csv(training[TEXT], "teacher-input.csv"),
                                             "train-labels.csv": write_csv(training[["label", "source"]], "train-labels.csv"),
                                             "validation.csv": write_csv(validation, "validation.csv")}}
    (OUT / "pilot-lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"teacher": lock["teacher"], "train_sources": lock["train_sources"],
                      "validation_sources": lock["validation_sources"], "files": lock["files"]}), flush=True)


def checked_lock(directory=OUT):
    lock = json.loads((directory / "pilot-lock.json").read_bytes())
    for name, expected in lock["files"].items():
        if file_sha(directory / name) != expected:
            raise ValueError(f"Input hash mismatch: {name}")
    return lock


def relock_student():
    lock = checked_lock()
    lock["student"] = student_plan()
    (OUT / "pilot-lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(lock["student"]), flush=True)


def training_targets(hard, teacher, settings, anchor=None):
    weight = settings["teacher_weight"]
    method = settings.get("target", "three_class")
    if not 0 <= weight <= 1:
        raise ValueError("Teacher weight must be between zero and one")
    if method == "three_class":
        return (1. - weight) * hard + weight * (teacher / teacher.sum(1, keepdims=True))
    if method == "anchored_winner":
        if anchor is None or anchor.shape != hard.shape:
            raise ValueError("Anchored distillation requires matched hard-model probabilities")
        result = anchor.copy()
        decisive = hard[:, 2] == 0
        hard_ab = anchor[decisive, :2]
        hard_win = hard_ab.sum(1, keepdims=True)
        teacher_ab = teacher[decisive, :2]
        teacher_win = teacher_ab.sum(1, keepdims=True)
        conditional = np.divide(teacher_ab, teacher_win, out=np.zeros_like(teacher_ab), where=teacher_win > 0)
        blended = (1. - weight) * hard_ab + weight * hard_win * conditional
        result[decisive, :2] = np.where(teacher_win > 0, blended, hard_ab)
        return result
    if method != "conditional_winner":
        raise ValueError(f"Unknown training target: {method}")
    result = hard.copy()
    decisive = hard[:, 2] == 0
    winner_probs = teacher[decisive, :2]
    winner_mass = winner_probs.sum(1, keepdims=True)
    human = hard[decisive, :2]
    conditional = np.divide(winner_probs, winner_mass, out=human.copy(), where=winner_mass > 0)
    result[decisive, :2] = (1. - weight) * human + weight * conditional
    return result


def targets(paths, directory=OUT, anchor=None):
    lock = checked_lock(directory)
    payload = pd.read_csv(directory / "teacher-input.csv", dtype={"id": str}).set_index("id", verify_integrity=True)
    labels = pd.read_csv(directory / "train-labels.csv", dtype={"id": str}).set_index("id", verify_integrity=True)
    parts = [pd.read_csv(path, dtype={"id": str}, float_precision="round_trip").set_index("id", verify_integrity=True) for path in paths]
    p = pd.concat(parts, verify_integrity=True)
    if set(payload.index) != set(p.index):
        raise ValueError("Teacher prediction IDs differ from the frozen rows")
    p = p.loc[payload.index, list(LABEL_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1e-6, rtol=0):
        raise ValueError("Teacher output probability simplex failed")
    y = labels.loc[payload.index, "label"].to_numpy(dtype=int)
    if not np.isin(y, (0, 1, 2)).all():
        raise ValueError("Invalid human labels")
    hard = np.eye(3)[y]
    if anchor is not None:
        if set(anchor.index) != set(payload.index) or not anchor.index.is_unique:
            raise ValueError("Anchor prediction IDs differ from the frozen training rows")
        anchor = anchor.loc[payload.index, list(LABEL_COLUMNS)].to_numpy(dtype=float)
        if not np.isfinite(anchor).all() or (anchor < 0.).any() or not np.allclose(anchor.sum(1), 1., atol=1e-6, rtol=0):
            raise ValueError("Invalid hard-model anchor probabilities")
        anchor = anchor / anchor.sum(1, keepdims=True)
    written = {}
    for arm, settings in lock["student"]["arms"].items():
        a = training_targets(hard, p, settings, anchor=anchor)
        data = payload.assign(label=y).join(pd.DataFrame(a, index=payload.index, columns=TARGETS))
        name = f"{arm}-training.csv"
        written[name] = write_csv(data, name, directory)
    result = {"teacher": lock["teacher"], "sample_files": lock["files"], "arms": lock["student"]["arms"],
              "inputs": {str(path): file_sha(path) for path in paths}, "outputs": written}
    (directory / "targets-receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "relock-student", "targets"))
    parser.add_argument("predictions", nargs="*", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build()
    elif args.action == "relock-student":
        relock_student()
    elif args.predictions:
        targets(args.predictions)
    else:
        parser.error("Supply the exact teacher probability shard paths")
