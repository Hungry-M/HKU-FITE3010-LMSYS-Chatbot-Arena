"""Bundle the matched training-data study using audited fold and time references."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lan_runner.ml_task_receiver import check_manifest
from lan_runner.run_e1_char_svd_training_data import (
    AUGMENTATION_TASK, COMPOSITION_TASK, FOLLOWUP_TASKS, SOURCE_WEIGHT_TASK, SWAP_TASK, TASK,
)

ENTRYPOINT = "run_e1_char_svd_training_data.py"
PREVIOUS_TASK = "E1_CHAR_SVD_DEVELOPMENT_SUBSETS"


def sha256(body):
    return hashlib.sha256(body).hexdigest()


def audited_character_reference(receipt_path, split, refs, *, task=TASK, variant="expanded_char_svd"):
    receipt = json.loads(receipt_path.read_bytes())
    target = receipt["aggregate"]
    metrics = target["development_metrics"]
    if (receipt["task"] != task or receipt["status"] != "succeeded" or metrics["status"] != "complete"
            or metrics["scope"] != split or metrics["extension_sha256"] != refs["extension_sha256"]
            or not all(target[name] for name in ("hardware_match", "dataset_match", "dependencies_match"))):
        raise ValueError("source weighting requires the matching audited character baseline")
    if split == "time":
        source = metrics["time_validation"]
        official_rows, external_rows, validation_rows = 45_922, 87_621, 19_431
    else:
        source, = metrics["folds"]
        record = next(ref for ref in refs["folds"] if ref["fold"] == int(split[1]))
        official_rows, external_rows, validation_rows = (
            record["kaggle_fit_rows"], refs["extension_rows"], record["validation_rows"],
        )
        if source["fold"] != record["fold"]:
            raise ValueError("source weighting receipt fold mismatch")
    result = source["variants"][variant]
    score = result["log_loss"]
    if (source["status"] != "complete" or source["validation_rows"] != validation_rows
            or result["fit_rows"] != official_rows + external_rows
            or not math.isfinite(score)):
        raise ValueError("source weighting receipt metrics mismatch")
    if task == SOURCE_WEIGHT_TASK and (result["relative_external_weight"] != 0.5
                                       or result["official_rows"] != official_rows
                                       or result["external_rows"] != external_rows):
        raise ValueError("expected the frozen full external weight 0.5 reference")
    return score


def build(previous_bundle, previous_manifest, prepared, output, manifest_path, revision, split, base_manifest,
          source_weight_receipt=None, composition_receipt=None, swap_receipt=None, augmentation_receipt=None,
          followup_receipt=None, followup_method=None):
    previous = json.loads(previous_manifest.read_bytes())
    manifest = json.loads(base_manifest.read_bytes()) if base_manifest else previous
    check_manifest(previous)
    check_manifest(manifest)
    if revision <= manifest["revision"]:
        raise ValueError("use a new manifest revision")
    spec = previous["tasks"][PREVIOUS_TASK]
    if previous_bundle.stat().st_size != spec["bytes"] or sha256(previous_bundle.read_bytes()) != spec["sha256"]:
        raise ValueError("the audited predecessor bundle does not match its manifest")
    with ZipFile(previous_bundle) as bundle:
        internal = json.loads(bundle.read("manifest.json"))
        runtime = {name: bundle.read(f"runtime/{name}") for name in internal["runtime_sha256"]}
        api = bundle.read("lan_ml_api.py")
    if {name: sha256(data) for name, data in runtime.items()} != internal["runtime_sha256"]:
        raise ValueError("predecessor runtime digest mismatch")

    key = "char_svd_references.json"
    refs = json.loads(runtime[key])
    time = json.loads((prepared / "e1-time-augmentation.json").read_bytes())
    if time["extension_sha256"] != refs["extension_sha256"] or sorted(record["fold"] for record in refs["folds"]) != [0, 1, 2]:
        raise ValueError("the fold or time references do not match the audited data")
    if abs(refs["time_e1"] - time["augmented"]["log_loss"]) > 1e-12:
        raise ValueError("the historical time references disagree")
    refs["time_e1"] = {"55k": time["baseline"]["log_loss"], "expanded": time["augmented"]["log_loss"]}
    refs["split"] = split
    task = TASK
    if source_weight_receipt is not None:
        refs["source_weight_reference"] = {split: audited_character_reference(source_weight_receipt, split, refs)}
        task = SOURCE_WEIGHT_TASK
    if composition_receipt is not None:
        refs["composition_reference"] = audited_character_reference(composition_receipt, split, refs,
                                                                    task=SOURCE_WEIGHT_TASK, variant="weight_0.5")
        name = "scripts/compare_e1_char_svd_composition.py"
        runtime[name] = (ROOT / name).read_bytes()
        task = COMPOSITION_TASK
    comparison_receipt = augmentation_receipt or followup_receipt
    if swap_receipt is not None or comparison_receipt is not None:
        if comparison_receipt is not None:
            refs["swap_reference"] = audited_character_reference(comparison_receipt, split, refs,
                                                                 task=SWAP_TASK, variant="original")
            reference = audited_character_reference(comparison_receipt, split, refs,
                                                    task=SWAP_TASK, variant="swap_average")
            if followup_method is None:
                refs["augmentation_reference"] = reference
                task = AUGMENTATION_TASK
            else:
                refs["followup"] = {"method": followup_method, "reference": reference}
                name = "scripts/compare_e1_char_svd_followups.py"
                runtime[name] = (ROOT / name).read_bytes()
                task = FOLLOWUP_TASKS[followup_method]
        else:
            refs["swap_reference"] = audited_character_reference(swap_receipt, split, refs,
                                                                 task=SOURCE_WEIGHT_TASK, variant="weight_0.5")
            task = SWAP_TASK
        name = "scripts/compare_e1_char_svd_swap.py"
        runtime[name] = (ROOT / name).read_bytes()
    runtime[key] = json.dumps(refs).encode("ascii")
    for name in ("scripts/compare_e1_char_svd.py", "scripts/compare_e1_char_svd_training_data.py",
                 "scripts/run_ml_development.py", "src/arena/metrics.py"):
        runtime[name] = (ROOT / name).read_bytes()
    internal["runtime_sha256"] = {name: sha256(data) for name, data in runtime.items()}

    with ZipFile(output, "x", compression=ZIP_DEFLATED) as bundle:
        for name, data in runtime.items():
            bundle.writestr(f"runtime/{name}", data)
        bundle.writestr("lan_ml_api.py", api)
        bundle.write(ROOT / "lan_runner" / ENTRYPOINT, ENTRYPOINT)
        bundle.writestr("manifest.json", json.dumps(internal))
    manifest["revision"] = revision
    manifest["tasks"][task] = {"sha256": sha256(output.read_bytes()), "bytes": output.stat().st_size,
                               "entrypoint": ENTRYPOINT, "timeout_seconds": 7200, "pass_machine_id": True}
    check_manifest(manifest)
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(json.dumps(manifest["tasks"][task]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-bundle", type=Path, required=True)
    parser.add_argument("--previous-manifest", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--revision", type=int, required=True)
    parser.add_argument("--split", choices=("all", "development", "time", "f0", "f1", "f2"), default="all")
    parser.add_argument("--base-manifest", type=Path, help="Preserve tasks from the latest published manifest")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--source-weight-receipt", type=Path, help="Weight the expanded character model against this receipt")
    study.add_argument("--composition-receipt", type=Path, help="Compare external samples against the full 0.5 weight receipt")
    study.add_argument("--swap-receipt", type=Path, help="Compare answer-order averaging against the full 0.5 weight receipt")
    study.add_argument("--augmentation-receipt", type=Path, help="Compare swap training against audited swap inference")
    study.add_argument("--matching-receipt", type=Path, help="Compare last-turn matching against audited swap inference")
    study.add_argument("--two-stage-receipt", type=Path, help="Compare two prediction heads against audited swap inference")
    args = parser.parse_args()
    if args.output.exists() or args.manifest.exists():
        parser.error("choose new output paths")
    followup_receipt = args.matching_receipt or args.two_stage_receipt
    followup_method = ("last_turn_matching" if args.matching_receipt else "two_stage") if followup_receipt else None
    single_split = (args.source_weight_receipt or args.composition_receipt or args.swap_receipt
                    or args.augmentation_receipt or followup_receipt)
    if single_split and args.split not in ("f0", "f1", "f2", "time"):
        parser.error("use a single validation split for the requested ablation")
    build(args.previous_bundle, args.previous_manifest, args.prepared, args.output, args.manifest, args.revision,
          args.split, args.base_manifest, args.source_weight_receipt, args.composition_receipt, args.swap_receipt,
          args.augmentation_receipt, followup_receipt, followup_method)


if __name__ == "__main__":
    main()
