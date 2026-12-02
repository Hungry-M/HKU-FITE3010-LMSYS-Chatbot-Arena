"""Package the word SVD comparison with already audited same-fold branch probabilities."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

WORKTREE = Path(__file__).resolve().parents[1]
GROUPING_SHA256 = "abad0a5542bee5788e0255da7649f38b80c7493e0026775e95f2a93bd71d3380"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--grouping", type=Path, required=True)
    parser.add_argument("--split", choices=("f0", "time"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    stem = f"streamed-softmax-branches-{args.split}"
    result = args.artifacts / f"target-{stem}.zip"
    audit = json.loads((args.artifacts / f"{stem}-audit.json").read_bytes())
    receipt = json.loads((args.artifacts / f"{stem}-result-receipt.json").read_bytes())
    if (receipt["status"] != "succeeded" or receipt["id"] != audit["id"]
            or sha256(result.read_bytes()).hexdigest() != receipt["result_sha256"]
            or receipt["result_sha256"] != audit["archive_sha256"]):
        raise ValueError("The branch archive differs from its verified receipt")
    with ZipFile(result) as archive:
        report = json.loads(archive.read("artifacts/report.json"))
        variants = report["comparison"]["variants"]
        branch = variants["blend_sparse_softmax_streamed"]["branch_export"]
        probabilities = archive.read(f"artifacts/{branch['file']}")
    if (report["status"] != "complete" or report["scope"] != args.split or report["job_id"] != audit["id"]
            or branch["rows"] != audit["validation_rows"]
            or sha256(probabilities).hexdigest() != branch["sha256"] or branch["sha256"] != audit["branch_csv_sha256"]):
        raise ValueError("Unexpected archived branch comparison or probability digest")
    base = WORKTREE / "configs/ml_v1_e1_char_word_streamed_softmax_fixed_tie.json"
    base_bytes = base.read_bytes()
    baseline = json.loads(base_bytes)
    grouping = args.grouping.read_bytes()
    if sha256(grouping).hexdigest() != GROUPING_SHA256:
        raise ValueError("The length protocol differs from the common frozen grouping")
    screening = json.loads((args.artifacts / "streamed-softmax-tie-calibration-screen.json").read_bytes())
    if sha256(base_bytes).hexdigest() != screening["baseline"]["config_sha256"]:
        raise ValueError("The fixed-tie audit used a different baseline configuration")
    expected = {
        "parent_165k": variants["expanded"]["log_loss"],
        "parent_260k": variants["candidate_100k_0p25"]["log_loss"],
        "tree_average": variants["blend_equal"]["log_loss"],
        "sparse": variants["sparse_softmax_streamed"]["log_loss"],
        "fixed_45_45_10": variants["blend_sparse_softmax_streamed"]["log_loss"],
        "baseline": screening[args.split]["log_loss"]["fixed_tie"],
    }
    reference = {
        "scope": args.split, "baseline_submission": screening["baseline"]["kaggle_ref"],
        "baseline_config_sha256": screening["baseline"]["config_sha256"],
        "source_job_id": report["job_id"], "branch_sha256": branch["sha256"],
        "validation_rows": branch["rows"], "training_rows": variants["expanded"]["original_fit_rows"],
        "grouping_sha256": GROUPING_SHA256, "decisive_sparse_weight": baseline["decisive_sparse_weight"],
        "expected_log_loss": expected,
    }
    runtime = args.artifacts / f"E1-{args.split}-Compute21-streamed-softmax-branches.zip"
    overrides = {
        "run_e1_word_svd.py": WORKTREE / "lan_runner/run_e1_word_svd.py",
        "runtime/scripts/compare_e1_char_svd_training_data.py": WORKTREE / "scripts/compare_e1_char_svd_training_data.py",
        "runtime/scripts/compare_e1_sparse_character.py": WORKTREE / "scripts/compare_e1_sparse_character.py",
        "runtime/scripts/low_memory_e1_projection.py": WORKTREE / "scripts/low_memory_e1_projection.py",
    }
    with ZipFile(runtime) as old:
        records = json.loads(old.read("runtime/char_svd_references.json"))
        solver = old.read("runtime/streamed-softmax-freeze.json")
        protocol = old.read("runtime/configs/ml_v1.json").replace(b"\r\n", b"\n")
        if (records["split"] != args.split or records["extension_sha256"] != report["extension_sha256"]
                or sha256(protocol).hexdigest() != audit["split_sha256"]
                or sha256(solver).hexdigest() != audit["candidate_freeze_sha256"]):
            raise ValueError("The packaged split or solver differs from the cached branches")
        with ZipFile(args.output, "x", ZIP_DEFLATED) as package:
            for member in old.namelist():
                if member not in overrides:
                    package.writestr(member, old.read(member))
            for name, source in overrides.items():
                data = source.read_bytes()
                compile(data, name, "exec")
                package.writestr(name, data)
            package.writestr("runtime/word-svd-branches.csv", probabilities)
            package.writestr("runtime/word_svd_groups.py", grouping)
            package.writestr("runtime/word-svd-reference.json", json.dumps(reference, indent=2) + "\n")
    with ZipFile(args.output) as package:
        if package.testzip() is not None:
            raise ValueError("Word SVD bundle integrity check failed")
    print(json.dumps({"sha256": sha256(args.output.read_bytes()).hexdigest(), **reference}))


if __name__ == "__main__":
    main()
