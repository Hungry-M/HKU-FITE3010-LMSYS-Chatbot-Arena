"""Build a code-only Compute 2.0 bundle against the audited R35 runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

WORD2VEC_WHEELS = {
    "gensim-4.4.0-cp310-cp310-win_amd64.whl": "724b93c9b6e92cd15837048c71b7fdd38059276c85dd1f9c0375576f0aea153f",
    "smart_open-6.4.0-py3-none-any.whl": "8d3ef7e6997e8e42dd55c74166ed21e6ac70664caa32dd940b26d54a8f6b4142",
}
CATBOOST_WHEEL = {
    "catboost-1.2.10-cp310-cp310-win_amd64.whl":
        "19de3cb267be3ddb8fd667a87f9e7d3c9ee31783c61ea9e6e6f036f666bddcc3",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r35", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--split", choices=("f0", "f1", "f2", "time"), required=True)
    parser.add_argument("--increment", type=Path)
    parser.add_argument("--window-increment", type=Path)
    parser.add_argument("--outside-result", type=Path)
    parser.add_argument("--downweight-result", type=Path)
    parser.add_argument("--equal-blend-result", type=Path)
    parser.add_argument("--low-memory-projection", action="store_true")
    parser.add_argument("--sparse-character", action="store_true")
    parser.add_argument("--persistent-character-workers", action="store_true")
    parser.add_argument("--expected-prompt-overlap", type=int)
    parser.add_argument("--word2vec-wheels", nargs=2, type=Path)
    feature_variant = parser.add_mutually_exclusive_group()
    feature_variant.add_argument("--catboost-wheel", type=Path)
    feature_variant.add_argument("--prompt-literal-features", action="store_true")
    feature_variant.add_argument("--sparse-word-features", action="store_true")
    parser.add_argument("--sparse-blend-result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tasks = json.loads(args.manifest.read_bytes())["tasks"]
    if sha256(args.r35.read_bytes()).hexdigest() != tasks["E1_CHAR_SVD_SWAP_TRAINING"]["sha256"]:
        raise ValueError("Unverified R35 baseline bundle")
    summary = json.loads(args.summary.read_bytes())
    reference = {scope: summary[scope]["candidate"] for scope in ("f0", "f1", "f2", "time")}
    increment = json.loads(args.increment.read_bytes()) if args.increment else None
    if increment is not None and (increment["rows"] != 94_917 or increment["window_rows"] != 0):
        raise ValueError("Expected only the audited out-of-window Arena increment")
    if args.word2vec_wheels:
        wheel_hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in args.word2vec_wheels}
        if increment or wheel_hashes != WORD2VEC_WHEELS:
            parser.error("Word2Vec ablation uses 165k and the two pinned Windows dependencies")
    if args.window_increment and not args.outside_result:
        parser.error("a window comparison requires both increments and the matching outside result")
    if args.outside_result and not increment:
        parser.error("an outside reference requires the matching increment manifest")
    if args.downweight_result and (not increment or args.window_increment or args.outside_result):
        parser.error("a lower-weight reference requires the matching outside increment")
    if args.equal_blend_result and (not increment or args.window_increment or args.outside_result):
        parser.error("an equal-blend reference requires the matching outside increment")
    if args.low_memory_projection and not args.equal_blend_result:
        parser.error("the projection benchmark requires the audited equal-blend result")
    if args.sparse_character and not args.low_memory_projection:
        parser.error("the sparse character comparison requires the low-memory projection runtime")
    if args.catboost_wheel or args.prompt_literal_features:
        if not (args.sparse_blend_result and args.sparse_character):
            parser.error("the replacement comparison requires the audited sparse blend")
    if args.sparse_word_features and (not args.sparse_character
                                      or (args.split in ("f0", "time") and not args.sparse_blend_result)):
        parser.error("sparse words require the sparse control; F0 and time also require its prior Windows result")
    if args.prompt_literal_features and not args.persistent_character_workers:
        parser.error("the literal features require the persistent extractor")
    if args.catboost_wheel:
        if {args.catboost_wheel.name: sha256(args.catboost_wheel.read_bytes()).hexdigest()} != CATBOOST_WHEEL:
            raise ValueError("Unexpected CatBoost wheel fingerprint")
    window = None
    if args.window_increment:
        window = json.loads(args.window_increment.read_bytes())
        if window["rows"] != 11_168 or window["window_rows"] != 11_168:
            raise ValueError("Expected only the audited Arena window votes")
    outside_loss = None
    if args.outside_result:
        with ZipFile(args.outside_result) as receipt:
            outside = json.loads(receipt.read("artifacts/report.json"))
        variants = outside["comparison"]["variants"]
        if (outside["status"] != "complete" or outside["scope"] != args.split or outside["model_threads"] != [24]
                or outside["increment_sha256"] != increment["sha256"]
                or abs(variants["expanded"]["log_loss"] - reference[args.split]) > 1e-6):
            raise ValueError("The outside result does not reproduce the audited control")
        outside_loss = variants["candidate"]["log_loss"]
        if window is not None:
            reference[args.split] = outside_loss
    downweighted_loss = None
    if args.downweight_result:
        with ZipFile(args.downweight_result) as receipt:
            previous = json.loads(receipt.read("artifacts/report.json"))
        variants = previous["comparison"]["variants"]
        if (previous["status"] != "complete" or previous["scope"] != args.split or previous["model_threads"] != [24]
                or previous["increment_sha256"] != increment["sha256"]
                or abs(variants["expanded"]["log_loss"] - reference[args.split]) > 1e-6):
            raise ValueError("The lower-weight result does not reproduce the frozen 165k control")
        downweighted_loss = variants["candidate_100k_0p25"]["log_loss"]
    equal_loss = None
    if args.equal_blend_result:
        with ZipFile(args.equal_blend_result) as receipt:
            previous = json.loads(receipt.read("artifacts/report.json"))
        variants = previous["comparison"]["variants"]
        if (previous["status"] != "complete" or previous["scope"] != args.split or previous["model_threads"] != [24]
                or previous["increment_sha256"] != increment["sha256"]
                or abs(variants["expanded"]["log_loss"] - reference[args.split]) > 1e-6):
            raise ValueError("The equal blend did not reproduce the frozen 165k control")
        parent_loss = variants["candidate_100k_0p25"]["log_loss"]
        if downweighted_loss is not None and abs(parent_loss - downweighted_loss) > 1e-6:
            raise ValueError("The equal blend differs from the audited lower-weight parent")
        downweighted_loss = parent_loss
        equal_loss = variants["blend_equal"]["log_loss"]
    sparse_loss = None
    if args.sparse_blend_result:
        with ZipFile(args.sparse_blend_result) as receipt:
            previous = json.loads(receipt.read("artifacts/report.json"))
        variants = previous["comparison"]["variants"]
        if (previous["status"] != "complete" or previous["scope"] != args.split or previous["model_threads"] != [24]
                or previous["increment_sha256"] != increment["sha256"]
                or abs(variants["blend_equal"]["log_loss"] - equal_loss) > 1e-6):
            raise ValueError("The sparse blend does not reproduce the audited equal blend")
        sparse_loss = variants["blend_sparse_character"]["log_loss"]
    entry = Path(__file__).with_name("run_e1_compute2.py")
    runner = entry.read_bytes()
    compile(runner, entry.name, "exec")
    with ZipFile(args.r35) as source, ZipFile(args.output, "x", ZIP_DEFLATED) as target:
        for name in source.namelist():
            if (name.startswith("runtime/") or name == "lan_ml_api.py") and name != "runtime/char_svd_references.json":
                if args.persistent_character_workers and name == "runtime/scripts/arena_char_workers.py":
                    target.write(entry.parents[1] / "scripts/arena_char_workers.py", name)
                    continue
                target.writestr(name, source.read(name))
        records = json.loads(source.read("runtime/char_svd_references.json"))
        records["split"] = args.split
        if outside_loss is not None and window is None:
            records["expected_outside_log_loss"] = outside_loss
        if downweighted_loss is not None:
            records["expected_downweighted_log_loss"] = downweighted_loss
        if equal_loss is not None:
            records["expected_equal_blend_log_loss"] = equal_loss
            module = entry.parents[1] / "scripts/compare_e1_conditional_blend.py"
            compile(module.read_bytes(), module.name, "exec")
            target.write(module, "runtime/scripts/compare_e1_conditional_blend.py")
        if args.low_memory_projection:
            module = entry.parents[1] / "scripts/low_memory_e1_projection.py"
            compile(module.read_bytes(), module.name, "exec")
            target.write(module, "runtime/scripts/low_memory_e1_projection.py")
        if args.sparse_character:
            module = entry.parents[1] / "scripts/compare_e1_sparse_character.py"
            compile(module.read_bytes(), module.name, "exec")
            target.write(module, "runtime/scripts/compare_e1_sparse_character.py")
        if sparse_loss is not None:
            records["expected_sparse_blend_log_loss"] = sparse_loss
        if args.prompt_literal_features:
            module = entry.parents[1] / "scripts/prompt_literal_features.py"
            compile(module.read_bytes(), module.name, "exec")
            target.write(module, "runtime/scripts/prompt_literal_features.py")
        if args.sparse_word_features:
            module = entry.parents[1] / "scripts/compare_e1_sparse_words.py"
            compile(module.read_bytes(), module.name, "exec")
            target.write(module, "runtime/scripts/compare_e1_sparse_words.py")
        if args.catboost_wheel:
            module = entry.parents[1] / "scripts/compare_e1_catboost.py"
            compile(module.read_bytes(), module.name, "exec")
            target.write(module, "runtime/scripts/compare_e1_catboost.py")
            with ZipFile(args.catboost_wheel) as dependency:
                for member in dependency.infolist():
                    if not member.is_dir():
                        target.writestr(f"runtime/catboost_vendor/{member.filename}", dependency.read(member),
                                        compresslevel=1)
        if args.expected_prompt_overlap is not None:
            records["expected_increment_prompt_overlap"] = args.expected_prompt_overlap
        target.writestr("runtime/char_svd_references.json", json.dumps(records))
        target.writestr("runtime/compute2-references.json", json.dumps(reference))
        target.writestr(entry.name, runner)
        if increment is not None:
            target.writestr("runtime/arena100k-outside-window.json", json.dumps(increment))
        if window is not None:
            target.writestr("runtime/arena100k-window-only.json", json.dumps(window))
        if args.word2vec_wheels:
            module = entry.parents[1] / "scripts/compare_e1_word2vec.py"
            compile(module.read_bytes(), module.name, "exec")
            target.write(module, "runtime/scripts/compare_e1_word2vec.py")
            for wheel in args.word2vec_wheels:
                with ZipFile(wheel) as dependency:
                    for member in dependency.infolist():
                        if not member.is_dir():
                            target.writestr(f"runtime/word2vec_vendor/{member.filename}", dependency.read(member))
    with ZipFile(args.output) as packaged:
        if packaged.testzip() is not None:
            raise ValueError("Compute 2.0 package integrity check failed")
    print(json.dumps({"bytes": args.output.stat().st_size, "sha256": sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
