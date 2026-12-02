"""Generate the standalone offline notebook and its Compute 2.0 check bundle."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_e1_char_svd_notebook import INPUT_SOURCE
from scripts.build_e1_char_svd_weighted_notebook import TRAINING_SOURCES
from scripts.build_kaggle_notebook import _code_cell, build_notebook

FREEZE = ROOT / "configs/ml_v1_e1_char_cross_data_blend.json"
NOTEBOOK = ROOT / "notebooks/submit_e1_char_cross_data_blend.ipynb"
SPARSE_FREEZE = ROOT / "configs/ml_v1_e1_char_sparse_blend.json"
SPARSE_NOTEBOOK = ROOT / "notebooks/submit_e1_char_sparse_blend.ipynb"
WORD_FREEZE = ROOT / "configs/ml_v1_e1_char_word_sparse_blend.json"
WORD_NOTEBOOK = ROOT / "notebooks/submit_e1_char_word_sparse_blend.ipynb"
STREAMED_SOFTMAX_NOTEBOOK = ROOT / "notebooks/submit_e1_char_word_streamed_softmax.ipynb"
BLOCKED_SVD_NOTEBOOK = ROOT / "notebooks/submit_e1_char_word_streamed_softmax_blocked_svd.ipynb"
DECISIVE_NOTEBOOK = ROOT / "notebooks/submit_e1_char_word_streamed_softmax_fixed_tie.ipynb"
VALIDATOR = ROOT / "lan_runner/run_e1_char_svd_blend_notebook_check.py"
SOURCES = (
    *TRAINING_SOURCES, "src/arena/baseline.py", "src/arena/calibration.py", "src/arena/metrics.py",
    "src/arena/prompt_style.py", "src/arena/submission.py", "src/arena/validation.py", "src/arena/s2bt.py",
    "scripts/compare_e1_char_svd_swap.py", "scripts/compare_e1_char_svd_training_data.py",
    "scripts/compare_arena140k_time.py", "scripts/prepare_data.py", "scripts/run_ml_development.py",
    "scripts/train_lgbm_baseline.py", "scripts/predict_e1_char_svd_blend.py", "lan_runner/run_e1_compute2.py",
    "scripts/low_memory_e1_projection.py",
    "scripts/compare_e1_sparse_character.py",
)
RUN = INPUT_SOURCE + '''
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def training_path(variable, filename, files_directory):
    configured = os.environ.get(variable)
    if configured:
        return Path(configured)
    matches = list(Path("/kaggle/input").rglob(filename))
    if len(matches) == 1:
        return matches[0]
    packages = list(Path("/kaggle/input").rglob("arena-inputs.zip"))
    if matches or len(packages) != 1:
        raise FileNotFoundError(f"Attach exactly one {filename} or the audited arena-inputs.zip")
    output = files_directory / filename
    with ZipFile(packages[0]) as archive, archive.open(filename) as source, output.open("xb") as target:
        shutil.copyfileobj(source, target, length=8 * 1024**2)
    return output


working = Path(os.environ.get("LMSYS_WORKING_DIR", "/kaggle/working"))
working.mkdir(parents=True, exist_ok=True)
scratch = Path(os.environ.get("LMSYS_SCRATCH_DIR", str(working)))
with TemporaryDirectory(prefix="e1-cross-data-", dir=working) as temporary:
    root = Path(temporary)
    extension = training_path("LMSYS_EXTENSION_CSV", "train-extension.csv", root)
    increment = training_path("LMSYS_ARENA100K_CSV", "arena100k-outside-window.csv", root)
    for name, source in SOURCES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    freeze = root / "freeze.json"
    freeze.write_text(json.dumps(FREEZE), encoding="utf-8")
    report = root / "report.json"
    check = ["--verify-swap"] if os.environ.get("LMSYS_VERIFY_SWAP") == "1" else []
    subprocess.run([
        sys.executable, "-I", "-B", str(root / "scripts/predict_e1_char_svd_blend.py"),
        "--data-dir", str(data_dir), "--extension", str(extension), "--increment", str(increment),
        "--output", str(working / "submission.csv"), "--scratch", str(scratch),
        "--freeze", str(freeze), "--report", str(report), *check,
    ], check=True)
    RESULTS = json.loads(report.read_bytes())
if os.environ.get("LMSYS_WRITE_REPORT") == "1":
    (working / "validation-report.json").write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
print(f"Prepared {RESULTS['submission_rows']:,} predictions.")
'''


def build_blend_notebook(*, sparse_character=False, sparse_words=False, streamed_softmax_freeze=None,
                         blocked_svd_freeze=None, decisive_freeze=None):
    sparse_words = sparse_words or streamed_softmax_freeze is not None
    freeze = json.loads(FREEZE.read_bytes())
    if sparse_character or sparse_words:
        variant = json.loads(SPARSE_FREEZE.read_bytes())
        if variant["base_freeze_sha256"] != sha256(FREEZE.read_bytes()).hexdigest():
            raise ValueError("The sparse blend's two parent configurations differ from the freeze")
        freeze.update(variant)
    paths = SOURCES
    if sparse_words:
        word_variant = json.loads(WORD_FREEZE.read_bytes())
        if word_variant["base_sparse_freeze_sha256"] != sha256(SPARSE_FREEZE.read_bytes()).hexdigest():
            raise ValueError("The word blend differs from the original sparse freeze")
        freeze.update(word_variant)
        paths = (*paths, "scripts/compare_e1_sparse_words.py")
    if streamed_softmax_freeze is not None:
        candidate = json.loads(streamed_softmax_freeze.read_bytes())
        if candidate["base_word_freeze_sha256"] != sha256(WORD_FREEZE.read_bytes()).hexdigest():
            raise ValueError("The streamed softmax uses a different base word freeze")
        freeze.update(candidate)
    if blocked_svd_freeze is not None:
        blocked = json.loads(blocked_svd_freeze.read_bytes())
        if (streamed_softmax_freeze is None or blocked["blocked_projection_parent"] != "260k"
                or blocked["base_streamed_freeze_sha256"] != sha256(streamed_softmax_freeze.read_bytes()).hexdigest()):
            raise ValueError("The blocked projection uses a different streamed candidate freeze")
        freeze.update(blocked)
    if decisive_freeze is not None:
        decisive = json.loads(decisive_freeze.read_bytes())
        if (blocked_svd_freeze is None or not 0 <= decisive["decisive_sparse_weight"] <= 1
                or decisive["base_blocked_svd_freeze_sha256"] != sha256(blocked_svd_freeze.read_bytes()).hexdigest()):
            raise ValueError("The decisive calibration uses a different blocked-SVD freeze")
        freeze.update(decisive)
    sources = {path: (ROOT / path).read_text(encoding="utf-8") for path in paths}
    notebook = build_notebook()
    overview = notebook["cells"][0]
    overview["source"] = [
        "# LMSYS cross-data E1 probability blend\n\n",
        "Attach the competition inputs and both audited Arena training CSVs. ",
        "The 165k and 260k parents share the official character vocabulary and fit separate TF-IDF/SVD projections. ",
        "Each model trains and predicts in both answer orders. The submission averages their aligned probabilities. ",
        "The notebook runs offline and uses disk-backed character counts.\n",
    ]
    if decisive_freeze is not None:
        overview["source"].append("Keep the fixed 45/45/10 tie probabilities and mix conditional A/B probabilities with the frozen sparse weight.\n")
    elif streamed_softmax_freeze is not None:
        overview["source"].append("Blend 90% of the two-model average with 10% from the streamed three-class softmax.\n")
    elif sparse_words:
        overview["source"].append("Blend 90% of the two-model average with 10% from the sparse character and word classifier.\n")
    elif sparse_character:
        overview["source"].append("Blend 90% of the two-model average with 10% from the sparse character classifier.\n")
    if blocked_svd_freeze is not None:
        overview["source"].append("The 260k SVD reads the staged training matrix in row blocks.\n")
    notebook["cells"] = [overview, _code_cell(f"FREEZE = {freeze!r}\n\nSOURCES = {sources!r}\n", "pipeline"),
                         _code_cell(RUN, "run")]
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-bundle", type=Path)
    parser.add_argument("--blocked-svd-freeze", type=Path)
    parser.add_argument("--decisive-freeze", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--sparse-character", action="store_true")
    variant.add_argument("--sparse-words", action="store_true")
    variant.add_argument("--streamed-softmax-freeze", type=Path)
    args = parser.parse_args()
    notebook = build_blend_notebook(sparse_character=args.sparse_character, sparse_words=args.sparse_words,
                                    streamed_softmax_freeze=args.streamed_softmax_freeze,
                                    blocked_svd_freeze=args.blocked_svd_freeze,
                                    decisive_freeze=args.decisive_freeze)
    if args.decisive_freeze:
        target = DECISIVE_NOTEBOOK
    elif args.blocked_svd_freeze:
        target = BLOCKED_SVD_NOTEBOOK
    elif args.streamed_softmax_freeze:
        target = STREAMED_SOFTMAX_NOTEBOOK
    elif args.sparse_words:
        target = WORD_NOTEBOOK
    else:
        target = SPARSE_NOTEBOOK if args.sparse_character else NOTEBOOK
    target.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    if args.validation_bundle:
        with ZipFile(args.validation_bundle, "x", ZIP_DEFLATED) as bundle:
            bundle.write(VALIDATOR, VALIDATOR.name)
            if args.sparse_character or args.sparse_words or args.streamed_softmax_freeze:
                namespace = {}
                exec("".join(notebook["cells"][1]["source"]), namespace)
                bundle.writestr(FREEZE.name, json.dumps(namespace["FREEZE"]))
            else:
                bundle.write(FREEZE, FREEZE.name)
            bundle.write(target, NOTEBOOK.name)


if __name__ == "__main__":
    main()
