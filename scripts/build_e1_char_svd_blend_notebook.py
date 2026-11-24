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


def build_blend_notebook(*, sparse_character=False, sparse_words=False):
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
    if sparse_words:
        overview["source"].append("Blend 90% of the two-model average with 10% from the sparse character and word classifier.\n")
    elif sparse_character:
        overview["source"].append("Blend 90% of the two-model average with 10% from the sparse character classifier.\n")
    notebook["cells"] = [overview, _code_cell(f"FREEZE = {freeze!r}\n\nSOURCES = {sources!r}\n", "pipeline"),
                         _code_cell(RUN, "run")]
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-bundle", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--sparse-character", action="store_true")
    variant.add_argument("--sparse-words", action="store_true")
    args = parser.parse_args()
    notebook = build_blend_notebook(sparse_character=args.sparse_character, sparse_words=args.sparse_words)
    target = WORD_NOTEBOOK if args.sparse_words else SPARSE_NOTEBOOK if args.sparse_character else NOTEBOOK
    target.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    if args.validation_bundle:
        with ZipFile(args.validation_bundle, "x", ZIP_DEFLATED) as bundle:
            bundle.write(VALIDATOR, VALIDATOR.name)
            if args.sparse_character or args.sparse_words:
                namespace = {}
                exec("".join(notebook["cells"][1]["source"]), namespace)
                bundle.writestr(FREEZE.name, json.dumps(namespace["FREEZE"]))
            else:
                bundle.write(FREEZE, FREEZE.name)
            bundle.write(target, NOTEBOOK.name)


if __name__ == "__main__":
    main()
