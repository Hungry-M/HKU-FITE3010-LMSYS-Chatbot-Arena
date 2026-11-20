"""Generate the offline, full-data E1 character notebook with frozen source weights."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from textwrap import indent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lan_runner.run_tfidf_char_ablation import CHAR_OPTIONS
from scripts import compare_e1_char_svd as experiment
from scripts.build_e1_char_svd_notebook import INPUT_SOURCE, LOAD_SOURCE, PREDICT_SOURCE, counter_source
from scripts.build_kaggle_notebook import M4_CONFIG_PATH, _code_cell, build_notebook
from scripts.prepare_arena_releases import KAGGLE_TRAIN_SHA256
from scripts.prepare_e1_char_svd_submission import EXTENSION_SHA256

FREEZE_PATH = ROOT / "configs/ml_v1_e1_char_weighted.json"
NOTEBOOK_PATH = ROOT / "notebooks/submit_e1_arena140k_char_svd_weighted.ipynb"
TRAINING_SOURCES = (
    "src/arena/__init__.py", "src/arena/data.py", "src/arena/development.py", "src/arena/field_tfidf.py",
    "src/arena/parallel_text_features.py", "src/arena/splits.py", "src/arena/text_features.py",
    "scripts/arena_char_workers.py", "scripts/compare_e1_char_svd.py", "scripts/prepare_arena_releases.py",
    "scripts/prepare_e1_char_svd_submission.py", "lan_runner/lan_ml_api.py", "lan_runner/run_tfidf_char_ablation.py",
)

PREPARE_SOURCE = '''import json
import subprocess
import sys
from tempfile import TemporaryDirectory

configured_extension = os.environ.get("LMSYS_EXTENSION_CSV")
if configured_extension:
    extension = Path(configured_extension)
else:
    matches = list(Path("/kaggle/input").glob("**/train-extension.csv"))
    if len(matches) != 1:
        raise FileNotFoundError("Attach exactly one audited Arena 140k train-extension.csv")
    extension = matches[0]

working = Path(os.environ.get("LMSYS_WORKING_DIR", "/kaggle/working"))
working.mkdir(parents=True, exist_ok=True)
scratch = Path(os.environ.get("LMSYS_SCRATCH_DIR", str(working)))
workers = min(FREEZE["feature_workers"], os.cpu_count() or 1)
with TemporaryDirectory(prefix="e1-weighted-", dir=scratch) as directory:
    root = Path(directory)
    for name, source in TRAINING_SOURCES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    attachment = root / "training-features.npz"
    prepared = json.loads(subprocess.check_output([
        sys.executable, "-I", "-B", str(root / "scripts/prepare_e1_char_svd_submission.py"),
        "--train-csv", str(data_dir / "train.csv"), "--extension-csv", str(extension),
        "--official-vocabulary", "--output", str(attachment), "--workers", str(workers),
        "--scratch-dir", str(root),
    ], text=True, encoding="utf-8"))
    training = FREEZE["training"]
    if (prepared["train_sha256"] != training["official_sha256"]
            or prepared["extension_sha256"] != training["external_sha256"]
            or prepared["training_rows"] != training["official_rows"] + training["external_rows"]
            or prepared["feature_count"] != FREEZE["feature_count"]
            or prepared["vocabulary_size"] != FREEZE["character"]["vocabulary_size"]):
        raise ValueError("Training features differ from the frozen inputs")
    ATTACHMENT_SHA256 = prepared["sha256"]
'''

FIT_WEIGHTED_SOURCE = '''source_weight = FREEZE["source_weight"]
weights = np.repeat([source_weight["official"], source_weight["external"]],
                    [training["official_rows"], training["external_rows"]])
weights *= source_weight["normalize_mean"] / weights.mean()
model = make_model()
model.fit(pd.DataFrame(features, columns=names), labels, sample_weight=weights)
'''


def build_weighted_notebook() -> dict:
    freeze = json.loads(FREEZE_PATH.read_bytes())
    character = freeze["character"]
    if (sha256(M4_CONFIG_PATH.read_bytes()).hexdigest() != freeze["base_config_sha256"]
            or freeze["training"]["official_sha256"] != KAGGLE_TRAIN_SHA256
            or freeze["training"]["external_sha256"] != EXTENSION_SHA256
            or character != {"vocabulary_source": "official_training", "vocabulary_sample_rows": experiment.VOCAB_ROWS,
                             "vocabulary_size": CHAR_OPTIONS["max_features"], "ngram_range": list(CHAR_OPTIONS["ngram_range"]),
                             "svd_components_per_field": experiment.COMPONENTS, "seed": experiment.SEED}):
        raise ValueError("Current feature or model source differs from the weighted freeze")
    notebook = build_notebook()
    notebook["cells"][0]["source"] = [
        "# LMSYS E1 with character SVD and Arena source weights\n\n",
        "Run offline with the competition inputs and the audited Arena 140k training CSV. ",
        "The vocabulary uses a fixed official training sample. IDF, SVD and LightGBM are fitted ",
        "on all 165,058 training rows, with a relative weight of 0.5 for each external row in LightGBM. ",
        "Temporary numeric features are cleaned after preparation. Scoring predicts every supplied test row.\n",
    ]
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in TRAINING_SOURCES}
    notebook["cells"].insert(-1, _code_cell(f"FREEZE = {freeze!r}\n\nTRAINING_SOURCES = {sources!r}\n", "weighted-config"))
    notebook["cells"].insert(-1, _code_cell(counter_source(), "character"))
    body = INPUT_SOURCE + "\n" + PREPARE_SOURCE + indent(LOAD_SOURCE, "    ") + "\n"
    notebook["cells"][-1] = _code_cell(body + FIT_WEIGHTED_SOURCE + PREDICT_SOURCE, "run")
    return notebook


if __name__ == "__main__":
    NOTEBOOK_PATH.write_bytes((json.dumps(build_weighted_notebook(), ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
