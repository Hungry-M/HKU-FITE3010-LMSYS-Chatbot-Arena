"""Reconstruct the reviewed router annotations from the official competition CSV."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena.qwen_prompt_experiment import verified_f0
from arena.qwen_prompt_router import ANNOTATION_COLUMNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--topics", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fit, _ = verified_f0(args.train, ROOT / "configs/ml_v1.json")
    topics = pd.read_csv(args.topics, keep_default_na=False)
    expected_columns = [name for name in ANNOTATION_COLUMNS if name != "prompt"]
    if topics.columns.tolist() != expected_columns or not topics["id"].is_unique:
        raise ValueError("Expected unique IDs with the archived partition and topic columns")
    prompts = fit.set_index("id", verify_integrity=True)["prompt"]
    topics["prompt"] = prompts.loc[topics["id"]].to_numpy()

    # Match the original reviewed CSV's quoting, BOM and CRLF line endings.
    content = io.StringIO(newline="")
    writer = csv.writer(content, lineterminator="\r\n")
    writer.writerow(ANNOTATION_COLUMNS)
    writer.writerows(topics.loc[:, list(ANNOTATION_COLUMNS)].itertuples(index=False, name=None))
    encoded = content.getvalue().encode("utf-8-sig")
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if hashlib.sha256(encoded).hexdigest() != lock["annotations_sha256"]:
        raise ValueError("The restored router annotations do not match the frozen experiment")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    print(args.output)


if __name__ == "__main__":
    main()
