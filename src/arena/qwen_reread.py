"""Prepare equal-token second looks at omitted answer material on development groups."""

from __future__ import annotations

import argparse
from contextlib import closing
import gzip
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from arena.llm_f0 import _render, _turns
from arena.llm_f0 import PreferenceEncoder
from arena.metrics import bootstrap_mean_ci, per_sample_log_loss
from arena.qwen_cross_eval import collect, open_shard, record_recovered_progress, shard_progress, write_pairs
from arena.qwen_prompt_experiment import ROOT, SWAP, cohorts, fingerprint, verified_f0, write_json
from arena.qwen_prompt_router import grouped_order
from arena.qwen_r_model import MODEL_REVISION, SNAPSHOT_SHA256, load_qwen_r, sha256, verify_adapter, verify_snapshot
from arena.qwen_strategy import save_strategy

GAP = "\n[…]\n"


def middle_window(tokenizer, encoder, row, rubric=""):
    """Return original and edited AB/BA IDs, replacing identical source evidence in each order."""
    kept, cut = encoder.retain_turns(row.prompt, row.response_a, row.response_b)
    if not cut or len(kept) != 1:
        return None
    source = list(zip_longest(_turns(row.prompt), _turns(row.response_a), _turns(row.response_b), fillvalue=""))[-1]
    q, a, b = kept[0]
    if source[0] != q:
        return None
    originals, offsets = [], []
    for swap in (False, True):
        rendered = _render(kept, swap=swap, rubric=rubric)
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(encoded["input_ids"])
        spans = list(encoded["offset_mapping"])
        if tokenizer.bos_token_id is not None:
            ids.insert(0, tokenizer.bos_token_id)
            spans.insert(0, (0, 0))
        if ids != encoder.tokenize(kept, swap=swap, rubric=rubric):
            raise ValueError("Offset tokenizer disagrees with the frozen first pass")
        originals.append(ids)
        # Start offsets use the fixed template and question, even for answers containing headings.
        head = _render([(q, "", "")], rubric=rubric)
        first = len(head) - len("\nResponse B:\n\n\nPreference:")
        second = first + len(b if swap else a) + len("\nResponse B:\n")
        offsets.append((spans, [second, first] if swap else [first, second]))
    changed = [tokens.copy() for tokens in originals]
    edits = []
    for side, text in enumerate((a, b)):
        full = source[side+1]
        if text == full or text.count(GAP) != 1:
            continue
        prefix, suffix = text.split(GAP)
        if not full.startswith(prefix) or not full.endswith(suffix):
            continue
        gap_start, gap_end = len(prefix), len(full)-len(suffix)
        if gap_end <= gap_start:
            continue
        omitted = tokenizer(full[gap_start:gap_end], add_special_tokens=False, return_offsets_mapping=True)
        # The same fragment of the retained prefix must match byte-for-byte under AB and BA.
        positions = []
        for spans, starts in offsets:
            start = starts[side]
            positions.append([(i, x-start, y-start) for i,(x,y) in enumerate(spans)
                              if start < x < y < start + len(prefix)])
        if [p[1:] for p in positions[0]] != [p[1:] for p in positions[1]]:
            continue
        count = min(64, len(omitted["input_ids"])-2, len(positions[0]))
        if count < 8:
            continue
        middle = (len(omitted["input_ids"])-count)//2
        snippet = omitted["input_ids"][middle:middle+count]
        spans = omitted["offset_mapping"][middle:middle+count]
        windows = []
        for order in range(2):
            block = positions[order][-count:]
            first, last = block[0][0], block[-1][0]+1
            if last-first != count:
                break
            windows.append((first,last))
        if len(windows) != 2:
            continue
        for order,(first,last) in enumerate(windows):
            changed[order][first:last] = snippet
        edits.append({"side": "AB"[side], "tokens":count, "source_chars":[gap_start+spans[0][0],gap_start+spans[-1][1]],
                      "replacement_ids":list(snippet), "input_positions":windows})
    if not edits or any(len(x)!=len(y) for x,y in zip(originals,changed)):
        return None
    return originals, changed, {"turns":kept, "edits":edits}


class FastTokenizer:
    """Use the pinned tokenizer.json on a CPU without importing a model runtime."""
    def __init__(self, directory):
        from tokenizers import Tokenizer
        for name in ("tokenizer.json","tokenizer_config.json"):
            if sha256(directory/name) != SNAPSHOT_SHA256[name]:
                raise ValueError("Unexpected tokenizer file")
        self.tokenizer = Tokenizer.from_file(str(directory/"tokenizer.json"))
        if json.loads((directory/"tokenizer_config.json").read_text(encoding="utf8")).get("bos_token") is not None:
            raise ValueError("Expected the frozen tokenizer without an added BOS")
        self.bos_token_id = None

    def encode(self, text, *, add_special_tokens=False):
        return self.tokenizer.encode(text,add_special_tokens=add_special_tokens).ids

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=True):
        entry = self.tokenizer.encode(text,add_special_tokens=add_special_tokens)
        return {"input_ids":entry.ids,"offset_mapping":entry.offsets}


def prepare(args):
    design = json.loads((ROOT/"configs/qwen_r_prompt_routing.json").read_text())
    _, validation = verified_f0(args.train_csv,ROOT/"configs/ml_v1.json")
    seed = design["seed"]
    sets = cohorts(validation,seed,design["long_answer_chars"])
    reserved = set().union(*(set(f.id) for f in sets.values()))
    tokenizer = FastTokenizer(args.model_snapshot)
    encoder = PreferenceEncoder(tokenizer,None,design["max_tokens"],rubrics=design["rubrics"].values())
    # Reverse the seeded order so this separate pilot cannot consume confirmation backfill.
    pool = grouped_order(validation,seed).iloc[-4000:][::-1]
    rows = []
    for row in pool.itertuples():
        if row.id in reserved:
            continue
        window = middle_window(tokenizer,encoder,row)
        if window:
            original, changed, trace = window
            rows.append(dict(id=int(row.id),original=original,middle=changed,trace=trace,
                             label=int(row.label),turn_count=len(_turns(row.prompt))))
            if len(rows)==32:
                break
    if len(rows)!=32:
        raise ValueError("Too few eligible, disjoint, truncated groups")
    count = sum(middle_window(tokenizer,encoder,row) is not None for row in sets["screen"].itertuples())
    casefile = args.output/"reread-cases.json.gz"
    content = json.dumps(rows,ensure_ascii=False,separators=(",",":")).encode()
    casefile.write_bytes(gzip.compress(content,mtime=0))
    write_json(args.output/"reread-design.json",dict(rows=32,eligible_on_natural_screen=count,screen_size=192,
               sample_ids=[r["id"] for r in rows],case_sha256=sha256(casefile),revision=MODEL_REVISION))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","run"))
    parser.add_argument("--train-csv", type=Path)
    parser.add_argument("--model-snapshot",type=Path,required=True)
    parser.add_argument("--adapter-dir",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--worker",type=int,choices=(0,1),help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.action=="prepare":
        if args.train_csv is None:
            parser.error("--train-csv is required to select development groups")
        prepare(args)
        return
    if args.adapter_dir is None:
        parser.error("--adapter-dir is required for inference")
    import torch
    from importlib.metadata import version
    receipt=json.loads((args.output/"reread-design.json").read_text())
    casefile=args.output/"reread-cases.json.gz"
    if sha256(casefile)!=receipt["case_sha256"]:
        raise ValueError("Reread case digest mismatch")
    cases=json.loads(gzip.decompress(casefile.read_bytes()))
    arms=["original","middle"]
    manifest=dict(case_hash=receipt["case_sha256"],adapter=verify_adapter(args.adapter_dir),base=SNAPSHOT_SHA256,
                  runner=sha256(Path(__file__)),model=sha256(Path(__file__).with_name("qwen_r_model.py")),
                  runtime={p:version(p) for p in ("torch","peft","transformers","bitsandbytes","accelerate")},
                  gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda)
    if args.worker is not None:
        shard=args.worker
        subset=cases[shard::2]
        with closing(open_shard(args.output/f"reread-{shard}.sqlite3",
                                {**manifest,"shard":shard,"ids":[c["id"] for c in subset]},args.resume)) as db:
            done=set(db.execute("SELECT id,arm FROM pairs"))
            jobs=[(c,a) for c in subset for a in arms if (c["id"],a) not in done]
            if not jobs:
                return
            _,predict=load_qwen_r(args.adapter_dir,args.model_snapshot)
            pending=[]
            for c,arm in jobs:
                start=time.perf_counter()
                raw=np.asarray(predict(c[arm]),dtype=float)
                elapsed=time.perf_counter()-start
                per_sample_log_loss(np.array([0,0]),raw)
                avg=(raw[0]+raw[1,SWAP])/2
                pending.append((c["id"],arm,json.dumps(raw[0].tolist()),json.dumps(raw[1].tolist()),
                                json.dumps(avg.tolist()),len(c[arm][0]),len(c[arm][1]),elapsed,
                                1,c["turn_count"],json.dumps(c["trace"],ensure_ascii=False)))
                if len(pending)==32:
                    write_pairs(db,pending)
                    pending.clear()
            write_pairs(db,pending)
        return
    verify_snapshot(args.model_snapshot)
    if torch.cuda.device_count()!=2:
        raise RuntimeError("Expected two CUDA devices")
    frame = pd.DataFrame([{"id": c["id"], "label": c["label"]} for c in cases])
    protocol = fingerprint(manifest)
    before = shard_progress(args.output, "reread", manifest, frame, arms)
    record_recovered_progress(args.output, "reread", protocol, before)
    visible=os.environ.get("CUDA_VISIBLE_DEVICES","0,1").split(",")
    cli=sys.argv[1:] if argv is None else argv
    start = time.perf_counter()
    children = []
    try:
        for shard in range(2):
            if before[shard]["committed"] < before[shard]["expected"]:
                children.append(subprocess.Popen([sys.executable, "-m", "arena.qwen_reread", *cli, "--worker", str(shard)],
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": visible[shard]}))
        exit_codes = [child.wait() for child in children]
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait()
    progress = shard_progress(args.output, "reread", manifest, frame, arms)
    if any(exit_codes):
        save_strategy(args.output, stage="reread", protocol=protocol, event="worker_failed", progress=progress,
                      evidence={"worker_exit_codes": exit_codes}, decision="pause_for_diagnosis",
                      reason="A reread worker failed.", next_action="Inspect its error and resume committed pairs.")
        raise RuntimeError("A reread worker failed; resume from the committed pairs")
    cube,seconds,_=collect(args.output,"reread",manifest,frame,arms)
    y=frame.label.to_numpy()
    delta=per_sample_log_loss(y,cube[:,1])-per_sample_log_loss(y,cube[:,0])
    lo,hi,mean=bootstrap_mean_ci(delta,n_boot=10000,seed=42)
    share=receipt["eligible_on_natural_screen"]/receipt["screen_size"]
    report = {"rows": len(y), "delta": mean, "ci95": [lo, hi], "eligible_share": share,
              "eligible_count": receipt["eligible_on_natural_screen"], "screen_count": receipt["screen_size"],
              "projected_population_delta": mean * share, "gpu_seconds": seconds,
              "wall_seconds": time.perf_counter() - start}
    if hi < 0:
        decision = "validate_fixed_reread"
        reason = "The eligible development slice improved. Check coverage and cost before testing a controller."
        next_action = "Validate the fixed reread rule on fresh development groups."
    else:
        decision = "retain_first_pass"
        reason = "The pilot did not establish a loss reduction on eligible questions."
        next_action = "Report the pilot interval and coverage."
    checkpoint = save_strategy(args.output, stage="reread", protocol=protocol, event="complete", progress=progress,
                               evidence=report, decision=decision, reason=reason, next_action=next_action)
    write_json(args.output/"reread-results.json", checkpoint["evidence"])


if __name__=="__main__":
    main()
