import json
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from arena.llm_f0 import PreferenceEncoder
from arena.qwen_cross_eval import collect, execute_segment, freeze_confirmation, open_shard, run_pairs, summarize_screen
from arena.qwen_strategy import save_strategy, screen_decision, strategy_records


class Tokenizer:
    bos_token_id = None

    def encode(self, text, *, add_special_tokens):
        return list(text.encode())


def test_dual_shard_resume_keeps_raw_orders_and_one_shared_dialogue(tmp_path):
    frame = pd.DataFrame([dict(id=i, prompt=json.dumps([str(i)]), response_a='["left"]',
                               response_b='["right"]', label=i%3) for i in range(8)])
    arms = ["original", "code"]
    encoder = PreferenceEncoder(Tokenizer(), None, 1536, rubrics=("", "Check code."))
    encoder.arm_text = dict(zip(arms, encoder.rubrics))
    manifest = {"stage":"smoke","arms":arms}
    def predict(pair):
        return [[.7,.2,.1] if b"left" in bytes(t).split(b"Response B:")[0] else [.3,.5,.2] for t in pair]

    for shard in (0, 1):
        part = frame.iloc[shard::2]
        path = tmp_path/f"smoke-{shard}.sqlite3"
        spec = {**manifest,"shard":shard,"ids":part.id.tolist()}
        with closing(open_shard(path,spec,False)) as db:
            assert run_pairs(db,part,arms,encoder,predict,3) == 3
        assert collect(tmp_path,"smoke",manifest,frame,arms) is None
        with closing(open_shard(path,spec,True)) as db:
            assert run_pairs(db,part,arms,encoder,predict,30) == 5
            assert run_pairs(db,part,arms,encoder,predict,30) == 0
            assert db.execute("SELECT count(DISTINCT turns_json) FROM pairs").fetchone()[0]==4
        with pytest.raises(ValueError,match="manifest mismatch"):
            open_shard(path,{**spec,"changed":True},True)
    cube, _, _ = collect(tmp_path,"smoke",manifest,frame,arms)
    np.testing.assert_allclose(cube,np.broadcast_to([.6,.25,.15],cube.shape))


def test_replay_preserves_marginals_and_finds_fixed_winner():
    arms = ["original","code","math"]
    y = np.zeros(20,dtype=int)
    frame = pd.DataFrame({"label":y})
    topics = pd.DataFrame({"topic":["code","math"]*10,"auto_topic":["general"]*20})
    cube = np.tile([[.3,.3,.4],[.5,.3,.2],[.8,.1,.1]],(20,1,1))
    report = summarize_screen(frame,topics,arms,cube,42)
    assert report["crossfit_winners"]==["math","math"]
    assert report["selected_fixed"]=="math"
    assert report["strategies"]["automatic"]["delta_vs_fixed"]==0
    assert abs(report["strategies"]["blind"]["log_loss"]-report["strategies"]["blind_shuffled"]["log_loss"])<1e-12
    assert screen_decision(report)[0] == "run_reread_pilot"


def test_recovers_sqlite_progress_after_commit_before_strategy_log(tmp_path):
    frame = pd.DataFrame([dict(id=i, prompt='["Question"]', response_a='["A"]', response_b='["B"]')
                          for i in range(4)])
    arms = ["original"]
    manifest = {"stage": "screen", "arms": arms}
    encoder = PreferenceEncoder(Tokenizer(), None, 1536, rubrics=("",))
    encoder.arm_text = {"original": ""}
    before_crash = [{"gpu": shard, "committed": 0, "expected": 2, "inference_seconds": 0.0}
                    for shard in range(2)]
    save_strategy(tmp_path, stage="screen", protocol="pilot", event="segment", progress=before_crash,
                  evidence={}, decision="continue", reason="test", next_action="resume")
    for shard in range(2):
        subset = frame.iloc[shard::2]
        spec = {**manifest, "shard": shard, "ids": subset.id.tolist()}
        with closing(open_shard(tmp_path / f"screen-{shard}.sqlite3", spec, False)) as db:
            run_pairs(db, subset, arms, encoder, lambda batch: np.tile([.5, .3, .2], (len(batch), 1)), 2)

    args = SimpleNamespace(output=tmp_path, stage="screen", max_items=512)
    for _ in range(2):
        progress, evidence = execute_segment(args, "pilot", manifest, frame, arms, [])
        assert [gpu["committed"] for gpu in progress] == [2, 2]
        assert evidence["remaining_pairs"] == 0
    records = strategy_records(tmp_path)
    assert [entry["event"] for entry in records] == ["segment", "recovered"]
    assert records[-1]["progress"] == progress
    assert records[-1]["evidence"]["previously_recorded"] == before_crash


def test_confirmation_reuses_frozen_rubric_ids_and_rule(tmp_path):
    validation = pd.DataFrame({"id": range(1060), "prompt": [f'["Prompt {i}"]' for i in range(1060)]})
    listed = validation.iloc[:1024]
    history = tmp_path / "history.csv"
    listed[["id"]].to_csv(history, index=False)
    dev = validation.iloc[1024:1026].assign(group=["prompt 1024", "prompt 1025"])
    splits = {"smoke": dev.iloc[:1], "screen": dev.iloc[1:], "confirm": validation.iloc[1026:1032]}
    arms = ["original", "code", "math"]
    lock, frame = freeze_confirmation(tmp_path, "pilot", {"selected_fixed": "code"},
                                      validation, splits, arms, history, 42)
    assert lock["candidate"] == "code"
    assert lock["rule"]["bootstrap_resamples"] == 10_000
    assert lock["rule"]["upper_bound_must_be_below"] == 0.0
    assert len(frame) == 6 and not (set(frame.id) & set(range(1026)))
    assert strategy_records(tmp_path)[0]["evidence"] == lock

    # Simulate a fresh mount containing the strategy journal but no lock or history input.
    (tmp_path / "confirm-lock.json").unlink()
    resumed, resumed_frame = freeze_confirmation(tmp_path, "pilot", {"selected_fixed": "math"},
                                                 validation, splits, arms, None, 17)
    assert resumed == lock
    assert resumed_frame.id.tolist() == frame.id.tolist()
    assert len(strategy_records(tmp_path)) == 1
    with pytest.raises(ValueError, match="does not match this protocol"):
        freeze_confirmation(tmp_path, "changed", {"selected_fixed": "math"},
                            validation, splits, arms, None, 17)
