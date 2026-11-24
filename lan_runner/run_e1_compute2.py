"""Reproduce the weighted, augmented E1 model under Compute 2.0."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
sys.path[:0] = [str(ROOT), str(RUNTIME), str(RUNTIME / "src")]


def available_mib():
    if os.name != "nt":
        return None
    # MEMORYSTATUSEX contains two DWORDs followed by seven 64-bit fields.
    status = (ctypes.c_uint64 * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status[2] // (1024**2)


@contextmanager
def measure(stages, name):
    started = perf_counter()
    stop = Event()
    samples = []

    def sample():
        while not stop.is_set():
            value = available_mib()
            if value is not None:
                samples.append(value)
            stop.wait(0.5)

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    print(f"Starting {name}", flush=True)
    try:
        yield
    finally:
        stop.set()
        monitor.join()
        stages[name] = {"seconds": perf_counter() - started,
                        "minimum_system_available_mib": min(samples, default=None)}
        print(f"Finished {name} in {stages[name]['seconds']:.1f}s", flush=True)


def evaluate_compute2_split(frame, fit, validation, groups, _expected_e1, scratch, *, seed, workers,
                            bootstrap_seed=None, model_threads, reference, contrast="candidate_minus_165k",
                            outside_reference=None, blend=False, downweighted_reference=None, compare_seeds=False,
                            fit_tie_policy=False, tie_policy=None, equal_reference=None, low_memory_projection=False,
                            sparse_character=False, tie_anchor=False, persistent_workers=False,
                            catboost_reference=None, literal_reference=None, compare_words=False, word_reference=None):
    import numpy as np
    import pandas as pd

    from arena.data import PROMPT_COLUMNS, labels_from_one_hot
    from arena.metrics import multiclass_accuracy, per_sample_log_loss
    from scripts.arena_char_workers import extract_independent
    from scripts.compare_e1_char_svd import COMPONENTS, fit_vocabulary, project_fields
    from scripts.compare_e1_char_svd_swap import augment_answer_orders, predict_swap_average
    from scripts.compare_e1_char_svd_training_data import paired_delta
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    stages = {}
    official = fit["55k"]
    expansion = "candidate" in fit
    with measure(stages, "vocabulary"):
        vocabulary = fit_vocabulary(frame, official)
    extraction_options = {"persistent": True} if persistent_workers else {}
    if literal_reference is not None:
        extraction_options["prompt_literals"] = True
    with measure(stages, "character_counts"):
        features, counts, extraction = extract_independent(
            frame, vocabulary, scratch, workers, batch_rows=256, **extraction_options,
        )
    if literal_reference is not None:
        from scripts.prompt_literal_features import LITERAL_COLUMNS, LITERAL_KINDS

        literal_features = features.loc[:, list(LITERAL_COLUMNS)]
        features = features.drop(columns=list(LITERAL_COLUMNS))
    if low_memory_projection:
        from scripts import low_memory_e1_projection as low_memory

        counts = low_memory.store_count_fields(counts, scratch)
    labels = labels_from_one_hot(frame)
    if compare_words:
        from scripts.compare_e1_sparse_words import CharacterAndWordCounts, fit_word_counter, store_word_counts

        with measure(stages, "word_counts"):
            word_counter = fit_word_counter(frame, official, seed=seed)
            needed = np.union1d(fit["expanded"], validation)
            word_fields = store_word_counts(frame, needed, scratch, counter=word_counter)
            del word_counter
    if expansion:
        # This comparison owns its frame. Free the text before the larger sparse projections.
        frame.drop(columns=list(PROMPT_COLUMNS), inplace=True)
    validation_y = labels[validation]
    columns = [*features.columns, *(f"char_svd_{i}" for i in range(3 * COMPONENTS))]
    lengths = (features["a_chars"] + features["b_chars"]).to_numpy()
    threshold = int(np.quantile(lengths[official], 0.90, method="higher"))
    subsets = {"a_win": validation_y == 0, "b_win": validation_y == 1, "tie": validation_y == 2,
               "long_answer": lengths[validation] >= threshold}
    if literal_reference is not None:
        for kind in LITERAL_KINDS:
            subsets[f"literal_{kind}"] = literal_features[f"prompt_literal_{kind}_count"].to_numpy()[validation] > 0
        subsets["literal_any"] = np.logical_or.reduce([subsets[f"literal_{kind}"] for kind in LITERAL_KINDS])

    def score(probabilities):
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0):
            raise ValueError("Invalid class probabilities")
        loss = per_sample_log_loss(validation_y, probabilities)
        return {"log_loss": float(loss.mean()), "accuracy": multiclass_accuracy(validation_y, probabilities),
                "reference_difference": None if reference is None else float(loss.mean() - reference),
                "mean_predicted_tie": float(probabilities[:, 2].mean()),
                "subsets": {key: {"rows": int(mask.sum()), "log_loss": float(loss[mask].mean()) if mask.any() else None}
                            for key, mask in subsets.items()}}, loss

    variants, losses = {}, {}
    parent_predictions = {}
    reweight = blend or outside_reference is not None
    downweighted = "candidate_100k_0p25"
    second_seed = "expanded_seed43"
    names = ("expanded", "candidate") if expansion else ("expanded",)
    for name in names:
        rows = fit[name]
        nnz = sum(int(np.sum(field.indptr[rows + 1] - field.indptr[rows], dtype=np.int64)) for field in counts)
        required = 8 * nnz + 384 * 1024**2
        if shutil.disk_usage(scratch).free < required:
            raise OSError(f"Insufficient temporary disk space for projection: {required} bytes required")
        with measure(stages, f"{name}_svd_projection"):
            if low_memory_projection:
                train_char, validation_char = low_memory.project_fields(
                    counts, rows, validation, scratch,
                    stage=lambda step: measure(stages, f"{name}_svd_{step}"),
                )
            else:
                train_char, validation_char = project_fields(counts, rows, validation, scratch)
        official_mask = np.isin(rows, official)
        weights = np.where(official_mask, 1.0, 0.5)
        weights /= weights.mean()
        with measure(stages, f"{name}_swap_training_design"):
            design, fit_y, fit_weights = augment_answer_orders(
                features.iloc[rows], np.hsplit(train_char, 3), labels[rows], weights, columns,
            )
        if literal_reference is None or name != "expanded":
            del train_char
        fits = [(name if expansion else f"threads_{threads}", threads, fit_weights, weights, seed)
                for threads in model_threads]
        if compare_seeds and name == "expanded":
            fits.append((second_seed, model_threads[0], fit_weights, weights, 43))
        if reweight and name == "candidate":
            boundary = len(fit["expanded"])
            if len(rows) <= boundary or not np.array_equal(rows[:boundary], fit["expanded"]):
                raise ValueError("Expected the staged 100k increment after the baseline training rows")
            lighter = np.where(official_mask, 1.0, 0.5)
            lighter[boundary:] = 0.25
            lighter /= lighter.mean()
            alternative = (downweighted, model_threads[0], np.tile(lighter * 0.5, 2), lighter, seed)
            if blend:
                fits = [alternative]
            else:
                fits.append(alternative)
        for variant, threads, orientation_weights, battle_weights, model_seed in fits:
            with measure(stages, f"{variant}_lightgbm"):
                model = build_lgbm_classifier(trees=500, seed=model_seed).set_params(n_jobs=threads)
                model.fit(design, fit_y, sample_weight=orientation_weights)
            if model.booster_.params["num_threads"] != threads or not np.array_equal(model.classes_, [0, 1, 2]):
                raise ValueError("LightGBM did not use the requested thread count and class order")
            probabilities = predict_swap_average(model, features.iloc[validation], np.hsplit(validation_char, 3), columns)
            metrics, losses[variant] = score(probabilities)
            variants[variant] = {**metrics, "fit_rows": len(fit_y), "original_fit_rows": len(rows),
                                 "total_fit_weight": float(orientation_weights.sum()), "model_seed": model_seed}
            if blend:
                parent_predictions[variant] = probabilities
            if (expansion and variant == "expanded" and reference is not None
                    and abs(metrics["log_loss"] - reference) > 1e-6):
                raise ValueError("The matched control did not reproduce the audited Log Loss")
            if reweight and variant in ("candidate", downweighted):
                variants[variant]["source_weight_totals"] = {
                    "official": float(battle_weights[official_mask].sum()),
                    "arena140k": float(battle_weights[:boundary][~official_mask[:boundary]].sum()),
                    "arena100k": float(battle_weights[boundary:].sum()),
                }
                if variant == "candidate" and abs(metrics["log_loss"] - outside_reference) > 1e-6:
                    raise ValueError("The original 260k weight did not reproduce the audited Log Loss")
                if (variant == downweighted and downweighted_reference is not None
                        and abs(metrics["log_loss"] - downweighted_reference) > 1e-6):
                    raise ValueError("The lower-weight blend parent did not reproduce the audited Log Loss")
            del model
        if catboost_reference is not None and name == "expanded":
            from catboost import __version__ as catboost_version
            from scripts.compare_e1_catboost import build_catboost_classifier

            classifier = build_catboost_classifier(seed=seed, threads=model_threads[0])
            with measure(stages, "expanded_catboost"):
                classifier.fit(design, fit_y, sample_weight=fit_weights)
            if not np.array_equal(classifier.classes_, [0, 1, 2]):
                raise ValueError("CatBoost class order differs from the three-way blend")
            probabilities = predict_swap_average(
                classifier, features.iloc[validation], np.hsplit(validation_char, 3), columns,
            )
            metrics, losses["expanded_catboost"] = score(probabilities)
            variants["expanded_catboost"] = {
                **metrics, "fit_rows": len(fit_y), "original_fit_rows": len(rows),
                "total_fit_weight": float(fit_weights.sum()), "catboost_version": catboost_version,
                "estimator_params": classifier.get_params(),
            }
            parent_predictions["expanded_catboost"] = probabilities
            del classifier
        if literal_reference is not None and name == "expanded":
            del design
            matched = pd.concat([features, literal_features], axis=1)
            matched_columns = [*matched.columns, *columns[len(features.columns):]]
            with measure(stages, "expanded_prompt_literals_design"):
                design, fit_y, fit_weights = augment_answer_orders(
                    matched.iloc[rows], np.hsplit(train_char, 3), labels[rows], weights, matched_columns,
                )
            del train_char
            with measure(stages, "expanded_prompt_literals_lightgbm"):
                model = build_lgbm_classifier(trees=500, seed=seed).set_params(n_jobs=model_threads[0])
                model.fit(design, fit_y, sample_weight=fit_weights)
            if not np.array_equal(model.classes_, [0, 1, 2]):
                raise ValueError("The literal-feature model class order differs from the blend")
            probabilities = predict_swap_average(
                model, matched.iloc[validation], np.hsplit(validation_char, 3), matched_columns,
            )
            metrics, losses["expanded_prompt_literals"] = score(probabilities)
            variants["expanded_prompt_literals"] = {**metrics, "added_features": list(LITERAL_COLUMNS),
                                                    "fit_rows": len(fit_y), "total_fit_weight": float(fit_weights.sum())}
            parent_predictions["expanded_prompt_literals"] = probabilities
            del model, matched
        del design, fit_y, fit_weights, validation_char, fits, orientation_weights, battle_weights
    differences = {}
    if fit_tie_policy:
        from scripts.compare_e1_conditional_blend import fit_tie_mix

        policy = fit_tie_mix(parent_predictions["expanded"], parent_predictions[downweighted], validation_y, groups)
        return {"status": "complete", "tie_policy": policy, "stages": stages}, {}
    if blend:
        blends = {"blend_equal": downweighted}
        if compare_seeds:
            blends["blend_165k_seeds"] = second_seed
        for variant, other in blends.items():
            probabilities = 0.5 * (parent_predictions["expanded"] + parent_predictions[other])
            variants[variant], losses[variant] = score(probabilities)
            variants[variant]["parent_weights"] = {"expanded": 0.5, other: 0.5}
        differences["blend_minus_165k"] = losses["blend_equal"] - losses["expanded"]
        differences["blend_minus_260k_0p25"] = losses["blend_equal"] - losses[downweighted]
        differences["260k_0p25_minus_165k"] = losses[downweighted] - losses["expanded"]
        if equal_reference is not None and abs(variants["blend_equal"]["log_loss"] - equal_reference) > 1e-6:
            raise ValueError("The equal blend did not reproduce the audited Log Loss")
        if sparse_character:
            from scripts.compare_e1_sparse_character import anchor_tie_probability, fit_sparse_character, mix_sparse

            with measure(stages, "sparse_character"):
                sparse = fit_sparse_character(counts, fit, validation, labels, seed=seed)
            variants["sparse_character"], losses["sparse_character"] = score(sparse)
            equal = 0.5 * (parent_predictions["expanded"] + parent_predictions[downweighted])
            mixed = mix_sparse(equal, sparse)
            variants["blend_sparse_character"], losses["blend_sparse_character"] = score(mixed)
            differences["sparse_blend_minus_equal"] = losses["blend_sparse_character"] - losses["blend_equal"]
            if catboost_reference is not None:
                if abs(variants["blend_sparse_character"]["log_loss"] - catboost_reference) > 1e-6:
                    raise ValueError("The 45/45/10 control did not reproduce the audited Log Loss")
                replacement = 0.5 * (parent_predictions["expanded_catboost"] + parent_predictions[downweighted])
                variant = "blend_catboost_replacement"
                variants[variant], losses[variant] = score(mix_sparse(replacement, sparse))
                differences["catboost_blend_minus_control"] = losses[variant] - losses["blend_sparse_character"]
            if literal_reference is not None:
                if abs(variants["blend_sparse_character"]["log_loss"] - literal_reference) > 1e-6:
                    raise ValueError("The 45/45/10 control did not reproduce the audited Log Loss")
                replacement = 0.5 * (parent_predictions["expanded_prompt_literals"] + parent_predictions[downweighted])
                variant = "blend_prompt_literals"
                variants[variant], losses[variant] = score(mix_sparse(replacement, sparse))
                differences["literal_blend_minus_control"] = losses[variant] - losses["blend_sparse_character"]
            if compare_words:
                if word_reference is not None and abs(variants["blend_sparse_character"]["log_loss"] - word_reference) > 1e-6:
                    raise ValueError("The 45/45/10 control did not reproduce the audited Log Loss")
                with measure(stages, "sparse_character_and_words"):
                    combined = tuple(CharacterAndWordCounts(char, word) for char, word in zip(counts, word_fields, strict=True))
                    sparse_words = fit_sparse_character(combined, fit, validation, labels, seed=seed)
                variants["sparse_character_and_words"], losses["sparse_character_and_words"] = score(sparse_words)
                variants["sparse_character_and_words"]["word_vocabulary_size"] = word_fields[0].shape[1]
                variant = "blend_sparse_character_and_words"
                variants[variant], losses[variant] = score(mix_sparse(equal, sparse_words))
                differences["sparse_words_minus_control"] = losses[variant] - losses["blend_sparse_character"]
            if tie_anchor:
                anchored = anchor_tie_probability(equal, mixed)
                if not np.array_equal(anchored[:, 2], equal[:, 2]):
                    raise ValueError("The anchored probabilities changed the equal blend's tie predictions")
                variants["blend_sparse_tie_anchor"], losses["blend_sparse_tie_anchor"] = score(anchored)
                differences["tie_anchor_minus_sparse_blend"] = losses["blend_sparse_tie_anchor"] - losses["blend_sparse_character"]
                differences["tie_anchor_minus_equal"] = losses["blend_sparse_tie_anchor"] - losses["blend_equal"]
        if tie_policy is not None:
            from scripts.compare_e1_conditional_blend import mix_by_tie

            probabilities, weight = mix_by_tie(parent_predictions["expanded"], parent_predictions[downweighted],
                                               center=tie_policy["center"], slope=tie_policy["slope"])
            variant = "blend_conditional"
            variants[variant], losses[variant] = score(probabilities)
            variants[variant]["260k_weight"] = {"min": float(weight.min()), "mean": float(weight.mean()),
                                               "max": float(weight.max())}
            differences["conditional_minus_equal"] = losses[variant] - losses["blend_equal"]
        if compare_seeds:
            differences["seed_blend_minus_165k"] = losses["blend_165k_seeds"] - losses["expanded"]
            differences["seed_blend_minus_cross_data"] = losses["blend_165k_seeds"] - losses["blend_equal"]
    elif expansion:
        differences[contrast] = losses["candidate"] - losses["expanded"]
    if outside_reference is not None:
        differences["downweighted_minus_original"] = losses[downweighted] - losses["candidate"]
        differences["downweighted_minus_165k"] = losses[downweighted] - losses["expanded"]
    deltas = {name: paired_delta(values, groups, seed if bootstrap_seed is None else bootstrap_seed,
                                 keep_draws=bootstrap_seed is not None) for name, values in differences.items()}
    return {"status": "complete", "validation_rows": len(validation), "variants": variants,
            "vocabulary_size": len(vocabulary), "long_answer_threshold": threshold, "feature_count": len(columns),
            "official_fit_rows": len(official), "count_extraction": extraction, "stages": stages,
            "deltas": deltas, "reference_log_loss": reference,
            "observed_tie_rate": float((validation_y == 2).mean())}, differences


def read_increment(path, columns, expected_rows, *, window_only=False):
    import pandas as pd

    frame = pd.read_csv(path, usecols=[*columns, "timestamp_utc"])
    timestamps = pd.to_datetime(frame.pop("timestamp_utc"), utc=True, errors="raise", format="ISO8601")
    in_window = timestamps.between("2024-07-30", "2024-08-06", inclusive="left")
    if len(frame) != expected_rows or timestamps.isna().any() or not (in_window == window_only).all():
        raise ValueError("The increment differs from the signed number of rows or date window")
    return frame, timestamps


def evaluate_data_expansion(train, extension_path, increment, records, scratch, *, increment_rows, workers,
                            split_evaluator, window_increment=None, window_rows=0, calibrate=False):
    import numpy as np
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, prompt_groups
    from arena.development import make_development_split

    protocol = json.loads((RUNTIME / "configs/ml_v1.json").read_bytes())
    columns = (*PROMPT_COLUMNS, *LABEL_COLUMNS)
    official = pd.read_csv(train, usecols=columns)
    split = make_development_split(official, **{key: protocol[key] for key in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    development = official.loc[~split.holdout]
    del official
    dev_groups = split.groups[~split.holdout]
    held_out = set(split.groups[split.holdout])

    extension = pd.read_csv(extension_path, usecols=columns)
    extension_groups = prompt_groups(extension["prompt"])
    if len(extension) != records["extension_rows"] or set(extension_groups) & set(split.groups):
        raise ValueError("The 140k extension does not match the frozen development protocol")
    extra, timestamps = read_increment(increment, columns, increment_rows)
    if window_increment is not None:
        window, window_times = read_increment(window_increment, columns, window_rows, window_only=True)
        extra = pd.concat([extra, window], ignore_index=True)
        timestamps = pd.concat([timestamps, window_times], ignore_index=True)
        del window, window_times

    scope = records["split"]
    if scope == "time":
        assignment = np.load(records["partition"], allow_pickle=False)
        if assignment.shape != (len(extension),) or assignment.dtype != np.int8:
            raise ValueError("Unexpected time split assignment")
        early, late = assignment == 1, assignment == 2
        if ((early.sum(), late.sum(), (~early & ~late).sum()) != (87_621, 19_431, 529)
                or set(extension_groups[early]) & set(extension_groups[late])):
            raise ValueError("The frozen 140k time split did not reproduce")
        groups = extension_groups[late]
        excluded = held_out | set(groups)
        blocked = timestamps >= pd.Timestamp("2025-07-11", tz="UTC")
        validation = np.arange(len(development) + early.sum(), len(development) + early.sum() + late.sum())
        official_fit = np.arange(len(development))
        baseline = np.arange(len(development) + early.sum())
        extension = pd.concat([extension.loc[early], extension.loc[late]], ignore_index=True)
        fold = None
    else:
        fold = int(scope[1])
        ref = next(row for row in records["folds"] if row["fold"] == fold)
        valid = split.folds == fold
        if (int((~valid).sum()), int(valid.sum())) != (ref["kaggle_fit_rows"], ref["validation_rows"]):
            raise ValueError("The frozen development fold did not reproduce")
        groups = dev_groups[valid]
        excluded = held_out | set(groups)
        blocked = np.zeros(len(extra), dtype=bool)
        validation = np.flatnonzero(valid)
        official_fit = np.flatnonzero(~valid)
        baseline = np.concatenate([official_fit, np.arange(len(development), len(development) + len(extension))])
    overlap = np.fromiter((group in excluded for group in prompt_groups(extra["prompt"])),
                          dtype=bool, count=len(extra))
    expected_overlap = records.get("expected_increment_prompt_overlap")
    if expected_overlap is not None and int(overlap.sum()) != expected_overlap:
        raise ValueError("The increment's prompt exclusions differ from the published audit")
    eligible = ~(overlap | np.asarray(blocked))
    start = len(development) + len(extension)
    frame = pd.concat([development, extension, extra.loc[eligible]], ignore_index=True)
    del development, extension, extra
    outside_selected = int(eligible[:increment_rows].sum())
    if window_increment is not None:
        baseline = np.concatenate([baseline, np.arange(start, start + outside_selected)])
        start += outside_selected
    fit = {"55k": official_fit, "expanded": baseline,
           "candidate": np.concatenate([baseline, np.arange(start, len(frame))])}
    if calibrate:
        from scripts.compare_e1_conditional_blend import calibration_split

        frame, fit, validation, groups = calibration_split(frame, fit, validation, time_split=fold is None)
    result, _ = split_evaluator(frame, fit, validation, groups, {}, scratch, seed=protocol["seed"], workers=workers,
                               bootstrap_seed=None if calibrate or fold is None else protocol["seed"] + fold)
    return {"status": result["status"], "scope": scope, "extension_rows": records["extension_rows"],
            "extension_sha256": records["extension_sha256"], "increment_total_rows": increment_rows,
            "increment_selected_rows": outside_selected, "increment_prompt_overlap": int(overlap[:increment_rows].sum()),
            "window_total_rows": window_rows, "window_selected_rows": int(eligible[increment_rows:].sum()),
            "window_prompt_overlap": int(overlap[increment_rows:].sum()),
            "increment_outside_time_training": int(np.sum(blocked)), "comparison": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-threads", type=int, nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expand-outside-window", action="store_true")
    mode.add_argument("--add-window-votes", action="store_true")
    followup = parser.add_mutually_exclusive_group()
    followup.add_argument("--downweight-100k", action="store_true")
    followup.add_argument("--blend-165k-with-260k", action="store_true")
    followup.add_argument("--compare-165k-seeds", action="store_true")
    followup.add_argument("--compare-word2vec", action="store_true")
    followup.add_argument("--compare-conditional-blend", action="store_true")
    parser.add_argument("--low-memory-projection", action="store_true")
    parser.add_argument("--add-sparse-character", action="store_true")
    parser.add_argument("--compare-tie-anchor", action="store_true")
    replacement = parser.add_mutually_exclusive_group()
    replacement.add_argument("--replace-165k-with-catboost", action="store_true")
    replacement.add_argument("--compare-prompt-literals", action="store_true")
    replacement.add_argument("--compare-sparse-words", action="store_true")
    parser.add_argument("--persistent-character-workers", action="store_true")
    args = parser.parse_args()
    if args.compare_word2vec and (args.expand_outside_window or args.add_window_votes or len(args.model_threads) != 1):
        parser.error("Word2Vec ablation uses the 165k split and one LightGBM thread setting")
    budget = int(os.environ["FITE_THREADS"])
    workers = int(os.environ["FITE_WORKERS"])
    if any(not 1 <= threads <= budget for threads in args.model_threads) or workers > budget:
        raise ValueError("Requested threads exceed the Compute 2.0 budget")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")

    from lan_ml_api import DATA_SHA256, sha256
    from scripts.compare_e1_char_svd_training_data import evaluate

    train = Path(os.environ["FITE_TRAIN"])
    extension = Path(os.environ["FITE_TRAIN_EXTENSION"])
    records = json.loads((RUNTIME / "char_svd_references.json").read_bytes())
    records["partition"] = RUNTIME / "time-assignments.npy"
    expected = json.loads((RUNTIME / "compute2-references.json").read_bytes())
    outside_reference = None
    if args.downweight_100k:
        if not args.expand_outside_window or "expected_outside_log_loss" not in records:
            parser.error("100k reweighting requires an out-of-window comparison and its verified reference")
        outside_reference = records["expected_outside_log_loss"]
    blend = args.blend_165k_with_260k or args.compare_165k_seeds or args.compare_conditional_blend
    if blend and not args.expand_outside_window:
        parser.error("probability blending requires the out-of-window inputs")
    downweighted_reference = records.get("expected_downweighted_log_loss")
    equal_reference = records.get("expected_equal_blend_log_loss")
    if args.low_memory_projection and (not args.blend_165k_with_260k or equal_reference is None):
        parser.error("the projection benchmark requires the audited equal-blend control")
    if args.add_sparse_character and not args.low_memory_projection:
        parser.error("the sparse character comparison requires disk-backed count batches")
    if args.compare_tie_anchor and not args.add_sparse_character:
        parser.error("the tie anchor requires the 90/10 control")
    catboost_reference = records.get("expected_sparse_blend_log_loss") if args.replace_165k_with_catboost else None
    if args.replace_165k_with_catboost:
        if not args.add_sparse_character or catboost_reference is None:
            parser.error("CatBoost replacement requires the audited 45/45/10 control")
        sys.path.insert(0, str(RUNTIME / "catboost_vendor"))
    literal_reference = records.get("expected_sparse_blend_log_loss") if args.compare_prompt_literals else None
    if args.compare_prompt_literals and (not args.add_sparse_character or not args.persistent_character_workers
                                         or literal_reference is None):
        parser.error("the prompt literal comparison uses the persistent extractor and audited 45/45/10 control")
    word_reference = records.get("expected_sparse_blend_log_loss") if args.compare_sparse_words else None
    if args.compare_sparse_words and (not args.add_sparse_character
                                      or (records["split"] in ("f0", "time") and word_reference is None)):
        parser.error("sparse words require the 45/45/10 control; F0 and time also require its prior Windows result")
    if args.compare_conditional_blend and (equal_reference is None or downweighted_reference is None):
        parser.error("conditional blending requires the audited equal blend and lower-weight parent")
    if blend and records["split"] in ("f0", "time") and downweighted_reference is None:
        parser.error("the F0 and time blend require the audited lower-weight parent reference")
    if sha256(train) != DATA_SHA256 or sha256(extension) != records["extension_sha256"]:
        raise ValueError("Compute 2.0 input fingerprints differ from the audited baseline")
    scratch = max((extension.parent, Path(os.environ["FITE_WORK"])), key=lambda p: shutil.disk_usage(p).free)
    expansion = args.expand_outside_window or args.add_window_votes
    minimum = 10 if expansion else 6
    if shutil.disk_usage(scratch).free < minimum * 1024**3:
        raise OSError(f"At least {minimum} GiB of scratch space is required")
    started = perf_counter()
    contrast = "window_minus_outside" if args.add_window_votes else "candidate_minus_165k"
    evaluator = partial(evaluate_compute2_split, model_threads=args.model_threads,
                        reference=expected[records["split"]], contrast=contrast, outside_reference=outside_reference,
                        blend=blend, downweighted_reference=downweighted_reference, compare_seeds=args.compare_165k_seeds,
                        low_memory_projection=args.low_memory_projection,
                        equal_reference=equal_reference if args.low_memory_projection else None,
                        sparse_character=args.add_sparse_character, tie_anchor=args.compare_tie_anchor,
                        persistent_workers=args.persistent_character_workers, catboost_reference=catboost_reference,
                        literal_reference=literal_reference, compare_words=args.compare_sparse_words,
                        word_reference=word_reference)
    if args.compare_word2vec:
        sys.path.insert(0, str(RUNTIME / "word2vec_vendor"))
        from scripts.compare_e1_word2vec import evaluate_word2vec_split

        evaluator = partial(evaluate_word2vec_split, model_threads=args.model_threads[0],
                            reference=expected[records["split"]], measure=measure)
    with TemporaryDirectory(prefix="e1-compute2-", dir=scratch) as folder:
        if expansion:
            if len(args.model_threads) != 1:
                raise ValueError("Expansion uses one fixed LightGBM thread count")
            increment = Path(os.environ["FITE_DATASET"]) / "data-release-v1" / "arena100k-outside-window.csv"
            manifest = json.loads((RUNTIME / "arena100k-outside-window.json").read_bytes())
            if manifest["rows"] != 94_917 or sha256(increment) != manifest["sha256"]:
                raise ValueError("The staged out-of-window increment differs from the signed manifest")
            window_options = {}
            if args.add_window_votes:
                window = increment.with_name("arena100k-window-only.csv")
                window_manifest = json.loads((RUNTIME / "arena100k-window-only.json").read_bytes())
                if window_manifest["rows"] != 11_168 or sha256(window) != window_manifest["sha256"]:
                    raise ValueError("The staged window votes differ from the signed manifest")
                window_options = {"window_increment": window, "window_rows": window_manifest["rows"]}
            if args.compare_conditional_blend:
                with TemporaryDirectory(prefix="calibration-", dir=folder) as calibration_scratch:
                    calibration = evaluate_data_expansion(
                        train, extension, increment, records, Path(calibration_scratch),
                        increment_rows=manifest["rows"], workers=workers,
                        split_evaluator=partial(evaluator, reference=None, downweighted_reference=None,
                                                fit_tie_policy=True),
                        calibrate=True,
                    )["comparison"]
                evaluator = partial(evaluator, tie_policy=calibration["tie_policy"], equal_reference=equal_reference)
            report = evaluate_data_expansion(train, extension, increment, records, Path(folder),
                                             increment_rows=manifest["rows"], workers=workers, split_evaluator=evaluator,
                                             **window_options)
            report["increment_sha256"] = manifest["sha256"]
            if args.compare_conditional_blend:
                report["calibration"] = calibration
            if args.add_window_votes:
                report["window_sha256"] = window_manifest["sha256"]
        else:
            report = evaluate(train, extension, records, Path(folder), workers=workers, split_evaluator=evaluator)
    report.update(job_id=os.environ["FITE_JOB_ID"], thread_budget=budget, model_threads=args.model_threads,
                  feature_workers=workers, elapsed_seconds=perf_counter() - started)
    if args.low_memory_projection:
        report["projection_mode"] = "staged_sparse"
    Path(os.environ["FITE_OUTPUT"]).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
