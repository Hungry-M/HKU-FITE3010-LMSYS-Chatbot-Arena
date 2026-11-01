"""Run the controlled S2BT prototype and grouped out-of-fold comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arena.metrics import (  # noqa: E402
    bootstrap_group_mean_ci,
    multiclass_accuracy,
    multiclass_log_loss,
    per_sample_log_loss,
)
from arena.s2bt import S2BTClassifier  # noqa: E402
from arena.splits import make_group_folds  # noqa: E402
from arena.synthetic import (  # noqa: E402
    SyntheticArenaData,
    generate_synthetic_arena_data,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=3_000)
    parser.add_argument("--responses-per-group", type=int, default=2)
    parser.add_argument("--feature-dim", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.65)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/prototype_s2bt_metrics.json"),
    )
    return parser.parse_args()


def _ordered_probabilities(
    model: LogisticRegression,
    features: np.ndarray,
) -> np.ndarray:
    raw = model.predict_proba(features)
    ordered = np.zeros((len(features), 3), dtype=float)
    ordered[:, model.classes_.astype(int)] = raw
    return ordered


def evaluate_flat(
    data: SyntheticArenaData,
    folds: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    features = np.hstack((data.z_a, data.z_b))
    probabilities = np.zeros((len(data.labels), 3), dtype=float)
    for fold_index in range(folds.max() + 1):
        train = folds != fold_index
        validation = ~train
        model = LogisticRegression(
            C=1.0,
            max_iter=2_000,
            random_state=seed,
        ).fit(features[train], data.labels[train])
        probabilities[validation] = _ordered_probabilities(
            model,
            features[validation],
        )
    return probabilities


def evaluate_flat_exchange(
    data: SyntheticArenaData,
    folds: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    """Flat three-class model with two-sided training and inference symmetry."""

    features = np.hstack((data.z_a, data.z_b))
    swapped_features = np.hstack((data.z_b, data.z_a))
    swapped_labels = np.array([1, 0, 2], dtype=int)[data.labels]
    probabilities = np.zeros((len(data.labels), 3), dtype=float)
    for fold_index in range(folds.max() + 1):
        train = folds != fold_index
        validation = ~train
        train_features = np.vstack((features[train], swapped_features[train]))
        train_labels = np.concatenate((data.labels[train], swapped_labels[train]))
        model = LogisticRegression(
            C=1.0,
            max_iter=2_000,
            random_state=seed,
        ).fit(train_features, train_labels)
        direct = _ordered_probabilities(model, features[validation])
        swapped = _ordered_probabilities(model, swapped_features[validation])
        probabilities[validation] = 0.5 * (
            direct + swapped[:, [1, 0, 2]]
        )
    return probabilities


def evaluate_s2bt(
    data: SyntheticArenaData,
    folds: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    probabilities = np.zeros((len(data.labels), 3), dtype=float)
    for fold_index in range(folds.max() + 1):
        train = folds != fold_index
        validation = ~train
        model = S2BTClassifier(random_state=seed).fit(
            data.z_a[train],
            data.z_b[train],
            data.labels[train],
        )
        probabilities[validation] = model.predict_proba(
            data.z_a[validation],
            data.z_b[validation],
        )
    return probabilities


def evaluate_priors(
    data: SyntheticArenaData,
    folds: np.ndarray,
) -> np.ndarray:
    probabilities = np.zeros((len(data.labels), 3), dtype=float)
    for fold_index in range(folds.max() + 1):
        train = folds != fold_index
        validation = ~train
        counts = np.bincount(data.labels[train], minlength=3)
        probabilities[validation] = counts / counts.sum()
    return probabilities


def main() -> None:
    args = parse_args()
    data = generate_synthetic_arena_data(
        n_groups=args.groups,
        responses_per_group=args.responses_per_group,
        feature_dim=args.feature_dim,
        noise=args.noise,
        seed=args.seed,
    )
    folds = make_group_folds(
        data.groups,
        data.labels,
        n_splits=args.folds,
        seed=args.seed,
    )

    predictions = {
        "prior": evaluate_priors(data, folds),
        "flat": evaluate_flat(data, folds, seed=args.seed),
        "flat_exchange": evaluate_flat_exchange(data, folds, seed=args.seed),
        "s2bt": evaluate_s2bt(data, folds, seed=args.seed),
    }
    row_losses = {
        name: per_sample_log_loss(data.labels, probabilities)
        for name, probabilities in predictions.items()
    }
    results = {
        name: {
            "log_loss": multiclass_log_loss(
                data.labels,
                probabilities,
            ),
            "accuracy": multiclass_accuracy(
                data.labels,
                probabilities,
            ),
        }
        for name, probabilities in predictions.items()
    }
    results["generative_floor"] = {
        "log_loss": multiclass_log_loss(
            data.labels,
            data.true_probabilities,
        ),
        "accuracy": multiclass_accuracy(
            data.labels,
            data.true_probabilities,
        ),
    }

    paired_difference = row_losses["s2bt"] - row_losses["flat"]
    lower, upper, mean_difference = bootstrap_group_mean_ci(
        paired_difference,
        data.groups,
        n_boot=2_000,
        seed=args.seed,
    )
    exchange_difference = row_losses["s2bt"] - row_losses["flat_exchange"]
    exchange_lower, exchange_upper, exchange_mean = bootstrap_group_mean_ci(
        exchange_difference,
        data.groups,
        n_boot=2_000,
        seed=args.seed,
    )

    # Fit once on all synthetic rows to inspect structural invariants.
    full_model = S2BTClassifier(random_state=args.seed).fit(
        data.z_a,
        data.z_b,
        data.labels,
    )
    original = full_model.predict_proba(data.z_a, data.z_b)
    swapped = full_model.predict_proba(data.z_b, data.z_a)
    expected_swapped = original[:, [1, 0, 2]]
    max_swap_error = float(np.abs(swapped - expected_swapped).max())

    flat_features = np.hstack((data.z_a, data.z_b))
    flat_full_model = LogisticRegression(
        C=1.0,
        max_iter=2_000,
        random_state=args.seed,
    ).fit(flat_features, data.labels)
    flat_original = _ordered_probabilities(flat_full_model, flat_features)
    flat_swapped = _ordered_probabilities(
        flat_full_model,
        np.hstack((data.z_b, data.z_a)),
    )
    flat_swap_error = float(
        np.abs(flat_swapped - flat_original[:, [1, 0, 2]]).max()
    )

    equal_scores = 0.5 * (data.z_a + data.z_b)
    s2bt_equal = full_model.predict_proba(equal_scores, equal_scores)
    flat_equal = _ordered_probabilities(
        flat_full_model,
        np.hstack((equal_scores, equal_scores)),
    )
    identical_bias = {
        "s2bt": float(np.abs(s2bt_equal[:, 0] - s2bt_equal[:, 1]).max()),
        "flat": float(np.abs(flat_equal[:, 0] - flat_equal[:, 1]).max()),
    }

    exchanged_train_features = np.vstack(
        (flat_features, np.hstack((data.z_b, data.z_a)))
    )
    exchanged_train_labels = np.concatenate(
        (data.labels, np.array([1, 0, 2], dtype=int)[data.labels])
    )
    flat_exchange_model = LogisticRegression(
        C=1.0,
        max_iter=2_000,
        random_state=args.seed,
    ).fit(exchanged_train_features, exchanged_train_labels)
    flat_exchange_direct = _ordered_probabilities(flat_exchange_model, flat_features)
    flat_exchange_swapped = _ordered_probabilities(
        flat_exchange_model,
        np.hstack((data.z_b, data.z_a)),
    )
    flat_exchange_swap_averaged = 0.5 * (
        flat_exchange_direct + flat_exchange_swapped[:, [1, 0, 2]]
    )
    flat_exchange_swapped_averaged = 0.5 * (
        flat_exchange_swapped + flat_exchange_direct[:, [1, 0, 2]]
    )
    flat_exchange_swap_error = float(
        np.abs(
            flat_exchange_swapped_averaged
            - flat_exchange_swap_averaged[:, [1, 0, 2]]
        ).max()
    )
    flat_exchange_equal_raw = _ordered_probabilities(
        flat_exchange_model,
        np.hstack((equal_scores, equal_scores)),
    )
    flat_exchange_equal = 0.5 * (
        flat_exchange_equal_raw
        + flat_exchange_equal_raw[:, [1, 0, 2]]
    )
    identical_bias["flat_exchange"] = float(
        np.abs(flat_exchange_equal[:, 0] - flat_exchange_equal[:, 1]).max()
    )

    summary = {
        "kind": "controlled_synthetic_prototype",
        "config": {
            "groups": args.groups,
            "responses_per_group": args.responses_per_group,
            "feature_dim": args.feature_dim,
            "noise": args.noise,
            "folds": args.folds,
            "seed": args.seed,
        },
        "validation": "prompt-grouped stratified OOF",
        "row_count": int(len(data.labels)),
        "group_count": int(len(np.unique(data.groups))),
        "label_counts": np.bincount(data.labels, minlength=3).tolist(),
        "models": results,
        "s2bt_minus_flat_row_loss": {
            "mean": mean_difference,
            "ci95_lower": lower,
            "ci95_upper": upper,
            "ci_method": "prompt-grouped percentile bootstrap",
        },
        "s2bt_minus_flat_exchange_row_loss": {
            "mean": exchange_mean,
            "ci95_lower": exchange_lower,
            "ci95_upper": exchange_upper,
            "ci_method": "prompt-grouped percentile bootstrap",
        },
        "exchange_consistency_error": {
            "s2bt": max_swap_error,
            "flat": flat_swap_error,
            "flat_exchange": flat_exchange_swap_error,
        },
        "max_identical_response_side_bias": identical_bias,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Rows: {summary['row_count']:,} across {summary['group_count']:,} groups")
    print(f"Labels [A, B, tie]: {summary['label_counts']}")
    print()
    print("| Model | OOF log loss | Accuracy |")
    print("| --- | ---: | ---: |")
    for name in ("generative_floor", "prior", "flat", "flat_exchange", "s2bt"):
        row = results[name]
        print(f"| {name} | {row['log_loss']:.6f} | {row['accuracy']:.4f} |")
    print()
    print(
        "S2BT minus flat row log loss: "
        f"{mean_difference:+.6f} "
        f"(grouped 95% CI {lower:+.6f} to {upper:+.6f})"
    )
    print(
        "S2BT minus flat+exchange row log loss: "
        f"{exchange_mean:+.6f} "
        f"(grouped 95% CI {exchange_lower:+.6f} to {exchange_upper:+.6f})"
    )
    print(
        "Maximum exchange-consistency error: "
        f"S2BT={max_swap_error:.3e}, flat={flat_swap_error:.3e}, "
        f"flat+exchange={flat_exchange_swap_error:.3e}"
    )
    print(
        "Maximum A/B bias for identical responses: "
        f"S2BT={identical_bias['s2bt']:.3e}, "
        f"flat={identical_bias['flat']:.3e}, "
        f"flat+exchange={identical_bias['flat_exchange']:.3e}"
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
