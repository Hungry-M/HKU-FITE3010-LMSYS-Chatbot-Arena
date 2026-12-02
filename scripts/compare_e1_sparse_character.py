"""A small-weight, sparse character classifier for the paired E1 comparison."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import normalize

from scripts.low_memory_e1_projection import DiskCountField, field_document_frequency, transform_block

BATCH_ROWS = 512
EPOCHS = 5
ALPHA = 1e-5
SPARSE_BLEND_WEIGHT = 0.10
CLASS_ORDER = (0, 1, 2)
SWAP_CLASSES = np.array([1, 0, 2])
SOFTMAX_MAX_ITER = 60
SOFTMAX_TOL = 1e-3
SOFTMAX_GRADIENT_ROWS = 2048
STREAMED_SOFTMAX_SETTINGS = {
    "solver": "streamed-lbfgs",
    "l2": ALPHA,
    "gradient_rows": SOFTMAX_GRADIENT_ROWS,
    "maxcor": 12,
    "maxiter": 220,
    "maxfun": 260,
    "scaled_gradient_tol": 1e-7,
    "relative_objective_tol": 1e-10,
    "original_gradient_tol": 1e-5,
    "objective_stability_steps": 5,
    "objective_stability_tol": 2e-7,
}


def orientations(fields, rows, idf, *, word_match_width=0):
    return orientations_from_counts([field.read_rows(rows) for field in fields], idf,
                                    word_match_width=word_match_width)


def orientations_from_counts(fields, idf, *, word_match_width=0):
    prompt, a, b = [transform_block(field, idf) for field in fields]
    original, swapped = (prompt, a, b), (prompt, b, a)
    if word_match_width:
        words = slice(-word_match_width, None)
        prompt_words = prompt[:, words]
        match_a = normalize(prompt_words.multiply(a[:, words]).tocsr(), copy=False)
        match_b = normalize(prompt_words.multiply(b[:, words]).tocsr(), copy=False)
        original += (match_a, match_b)
        swapped += (match_b, match_a)
    return hstack(original, format="csr"), hstack(swapped, format="csr")


def sparse_sample_weights(rows, official):
    weights = np.where(np.isin(rows, official), 1.0, 0.5)
    return weights / (weights.mean() * 2)


def train_sparse_character(fields, fit, labels, *, seed, word_match_width=0):
    """Fit an averaged logistic classifier with bounded sparse batches."""
    rows = fit["expanded"]
    idf = field_document_frequency(fields, rows)
    weights = sparse_sample_weights(rows, fit["55k"])
    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=ALPHA, average=True, random_state=seed)
    rng = np.random.default_rng(seed)
    batches = np.arange(0, len(rows), BATCH_ROWS)
    for _ in range(EPOCHS):
        for start in rng.permutation(batches):
            end = min(start + BATCH_ROWS, len(rows))
            original, swapped = orientations(fields, rows[start:end], idf, word_match_width=word_match_width)
            targets = labels[rows[start:end]]
            model.partial_fit(vstack((original, swapped), format="csr"),
                              np.concatenate((targets, SWAP_CLASSES[targets])), classes=CLASS_ORDER,
                              sample_weight=np.tile(weights[start:end], 2))
    if not np.array_equal(model.classes_, CLASS_ORDER):
        raise ValueError("The sparse classifier class order differs from the blend")
    return model, idf


def train_sparse_softmax(fields, fit, labels, idf, scratch, *, seed, stage):
    """Fit a joint three-class SAGA model on a disk-backed CSR design."""
    rows = fit["expanded"]
    shape = (2 * len(rows), len(fields) * idf.size)
    indptr = np.zeros(shape[0] + 1, dtype=np.int32)
    targets = np.empty(shape[0], dtype=np.int32)
    weights = np.empty(shape[0], dtype=np.float32)
    row_weights = sparse_sample_weights(rows, fit["55k"])
    values_path, indices_path = scratch / "softmax.values", scratch / "softmax.indices"
    offset = 0
    with stage("sparse_softmax_stage_matrix"):
        with values_path.open("xb") as values_file, indices_path.open("xb") as indices_file:
            for start in range(0, len(rows), BATCH_ROWS):
                stop = min(start + BATCH_ROWS, len(rows))
                original, swapped = orientations(fields, rows[start:stop], idf)
                block = vstack((original, swapped), format="csr")
                if offset + block.nnz > np.iinfo(np.int32).max:
                    raise ValueError("The softmax design exceeds SAGA's 32-bit sparse index limit")
                block.data.tofile(values_file)
                block.indices.tofile(indices_file)
                indptr[2 * start + 1:2 * stop + 1] = block.indptr[1:] + offset
                offset += block.nnz
                batch_labels = labels[rows[start:stop]]
                targets[2 * start:2 * stop] = np.concatenate((batch_labels, SWAP_CLASSES[batch_labels]))
                weights[2 * start:2 * stop] = np.tile(row_weights[start:stop], 2)
    # SAGA scales 1/C by the number of oriented rows. Match the weighted
    # per-row loss and L2 coefficient used by the SGD control.
    model = LogisticRegression(solver="saga", penalty="l2", C=1 / (ALPHA * shape[0]),
                               max_iter=SOFTMAX_MAX_ITER, tol=SOFTMAX_TOL, random_state=seed)
    with stage("sparse_softmax_saga_fit"):
        values = np.memmap(values_path, dtype=np.float32, mode="r") if offset else np.empty(0, np.float32)
        indices = np.memmap(indices_path, dtype=np.int32, mode="r") if offset else np.empty(0, np.int32)
        matrix = csr_matrix((values, indices, indptr), shape=shape, copy=False)
        model.fit(matrix, targets, sample_weight=weights)
        del matrix, values, indices
    values_path.unlink()
    indices_path.unlink()
    if not np.array_equal(model.classes_, CLASS_ORDER):
        raise ValueError("The softmax classifier class order differs from the blend")
    iterations = int(model.n_iter_[0])
    return model, {"solver": model.solver, "C": model.C, "tol": model.tol, "iterations": iterations,
                   "max_iter": model.max_iter, "converged": iterations < model.max_iter,
                   "fit_rows": shape[0], "features": shape[1], "nonzero": offset}


def project_answer_symmetry(coefficients):
    prompt, answer_a, answer_b = np.split(coefficients[:-1], 3)
    swapped = np.vstack((prompt, answer_b, answer_a, coefficients[-1:]))[:, SWAP_CLASSES]
    return 0.5 * (coefficients + swapped)


def streamed_softmax_objective(parameters, design, targets, weights):
    # At symmetric coefficients, each swapped row has the same weighted loss
    # as its original. Projecting the gradient supplies both row orientations.
    coefficients = project_answer_symmetry(parameters.reshape(-1, len(CLASS_ORDER)))
    gradient = np.zeros_like(coefficients)
    loss = 0.0
    for start in range(0, len(targets), SOFTMAX_GRADIENT_ROWS):
        stop = min(start + SOFTMAX_GRADIENT_ROWS, len(targets))
        block = design.read_rows(np.arange(start, stop)).astype(np.float64, copy=False)
        scores = block @ coefficients[:-1] + coefficients[-1]
        normalizer = logsumexp(scores, axis=1)
        coordinates = (np.arange(stop - start), targets[start:stop])
        row_weights = weights[start:stop]
        loss += row_weights @ (normalizer - scores[coordinates])
        residual = np.exp(scores - normalizer[:, None])
        residual[coordinates] -= 1
        residual *= row_weights[:, None]
        gradient[:-1] += block.T @ residual
        gradient[-1] += residual.sum(axis=0)
    penalized = coefficients[:-1]
    loss += 0.5 * ALPHA * np.sum(penalized ** 2)
    gradient[:-1] += ALPHA * penalized
    return loss, project_answer_symmetry(gradient).ravel()


class SymmetricSoftmax:
    def __init__(self, coefficients):
        self.coefficients = coefficients

    def predict_proba(self, block):
        return softmax(block @ self.coefficients[:-1] + self.coefficients[-1], axis=1)


def train_streamed_softmax(fields, fit, labels, idf, scratch, *, stage):
    """Fit the augmented L2 objective with a disk-backed single-orientation design."""
    rows = fit["expanded"]
    width = len(fields) * idf.size
    indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    targets = labels[rows]
    # Each original row represented two equally weighted rows in the SAGA fit.
    weights = sparse_sample_weights(rows, fit["55k"]).astype(np.float32).astype(np.float64) / len(rows)
    second_moment = np.zeros(width, dtype=np.float64)
    values, indices = scratch / "streamed-softmax.values", scratch / "streamed-softmax.indices"
    with stage("sparse_softmax_streamed_stage_matrix"):
        with values.open("xb") as values_file, indices.open("xb") as indices_file:
            for start in range(0, len(rows), BATCH_ROWS):
                stop = min(start + BATCH_ROWS, len(rows))
                block = hstack([transform_block(field.read_rows(rows[start:stop]), idf) for field in fields],
                               format="csr")
                block.data.tofile(values_file)
                block.indices.tofile(indices_file)
                indptr[start + 1:stop + 1] = block.indptr[1:] + indptr[start]
                value_weights = np.repeat(weights[start:stop], np.diff(block.indptr))
                second_moment += np.bincount(block.indices, weights=value_weights * block.data ** 2,
                                             minlength=width)
    design = DiskCountField(values, indices, indptr, (len(rows), width))
    # Use the diagonal at uniform class probabilities as a coordinate scale.
    # The scale commutes with the A/B projection and leaves the objective intact.
    prompt, answer_a, answer_b = np.split(second_moment, 3)
    answer = (answer_a + answer_b) * 0.5
    diagonal = (2 / 9) * np.concatenate((prompt, answer, answer, [weights.sum()]))
    diagonal[:-1] += ALPHA
    scale = np.repeat(diagonal ** -0.5, len(CLASS_ORDER))
    settings = STREAMED_SOFTMAX_SETTINGS
    objective_history = deque(maxlen=settings["objective_stability_steps"] + 1)
    last_point = None
    last_gradient_max = None
    stable = False

    def objective(parameters):
        nonlocal last_point, last_gradient_max
        loss, gradient = streamed_softmax_objective(parameters * scale, design, targets, weights)
        last_point = parameters.copy()
        last_gradient_max = float(np.max(np.abs(gradient)))
        return loss, gradient * scale

    def observe(intermediate_result):
        nonlocal stable
        if not np.array_equal(intermediate_result.x, last_point):
            objective(intermediate_result.x)
        objective_history.append(intermediate_result.fun)
        if (len(objective_history) == objective_history.maxlen
                and max(objective_history) - min(objective_history) <= settings["objective_stability_tol"]
                and last_gradient_max <= settings["original_gradient_tol"]):
            stable = True
            raise StopIteration

    with stage("sparse_softmax_streamed_fit"):
        result = minimize(objective, np.zeros_like(scale), jac=True, method="L-BFGS-B", callback=observe,
                          options={"maxcor": settings["maxcor"], "maxiter": settings["maxiter"],
                                   "maxfun": settings["maxfun"], "gtol": settings["scaled_gradient_tol"],
                                   "ftol": settings["relative_objective_tol"]})
    values.unlink()
    indices.unlink()
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise ValueError("The streamed softmax fit produced non-finite parameters")
    parameters = result.x * scale
    model = SymmetricSoftmax(project_answer_symmetry(parameters.reshape(-1, len(CLASS_ORDER))))
    return model, {"solver": settings["solver"], "l2": ALPHA, "iterations": int(result.nit),
                   "objective_evaluations": int(result.nfev), "objective": float(result.fun),
                   "preconditioner": "weighted_feature_second_moment", "settings": dict(settings),
                   "converged": bool(result.success or stable), "solver_converged": bool(result.success),
                   "gradient_max_abs": float(np.max(np.abs(result.jac / scale))),
                   "objective_window_span": float(max(objective_history) - min(objective_history))
                   if objective_history else None,
                   "termination": "gradient_and_objective_stable" if stable else str(result.message),
                   "original_fit_rows": len(rows), "features": width,
                   "stored_nonzero": int(indptr[-1])}


def predict_sparse_average(model, original, swapped):
    first = model.predict_proba(original).astype(np.float64)
    second = model.predict_proba(swapped).astype(np.float64)
    probabilities = 0.5 * (first + second[:, SWAP_CLASSES])
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def fit_sparse_character(fields, fit, validation, labels, *, seed, word_match_width=0):
    model, idf = train_sparse_character(fields, fit, labels, seed=seed, word_match_width=word_match_width)
    blocks = []
    for start in range(0, len(validation), BATCH_ROWS):
        original, swapped = orientations(fields, validation[start:start + BATCH_ROWS], idf,
                                          word_match_width=word_match_width)
        blocks.append(predict_sparse_average(model, original, swapped))
    return np.vstack(blocks)


def compare_sparse_heads(fields, fit, validation, labels, scratch, *, seed, stage, streamed=False):
    with stage("sparse_character_and_words"):
        control, idf = train_sparse_character(fields, fit, labels, seed=seed)
    if streamed:
        candidate, training = train_streamed_softmax(fields, fit, labels, idf, scratch, stage=stage)
    else:
        candidate, training = train_sparse_softmax(fields, fit, labels, idf, scratch, seed=seed, stage=stage)
    control_blocks, candidate_blocks = [], []
    with stage("sparse_heads_prediction"):
        for start in range(0, len(validation), BATCH_ROWS):
            original, swapped = orientations(fields, validation[start:start + BATCH_ROWS], idf)
            control_blocks.append(predict_sparse_average(control, original, swapped))
            candidate_blocks.append(predict_sparse_average(candidate, original, swapped))
    return np.vstack(control_blocks), np.vstack(candidate_blocks), training


def mix_sparse(equal, sparse):
    return (1.0 - SPARSE_BLEND_WEIGHT) * equal + SPARSE_BLEND_WEIGHT * sparse


def decisive_probabilities(probabilities):
    decisive_mass = probabilities[:, :2].sum(axis=1)
    a = np.divide(probabilities[:, 0], decisive_mass, out=np.full(len(probabilities), 0.5), where=decisive_mass > 0)
    return np.column_stack((a, 1 - a, np.zeros_like(a)))


def mix_decisive_sparse(equal, sparse, *, weight):
    """Mix conditional A/B probabilities and preserve the 45/45/10 tie mass."""
    fixed_tie = mix_sparse(equal, sparse)[:, 2]
    decisive = (1 - weight) * decisive_probabilities(equal) + weight * decisive_probabilities(sparse)
    non_tie = 1 - fixed_tie
    a = non_tie * decisive[:, 0]
    return np.column_stack((a, non_tie - a, fixed_tie))


def anchor_tie_probability(equal, mixed):
    """Use mixed decisive odds with the original tie mass on each row."""
    decisive = mixed[:, :2]
    denominator = decisive.sum(axis=1, keepdims=True)
    conditional = np.divide(decisive, denominator, out=np.full_like(decisive, 0.5), where=denominator > 0)
    return np.column_stack((conditional * (1.0 - equal[:, 2:]), equal[:, 2]))
