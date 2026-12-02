"""Stage the same E1 SVD matrix without keeping source count files mapped."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from arena.data import PROMPT_COLUMNS
from scripts.compare_e1_char_svd import BATCH_ROWS, COMPONENTS, SEED


@dataclass(frozen=True)
class DiskCountField:
    values: Path
    indices: Path
    indptr: np.ndarray
    shape: tuple[int, int]

    def read_rows(self, rows):
        start, stop = int(self.indptr[rows[0]]), int(self.indptr[rows[-1] + 1])
        data = np.fromfile(self.values, dtype=np.float32, count=stop - start, offset=4 * start)
        terms = np.fromfile(self.indices, dtype=np.int32, count=stop - start, offset=4 * start)
        begin, end = int(rows[0]), int(rows[-1] + 1)
        block = csr_matrix((data, terms, self.indptr[begin:end + 1] - start),
                           shape=(end - begin, self.shape[1]), copy=False)
        return block if len(rows) == end - begin else block[rows - begin]


def store_count_fields(counts, scratch):
    return tuple(DiskCountField(scratch / f"{name}.values", scratch / f"{name}.indices", field.indptr, field.shape)
                 for name, field in zip(PROMPT_COLUMNS, counts, strict=True))


def transform_block(block, idf):
    np.log(block.data, out=block.data)
    block.data += 1
    block.data *= idf[block.indices]
    return normalize(block, norm="l2", copy=False)


def field_document_frequency(fields, rows):
    width = fields[0].shape[1]
    frequency = np.zeros(width, dtype=np.int64)
    for field in fields:
        for start in range(0, len(rows), BATCH_ROWS):
            block = field.read_rows(rows[start:start + BATCH_ROWS])
            frequency += np.bincount(block.indices, minlength=width)
    idf = (frequency + 1).astype(np.float32)
    np.divide(np.full_like(idf, len(fields) * len(rows) + 1), idf, out=idf)
    np.log(idf, out=idf)
    idf += 1
    return idf


def factorize_staged(values_path, indices_path, indptr, shape):
    values = np.memmap(values_path, dtype=np.float32, mode="r")
    indices = np.memmap(indices_path, dtype=np.int32, mode="r")
    matrix = csr_matrix((values, indices, indptr), shape=shape, copy=False)
    svd = TruncatedSVD(n_components=COMPONENTS, random_state=SEED)
    return svd.fit_transform(matrix), svd.components_


def factorize_blocked(values_path, indices_path, indptr, shape):
    from scipy.sparse._sparsetools import csc_matvecs
    from scipy.sparse.linalg import LinearOperator
    from sklearn import config_context
    from sklearn.utils.extmath import randomized_svd, svd_flip

    disk = DiskCountField(values_path, indices_path, indptr, shape)

    class StagedMatrix(LinearOperator):
        def __init__(self):
            super().__init__(np.dtype(np.float32), shape)

        def blocks(self):
            block_rows = 8192
            for start in range(0, shape[0], block_rows):
                stop = min(start + block_rows, shape[0])
                yield start, stop, disk.read_rows(np.arange(start, stop))

        def _matvec(self, rhs):
            return self._matmat(rhs.reshape(-1, 1)).ravel()

        def _rmatvec(self, rhs):
            return self._rmatmat(rhs.reshape(-1, 1)).ravel()

        def _matmat(self, rhs):
            output = np.empty((shape[0], rhs.shape[1]), dtype=np.result_type(self.dtype, rhs.dtype))
            for start, stop, block in self.blocks():
                output[start:stop] = block @ rhs
            return output

        def _rmatmat(self, rhs):
            output = np.zeros((shape[1], rhs.shape[1]), dtype=np.result_type(self.dtype, rhs.dtype))
            for start, stop, block in self.blocks():
                # Keep the original CSC accumulation order across row blocks.
                csc_matvecs(shape[1], stop - start, rhs.shape[1], block.indptr, block.indices, block.data,
                            np.ascontiguousarray(rhs[start:stop]).ravel(), output.ravel())
            return output

    matrix = StagedMatrix()
    svd = TruncatedSVD(n_components=COMPONENTS, random_state=SEED)
    # The pinned sklearn validator accepts only dense arrays and sparse matrices.
    with config_context(skip_parameter_validation=True):
        left, _, right = randomized_svd(matrix, svd.n_components, n_iter=svd.n_iter,
                                        n_oversamples=svd.n_oversamples,
                                        power_iteration_normalizer=svd.power_iteration_normalizer,
                                        random_state=svd.random_state, flip_sign=False)
    left, components = svd_flip(left, right, u_based_decision=False)
    del left, right
    return matrix @ components.T, components


def projection_fingerprints(transformed, components):
    return {name: sha256(np.ascontiguousarray(value)).hexdigest()
            for name, value in (("training_projection", transformed), ("components", components))}


def fit_projection(fields, fit_rows, scratch, *, stage=None, comparison=None, blocked=False):
    if blocked and comparison is not None:
        raise ValueError("The projection comparison needs the staged factorization as its reference")
    stage = stage or (lambda _: nullcontext())
    n_rows, width = len(fit_rows) * len(fields), fields[0].shape[1]
    values_path, indices_path = scratch / "training.values", scratch / "training.indices"
    indptr = np.zeros(n_rows + 1, dtype=np.int32)
    offset = position = 0
    with stage("stage_matrix"):
        idf = field_document_frequency(fields, fit_rows)
        with values_path.open("xb") as values, indices_path.open("xb") as indices:
            for field in fields:
                for start in range(0, len(fit_rows), BATCH_ROWS):
                    block = transform_block(field.read_rows(fit_rows[start:start + BATCH_ROWS]), idf)
                    block.data.tofile(values)
                    block.indices.tofile(indices)
                    indptr[position + 1:position + block.shape[0] + 1] = block.indptr[1:] + offset
                    offset += block.nnz
                    position += block.shape[0]
    shape = (n_rows, width)
    factorize = factorize_blocked if blocked else factorize_staged
    with stage("factorize_blocked" if blocked else "factorize"):
        transformed, components = factorize(values_path, indices_path, indptr, shape)
    if comparison is not None:
        reference = projection_fingerprints(transformed, components)
        del transformed, components
        with stage("factorize_blocked"):
            transformed, components = factorize_blocked(values_path, indices_path, indptr, shape)
        fingerprints = projection_fingerprints(transformed, components)
        comparison.update(shape=shape, nonzero=offset, staged=reference, blocked=fingerprints,
                          exact_match=reference == fingerprints)
    values_path.unlink()
    indices_path.unlink()
    return np.hstack(np.split(transformed, len(fields))), idf, components


def project_fields(fields, fit_rows, validation_rows, scratch, *, stage=None, comparison=None, blocked=False):
    train, idf, components = fit_projection(
        fields, fit_rows, scratch, stage=stage, comparison=comparison, blocked=blocked,
    )
    validation = np.empty((len(validation_rows), len(fields) * COMPONENTS), dtype=train.dtype)
    for index, field in enumerate(fields):
        columns = slice(index * COMPONENTS, (index + 1) * COMPONENTS)
        for start in range(0, len(validation_rows), BATCH_ROWS):
            stop = min(start + BATCH_ROWS, len(validation_rows))
            block = transform_block(field.read_rows(validation_rows[start:stop]), idf)
            validation[start:stop, columns] = block @ components.T
    return train, validation
