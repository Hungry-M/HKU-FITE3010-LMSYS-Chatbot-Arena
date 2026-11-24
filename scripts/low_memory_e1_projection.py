"""Stage the same E1 SVD matrix without keeping source count files mapped."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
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


def fit_projection(fields, fit_rows, scratch, *, stage=None):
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
    with stage("factorize"):
        values = np.memmap(values_path, dtype=np.float32, mode="r")
        indices = np.memmap(indices_path, dtype=np.int32, mode="r")
        matrix = csr_matrix((values, indices, indptr), shape=(n_rows, width), copy=False)
        svd = TruncatedSVD(n_components=COMPONENTS, random_state=SEED)
        transformed = svd.fit_transform(matrix)
        del matrix, values, indices
    values_path.unlink()
    indices_path.unlink()
    return np.hstack(np.split(transformed, len(fields))), idf, svd.components_


def project_fields(fields, fit_rows, validation_rows, scratch, *, stage=None):
    train, idf, components = fit_projection(fields, fit_rows, scratch, stage=stage)
    validation = np.empty((len(validation_rows), len(fields) * COMPONENTS), dtype=train.dtype)
    for index, field in enumerate(fields):
        columns = slice(index * COMPONENTS, (index + 1) * COMPONENTS)
        for start in range(0, len(validation_rows), BATCH_ROWS):
            stop = min(start + BATCH_ROWS, len(validation_rows))
            block = transform_block(field.read_rows(validation_rows[start:stop]), idf)
            validation[start:stop, columns] = block @ components.T
    return train, validation
