# -*- coding: utf-8 -*-
"""Tests for the shared spliced/unspliced count gate.

``min_shared_counts`` is applied inside :func:`compute_burst_velocity` when
selecting velocity genes, not during HVG selection.  Counts are summed only in
cells where both layers are positive.
"""

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from burstkin.velocity import (_shared_count_mask, _shared_counts,
                               compute_burst_velocity)

N_CELLS = 48
N_GENES = 4

# Permissive thresholds so the synthetic counts pass every other gate; the
# assertions below are about the shared-count filter only.
PERMISSIVE = dict(
    min_r2=-np.inf,
    min_gamma=-np.inf,
    min_ratio_g=-np.inf,
    max_genes=10_000,
    field_smooth_w=0.0,
    verbose=False,
    require_predictions=False,
    hvg_mask=np.ones(N_GENES, dtype=bool),
)


def _make_adata():
    """Four genes with different shared spliced+unspliced support.

    gene0: spliced in the first half, unspliced in the second half -> shared 0
    gene1: strong support everywhere -> shared 960
    gene2: weak support in 9 cells -> shared 18 (< 20)
    gene3: strong support everywhere -> shared 768
    """
    spliced = np.zeros((N_CELLS, N_GENES), dtype=np.float32)
    unspliced = np.zeros((N_CELLS, N_GENES), dtype=np.float32)

    spliced[:24, 0] = 5.0
    unspliced[24:, 0] = 5.0

    spliced[:, 1] = 10.0
    unspliced[:, 1] = 10.0

    spliced[:9, 2] = 1.0
    unspliced[:9, 2] = 1.0

    spliced[:, 3] = 8.0
    unspliced[:, 3] = 8.0

    adata = AnnData(X=sp.csr_matrix(spliced + unspliced))
    adata.layers["spliced"] = sp.csr_matrix(spliced)
    adata.layers["unspliced"] = sp.csr_matrix(unspliced)
    adata.layers["counts"] = sp.csr_matrix(spliced + unspliced)
    adata.layers["kon"] = np.full((N_CELLS, N_GENES), 0.7,
                                  dtype=np.float64)
    adata.layers["koff"] = np.full((N_CELLS, N_GENES), 1.3,
                                   dtype=np.float64)
    adata.layers["ksyn"] = np.full((N_CELLS, N_GENES), 4.0,
                                   dtype=np.float64)
    adata.obs["library_size"] = np.asarray(
        spliced.sum(1) + unspliced.sum(1)).ravel().astype(np.float64)
    adata.obs_names = [f"cell{i}" for i in range(N_CELLS)]
    adata.var_names = [f"gene{i}" for i in range(N_GENES)]

    # Ring graph with self included so no PCA/neighbour build is needed.
    rows, cols = [], []
    for i in range(N_CELLS):
        for d in (-1, 0, 1, 2):
            rows.append(i)
            cols.append((i + d) % N_CELLS)
    conn = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(N_CELLS, N_CELLS))
    conn.sum_duplicates()
    conn.data[:] = 1.0
    adata.obsp["connectivities"] = conn
    adata.obsp["distances"] = conn.copy()
    return adata


def test_shared_counts_helper_counts_only_both_positive_cells():
    adata = _make_adata()
    counts = _shared_counts(adata.layers["spliced"], adata.layers["unspliced"])
    assert counts.tolist() == [0.0, 960.0, 18.0, 768.0]
    mask = _shared_count_mask(counts, 20)
    assert mask.tolist() == [False, True, False, True]
    assert _shared_count_mask(counts, 0).all()
    assert _shared_count_mask(counts, None).all()


def test_min_shared_counts_gate_selects_velocity_genes():
    adata = _make_adata()
    compute_burst_velocity(adata, **PERMISSIVE)

    # Shared support is recorded per gene.
    assert adata.var["velocity_shared_counts"].tolist() == [
        0.0, 960.0, 18.0, 768.0]
    assert adata.var["velocity_shared_pass"].tolist() == [
        False, True, False, True]
    genes = adata.var["velocity_genes"].values
    assert genes.tolist() == [False, True, False, True]


def test_min_shared_counts_disabled_keeps_weak_genes():
    adata = _make_adata()
    compute_burst_velocity(adata, min_shared_counts=0, **PERMISSIVE)

    assert adata.var["velocity_shared_pass"].all()
    # gene0 has no shared support but is otherwise valid (unspliced is
    # detected in the second half of the cells), so it survives.
    assert adata.var["velocity_genes"].values.tolist() == [
        True, True, True, True]
