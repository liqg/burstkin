# -*- coding: utf-8 -*-
"""Shared synthetic AnnData builders for the BurstKin tests."""

import numpy as np
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix


def _build_adata(n_cells=60, n_genes=12, seed=0):
    rng = np.random.default_rng(seed)
    kon = rng.uniform(0.2, 2.0, size=(n_cells, n_genes))
    koff = rng.uniform(0.5, 3.0, size=(n_cells, n_genes))
    ksyn = rng.uniform(1.0, 10.0, size=(n_cells, n_genes))
    lib = rng.integers(1000, 5000, size=n_cells).astype(np.float64)
    target = float(np.median(lib))

    z = rng.beta(kon, koff)
    counts = rng.poisson(z * ksyn * (lib[:, None] / target)).astype(np.float64)

    adata = AnnData(X=csr_matrix(counts))
    adata.obs_names = [f"cell{i}" for i in range(n_cells)]
    adata.var_names = [f"gene{i}" for i in range(n_genes)]
    adata.layers["counts"] = csr_matrix(counts.copy())
    adata.layers["kon"] = kon
    adata.layers["koff"] = koff
    adata.layers["ksyn"] = ksyn
    adata.obs["library_size"] = lib

    # Two well-separated clusters in a 2D embedding.
    n_a = n_cells // 2
    clusters = np.array(["A"] * n_a + ["B"] * (n_cells - n_a))
    adata.obs["clusters"] = clusters
    umap = np.zeros((n_cells, 2), dtype=np.float64)
    umap[:n_a, 0] = 0.0
    umap[n_a:, 0] = 1.0
    adata.obsm["X_umap"] = umap
    adata.obsm["velocity_umap"] = np.tile([1.0, 0.0], (n_cells, 1))

    # Explicit neighbour graph: self + two same-cluster + one cross-cluster.
    idx = np.zeros((n_cells, 4), dtype=np.int64)
    for i in range(n_cells):
        same = np.flatnonzero(clusters == clusters[i])
        other = np.flatnonzero(clusters != clusters[i])
        same_others = same[same != i]
        idx[i] = [i, same_others[0], same_others[1], other[i % other.size]]
    adata.uns["neighbors"] = {"indices": idx}

    rows, cols = [], []
    for i in range(n_cells):
        for j in idx[i]:
            rows.extend([i, int(j)])
            cols.extend([int(j), i])
    connectivities = csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n_cells, n_cells))
    connectivities.data[:] = 1.0
    adata.obsp["connectivities"] = connectivities
    adata.obsp["distances"] = connectivities.copy()
    velocity = np.zeros((n_cells, n_genes), dtype=np.float64)
    velocity[:, 0] = 1.0
    adata.layers["velocity"] = velocity
    return adata


@pytest.fixture
def make_adata():
    """Factory returning a deterministic synthetic AnnData."""
    def _make(n_cells=60, n_genes=12, seed=0):
        return _build_adata(n_cells=n_cells, n_genes=n_genes, seed=seed)
    return _make


@pytest.fixture
def adata(make_adata):
    return make_adata()
