# -*- coding: utf-8 -*-
"""Null models for burst-model denoising analyses.

Two nulls are used in the paper:

``strict_null``
    Design-A strict null.  For every gene, the triple
    ``(kon, koff, ksyn)`` is fully permuted across cells, destroying the
    cell-to-parameter association while keeping each gene's parameter
    distributions.  Counts are then resampled from the BP3 generative model
    ``z ~ Beta(kon, koff)``, ``X ~ Poisson(z * ksyn * lib / median(lib))``.
    Real per-cell library sizes are preserved as fixed multipliers.

``count_shuffle``
    Simpler raw-count null.  For every gene, the non-zero counts are
    reassigned to a random set of cells (an exact permutation of the column),
    preserving the gene's count multiset and detection rate.  Library sizes
    are recomputed from the shuffled counts.

Both functions are seeded with ``numpy.random.default_rng`` and produce
identical output for identical inputs and seeds.  They return new AnnData
objects and do not modify the input.
"""

import numpy as np
from anndata import AnnData
from scipy.sparse import csr_matrix, issparse

from .denoise import _library_sizes, _resolve_gene_idx

__all__ = ["strict_null", "count_shuffle"]


_REQUIRED_LAYERS = ("kon", "koff", "ksyn")


def _dense_layer(adata, key, gene_idx):
    """Return a gene-subset layer as dense float64."""
    if key not in adata.layers:
        raise ValueError(
            f"missing required layer '{key}'; run burstkin.predict first")
    arr = adata.layers[key][:, gene_idx]
    if issparse(arr):
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float64)


def _validate_params(layers):
    """Validate the kinetic layers used for BP3 resampling."""
    for name, arr in layers.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"layer '{name}' contains non-finite values")
        if (arr <= 0).any():
            raise ValueError(f"layer '{name}' must be strictly positive")


def _source_counts(adata, gene_idx):
    """Return raw counts (dense or sparse) for the selected genes."""
    if "counts" in adata.layers:
        arr = adata.layers["counts"][:, gene_idx]
    else:
        arr = adata.X[:, gene_idx]
    if issparse(arr):
        vals = arr.data
    else:
        vals = np.asarray(arr)
    if not np.isfinite(vals).all():
        raise ValueError("counts contain non-finite values")
    if (vals < 0).any():
        raise ValueError("counts must be non-negative")
    return arr


def _copy_metadata(adata, gene_idx, library_size, library_size_key="library_size"):
    """Copy the cell metadata and the selected gene metadata."""
    obs = adata.obs.copy()
    var = adata.var.iloc[gene_idx].copy()
    obs[library_size_key] = np.asarray(library_size, dtype=np.float64)
    return obs, var


def _permuted_parameters(adata, gene_idx, rng):
    """Full per-gene permutation of (kon, koff, ksyn) across cells."""
    layers = {k: _dense_layer(adata, k, gene_idx) for k in _REQUIRED_LAYERS}
    _validate_params(layers)
    n_cells = layers["kon"].shape[0]
    permuted = {k: np.empty_like(v) for k, v in layers.items()}
    for g in range(layers["kon"].shape[1]):
        p = rng.permutation(n_cells)
        for k in _REQUIRED_LAYERS:
            permuted[k][:, g] = layers[k][p, g]
    return permuted


def strict_null(adata, gene_idx=None, seed=111, library_size_key="library_size"):
    """Generate Design-A strict-null counts.

    For each gene the cell labels of ``(kon, koff, ksyn)`` are permuted
    together, so a cell keeps no information about its own parameters.  Counts
    are then drawn from the BP3 generative model using the real library sizes.

    Parameters
    ----------
    adata : AnnData
        Must contain ``layers['kon'|'koff'|'ksyn']`` and either
        ``obs[library_size_key]`` or ``layers['counts']``.
    gene_idx : array-like of int or bool, optional
        Gene subset.  ``None`` selects all genes.
    seed : int, default=111
        Seed for ``numpy.random.default_rng``.  RNG call order is: one
        ``permutation(n_cells)`` per gene, then ``beta``, then ``poisson``.
    library_size_key : str, default="library_size"
        Column of ``obs`` holding real library sizes.  When absent, row sums
        of ``layers['counts']`` are used.

    Returns
    -------
    AnnData
        A new object with:

        * ``X`` and ``layers['counts']``: resampled integer counts
          (stored as ``float32`` CSR);
        * ``obs[library_size_key]``: the original (real) library sizes;
        * ``obs`` and ``var`` copied from the input, with ``var`` restricted
          to ``gene_idx``.

    Notes
    -----
    The null parameters themselves are not written to the output; the object
    is intended to be fed through the same preprocessing / denoising pipeline
    as real data.
    """
    gene_idx, _ = _resolve_gene_idx(adata, gene_idx)
    lib = _library_sizes(adata, library_size_key=library_size_key)
    target_sum = float(np.median(lib))
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("median library size must be finite and positive")

    rng = np.random.default_rng(seed)
    params = _permuted_parameters(adata, gene_idx, rng)

    # z is cells x genes; the real library size is a fixed row multiplier.
    z = rng.beta(params["kon"], params["koff"])
    lam = z * params["ksyn"] * (lib[:, None] / target_sum)
    counts = rng.poisson(lam).astype(np.float32)

    obs, var = _copy_metadata(adata, gene_idx, lib,
                              library_size_key=library_size_key)
    out = AnnData(X=csr_matrix(counts), obs=obs, var=var)
    out.layers["counts"] = out.X.copy()
    return out


def _shuffle_matrix(counts, rng):
    """Apply one random full-cell permutation to every gene column.

    Preserves the count multiset and the detection rate of every gene.  Sparse
    inputs stay sparse (only the stored non-zero positions are remapped);
    dense inputs are permuted in a copy.  Both paths consume one
    ``rng.permutation(n_cells)`` per gene in the same order.
    """
    n_cells = counts.shape[0]
    if issparse(counts):
        X = counts.tocsc(copy=True).astype(np.float64)
        for j in range(X.shape[1]):
            lo, hi = int(X.indptr[j]), int(X.indptr[j + 1])
            k = hi - lo
            # new_col = old_col[p]  =>  new row i takes old row p[i].
            p_inv = np.argsort(rng.permutation(n_cells))
            if k:
                X.indices[lo:hi] = p_inv[X.indices[lo:hi]]
        X.sort_indices()
        return X.tocsr()

    dense = np.array(counts, dtype=np.float64, copy=True)
    for j in range(dense.shape[1]):
        p = rng.permutation(n_cells)
        dense[:, j] = dense[p, j]
    return dense


def count_shuffle(adata, gene_idx=None, seed=111):
    """Generate a per-gene raw-count shuffle null.

    For every gene, the non-zero raw counts are reassigned to a random set of
    cells without replacement, preserving the count multiset and the number of
    detected cells.  Unlike :func:`strict_null`, this null starts from the
    observed counts and recomputes library sizes from the shuffled matrix.

    Parameters
    ----------
    adata : AnnData
        ``layers['counts']`` is used when present, otherwise ``X``.
    gene_idx : array-like of int or bool, optional
        Gene subset.  ``None`` selects all genes.
    seed : int, default=111
        Seed for ``numpy.random.default_rng``.  One full cell permutation is
        drawn per gene.

    Returns
    -------
    AnnData
        A new object with shuffled counts in ``X``/``layers['counts']`` and
        recomputed ``obs['library_size']``.  ``obs`` and the selected ``var``
        are copied from the input.
    """
    gene_idx, _ = _resolve_gene_idx(adata, gene_idx)
    counts = _source_counts(adata, gene_idx)
    rng = np.random.default_rng(seed)
    shuffled = _shuffle_matrix(counts, rng)
    lib = np.asarray(shuffled.sum(axis=1)).ravel().astype(np.float64)

    obs, var = _copy_metadata(adata, gene_idx, lib)
    if issparse(shuffled):
        X = csr_matrix(shuffled)
    else:
        X = csr_matrix(np.asarray(shuffled, dtype=np.float64))
    out = AnnData(X=X, obs=obs, var=var)
    out.layers["counts"] = out.X.copy()
    return out
