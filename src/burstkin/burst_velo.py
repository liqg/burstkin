# -*- coding: utf-8 -*-
"""One-call, HVG-only burst-velocity pipeline.

.. deprecated:: 0.2.0
   This pipeline is deprecated and will be removed.  New code should use the
   modular chain ``build_graph -> train -> predict -> burst_velocity``.
   ``burst_velo`` remains only for reproducing legacy HVG-only results.


:func:`burst_velo` goes from raw spliced/unspliced counts to per-cell burst
velocity in a single call.  Unlike :func:`burstkin.preprocess_data`, it selects
highly variable genes (HVGs) *before* normalization, PCA, neighbour-graph
construction, training and prediction, so the dense working matrices cover
only the HVG universe rather than the full transcriptome.

The function accepts either an :class:`~anndata.AnnData` with raw count layers
(default keys ``"spliced"`` and ``"unspliced"``) or two cells x genes count
matrices.  Matrices must be oriented with cells as rows and genes as columns;
passing annotation names that match the other axis raises an explicit error
instead of silently transposing the data.

Defaults: ``n_pcs=50``, ``n_hvg=3000``, ``min_shared_counts=20``,
``hvg_min_shared_counts=None``, ``exclude_mt_ribo=True``,
``model="NB2D"``, ``n_neighbors=100``,
``velocity_n_neighbors=30``, ``max_epochs=600``, ``max_genes=700``,
``compute_umap=True``, ``compute_clusters=True`` and
``leiden_resolution=1.0``.  Neighbour graphs are exact brute-force kNN on the
PCA space: 100 neighbours feed the features, and the first 30 entries feed
``neighbor_means``, moments, velocity, UMAP/Leiden and PAGA.  Fuzzy
connectivities for scanpy/scVelo are derived from those exact 30 edges.

Besides the HVG-restricted object, the returned AnnData contains UMAP, Leiden
clusters, a scVelo-compatible velocity graph and a UMAP velocity embedding by
default, so edge-direction analysis can run directly::

    import burstkin
    adata_velo = burstkin.burst_velo(adata)

    # Per-cluster coherence and cross-boundary direction correctness.
    iccoh_scores, iccoh_mean = burstkin.inner_cluster_coh(
        adata_velo, "leiden", "velocity")
    cbd_scores, cbd_mean = burstkin.cross_boundary_correctness(
        adata_velo, "leiden", "velocity", edges=[("0", "1")])

    # Boundary interweaving between clusters.
    I, pmat = burstkin.interweave_matrix(
        adata_velo.obsp["connectivities"],
        adata_velo.obs["leiden"].cat.codes,
        adata_velo.obs["leiden"].cat.categories.size)

Separate count matrices (sparse or dense, cells x genes):

>>> adata_velo, model = burstkin.burst_velo(
...     spliced, unspliced, var_names=genes, obs_names=cells,
...     return_model=True)

PAGA is intentionally *not* run by :func:`burst_velo` and the wrapper has no
``compute_paga`` option.  Run it downstream on the returned object.  PAGA over
all clusters::

    import scanpy as sc
    sc.tl.paga(adata_velo, groups="leiden")
    paga_conn = adata_velo.uns["paga"]["connectivities"]

PAGA restricted to selected clusters -- subset, copy, then run PAGA on the
subset.  If the subset no longer carries ``obsp["connectivities"]``, rebuild
the neighbour graph first::

    selected = ["0", "1"]
    sub = adata_velo[adata_velo.obs["leiden"].isin(selected)].copy()
    # sc.pp.neighbors(sub, use_rep="X_pca")   # only if the graph was lost
    sc.tl.paga(sub, groups="leiden")
    paga_sub = sub.uns["paga"]["connectivities"]

Optional full-graph-context variant: keep every cell, map the selected
clusters to themselves and all other cells to ``"other"``, run PAGA on the
temporary grouping, then read only the selected block::

    import numpy as np
    ad = adata_velo
    ad.obs["paga_group"] = np.where(
        ad.obs["leiden"].isin(selected),
        ad.obs["leiden"].astype(str), "other")
    ad.obs["paga_group"] = ad.obs["paga_group"].astype("category")
    sc.tl.paga(ad, groups="paga_group")
    conn = ad.uns["paga"]["connectivities"]
    conn = conn.toarray() if hasattr(conn, "toarray") else np.asarray(conn)
    idx = [ad.obs["paga_group"].cat.categories.get_loc(g) for g in selected]
    block = conn[np.ix_(idx, idx)]

The returned AnnData is restricted to the selected HVGs and contains the raw
``counts``/``spliced``/``unspliced`` layers, the trained burst parameters
(``r``/``b`` for NB2D and ``kon``/``koff``/``ksyn`` for both NB2D and BP3R),
``layers['velocity']``, the scVelo moments ``layers['Ms']``/``layers['Mu']``,
``obs['velocity']``, ``obsm['X_pca']``, ``obsm['X_umap']``,
``obsm['velocity_umap']``, ``obs['leiden']``/``obs['clusters']``,
``obsp['connectivities']``/``obsp['distances']``, ``uns['velocity_graph']``
and the usual ``velocity_*`` ``.var`` fields.  If scVelo is unavailable or
cannot build the graph, a documented local projection onto the kNN graph is
used instead (see ``uns['burst_velo']['velocity_graph_method']``).
``uns['burst_velo_hvg_mask']`` and ``uns['burst_velo_full_var_names']`` map
the HVG object back to the full input gene space; ``uns['burst_velo']`` stores
run metadata.
"""
from __future__ import annotations

import time
import warnings

import re

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData
from anndata.utils import make_index_unique

from .data import (binary_connectivities_from_knn, compute_neighbor_means,
                   exact_knn, fuzzy_connectivities_from_knn, knn_to_csr)
from .predict import predict as _predict
from .train import train as _train
from .utils import set_global_seed
from .velocity import compute_burst_velocity, run_moments

__all__ = ["burst_velo"]

_EPS = 1e-8
_DEFAULT_MIN_PCNT = 0.02   # burstkin.train default


# -------------------- input / validation helpers --------------------
def _as_csr(matrix, name):
    """Return a count matrix as CSR and validate shape and values.

    Dense input is converted to sparse once; the caller never mutates the
    input object.  Sparse input is converted to CSR without an unnecessary
    copy when possible.
    """
    if isinstance(matrix, AnnData):
        raise TypeError(
            f"{name} must be a cells x genes count matrix, not an AnnData")
    if sp.issparse(matrix):
        if not sp.isspmatrix_csr(matrix):
            matrix = matrix.tocsr()
        mat = matrix
    else:
        arr = np.asarray(matrix)
        if arr.ndim != 2:
            raise ValueError(
                f"{name} must be a 2-D cells x genes matrix; got shape "
                f"{arr.shape}")
        if arr.dtype == object or not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"{name} must contain numeric counts")
        mat = sp.csr_matrix(arr)
    if mat.ndim != 2:
        raise ValueError(f"{name} must be 2-D (cells x genes)")
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"{name} has an empty shape {mat.shape}")
    if not np.issubdtype(mat.dtype, np.number):
        raise TypeError(f"{name} must contain numeric counts")
    if mat.data.size:
        if not np.isfinite(mat.data).all():
            raise ValueError(f"{name} contains non-finite values")
        if np.any(mat.data < 0):
            raise ValueError(f"{name} contains negative counts")
    return mat


def _is_int(value):
    """Whether ``value`` is an integer (bool is rejected)."""
    return (not isinstance(value, bool)
            and isinstance(value, (int, np.integer)))


def _positive_int(value, name, minimum=1):
    """Validate and return an integer >= ``minimum``."""
    if not _is_int(value):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {value}")
    return value


def _optional_positive_int(value, name):
    """Validate ``None`` or an integer >= 1."""
    if value is None:
        return None
    return _positive_int(value, name)


def _check_name_vector(names, arg_name, expected, other_dim, other_label):
    """Validate an optional name vector against the expected axis length.

    A length that matches the *other* axis is reported as an orientation
    error, which prevents silently treating a genes x cells matrix as
    cells x genes.
    """
    arr = np.asarray(names, dtype=object)
    if arr.ndim != 1:
        raise ValueError(f"{arg_name} must be a 1-D sequence of names")
    if len(arr) == expected:
        return pd.Index([str(x) for x in arr])
    if other_dim != expected and len(arr) == other_dim:
        raise ValueError(
            f"{arg_name} has length {len(arr)}, which matches the "
            f"{other_label} axis. burst_velo expects counts as "
            "cells x genes (n_cells, n_genes); transpose your matrices so "
            "rows are cells and columns are genes.")
    raise ValueError(
        f"{arg_name} has length {len(arr)}, expected {expected}")


def _resolve_input(data, unspliced, spliced_key, unspliced_key,
                   var_names, obs_names):
    """Return validated (spliced, unspliced, obs_names, var_names)."""
    if isinstance(data, AnnData):
        if unspliced is not None:
            raise ValueError(
                "unspliced must be None when data is an AnnData; put the "
                "unspliced counts in a layer and select it via unspliced_key")
        if spliced_key == unspliced_key:
            raise ValueError("spliced_key and unspliced_key must differ")
        missing = [key for key in (spliced_key, unspliced_key)
                   if key not in data.layers]
        if missing:
            raise ValueError(
                "AnnData is missing required layer(s) "
                f"{missing}; available layers: {list(data.layers.keys())}. "
                "burst_velo needs raw spliced and unspliced counts.")
        spliced = _as_csr(data.layers[spliced_key],
                          f"layers[{spliced_key!r}]")
        unspliced_mat = _as_csr(data.layers[unspliced_key],
                                f"layers[{unspliced_key!r}]")
        if spliced.shape != unspliced_mat.shape:
            raise ValueError(
                "spliced and unspliced layers must have the same shape "
                f"(cells x genes); got {spliced.shape} and "
                f"{unspliced_mat.shape}")
        n_cells, n_genes = spliced.shape
        obs_index = make_index_unique(
            pd.Index([str(x) for x in data.obs_names]))
        var_index = make_index_unique(
            pd.Index([str(x) for x in data.var_names]))
        # The optional overrides are only used for matrix input, but a
        # transposed-looking length is still reported rather than ignored.
        if var_names is not None:
            _check_name_vector(var_names, "var_names", n_genes, n_cells,
                               "cell")
        if obs_names is not None:
            _check_name_vector(obs_names, "obs_names", n_cells, n_genes,
                               "gene")
        return spliced, unspliced_mat, obs_index, var_index

    if unspliced is None:
        raise ValueError(
            "unspliced is required when data is a count matrix "
            "(cells x genes)")
    spliced = _as_csr(data, "data")
    unspliced_mat = _as_csr(unspliced, "unspliced")
    if spliced.shape != unspliced_mat.shape:
        raise ValueError(
            "data and unspliced must have the same shape (cells x genes); "
            f"got {spliced.shape} and {unspliced_mat.shape}")
    n_cells, n_genes = spliced.shape

    if var_names is None:
        var_index = pd.Index([f"gene_{i}" for i in range(n_genes)])
    else:
        var_index = make_index_unique(
            _check_name_vector(var_names, "var_names", n_genes, n_cells,
                               "cell"))
    if obs_names is None:
        obs_index = pd.Index([f"cell_{i}" for i in range(n_cells)])
    else:
        obs_index = make_index_unique(
            _check_name_vector(obs_names, "obs_names", n_cells, n_genes,
                               "gene"))
    return spliced, unspliced_mat, obs_index, var_index


def _cell_totals(spliced, unspliced):
    """Per-cell spliced + unspliced totals (float64)."""
    return (np.asarray(spliced.sum(axis=1)).ravel().astype(np.float64)
            + np.asarray(unspliced.sum(axis=1)).ravel().astype(np.float64))


def _validate_library_size(library_size, n_cells):
    """Validate an explicit per-cell library size."""
    if sp.issparse(library_size):
        raise TypeError("library_size must be a 1-D array, not sparse")
    lib = np.asarray(library_size, dtype=np.float64).ravel()
    if lib.size != n_cells:
        raise ValueError(
            f"library_size has length {lib.size}, expected n_cells="
            f"{n_cells}")
    if not np.isfinite(lib).all():
        raise ValueError("library_size contains non-finite values")
    bad = np.flatnonzero(lib <= 0)
    if bad.size:
        raise ValueError(
            "library_size must be positive for every cell; "
            f"first offending cells: {bad[:5].tolist()}")
    return lib


# -------------------- HVG selection / lean preprocessing --------------------
def _mt_ribo_gene_mask(var_index):
    """Boolean mask for mitochondrial and structural ribosomal genes.

    Mitochondrial genes start with ``mt-``/``mt_`` (case-insensitive).
    Ribosomal genes use the strict ``RPS/RPL/MRPS/MRPL`` + digit rule so
    kinases such as ``rps6kb1a`` are retained.
    """
    names = [str(x).lower() for x in var_index]
    mt = np.array(
        [n.startswith(("mt-", "mt_")) for n in names], dtype=bool)
    ribo = np.array(
        [re.match(r"^(rps|rpl|mrps|mrpl)\d", n) is not None
         and not re.match(r"^(rps6k|rps19bp1)", n)
         for n in names], dtype=bool)
    return mt, ribo


def _select_hvg(spliced, unspliced, n_hvg, target_sum, verbose,
                exclude_mask=None, min_shared_counts=None):
    """Select HVGs from log-normalized total counts (Seurat flavor).

    All-zero genes are filtered first.  If ``exclude_mask`` is given those
    genes are removed before HVG selection.  If ``min_shared_counts`` is
    given, genes whose shared spliced+unspliced support is below the
    threshold are removed before HVG selection (the shared-HVG convention
    used by ``nm30``/scVelo); this is separate from the velocity gate's
    ``min_shared_counts``.  If the requested ``n_hvg`` exceeds the number of
    eligible genes, all eligible genes are used and a warning is issued.
    """
    gene_total = (np.asarray(spliced.sum(axis=0)).ravel().astype(np.float64)
                  + np.asarray(unspliced.sum(axis=0)).ravel()
                  .astype(np.float64))
    expressed = gene_total > 0
    if exclude_mask is not None:
        exclude_mask = np.asarray(exclude_mask, dtype=bool)
        if exclude_mask.shape != expressed.shape:
            raise ValueError(
                "exclude_mask must have shape (n_genes,), got "
                f"{exclude_mask.shape} vs {expressed.shape}")
        n_excluded = int((expressed & exclude_mask).sum())
        expressed &= ~exclude_mask
    else:
        n_excluded = 0
    if min_shared_counts is not None:
        if sp.issparse(spliced):
            # Sparse comparison returns a sparse bool matrix; use
            # element-wise multiplication rather than ``&``, which is not
            # defined for scipy sparse arrays.
            shared_mask = spliced.copy()
            shared_mask.data[:] = 1.0
            shared_mask = shared_mask.multiply(unspliced > 0)
            shared_counts = np.asarray(
                (spliced + unspliced).multiply(shared_mask).sum(axis=0)
            ).ravel().astype(np.float64)
        else:
            shared_mask = (spliced > 0) & (unspliced > 0)
            shared_counts = np.asarray(
                (spliced + unspliced) * shared_mask).sum(axis=0)
        keep_shared = shared_counts >= int(min_shared_counts)
        n_shared_removed = int((expressed & ~keep_shared).sum())
        expressed &= keep_shared
        if verbose:
            print(f"[burst_velo] shared-count prefilter: "
                  f"{int(expressed.sum())} genes with S+U >= "
                  f"{int(min_shared_counts)}; removed {n_shared_removed}")
    n_available = int(expressed.sum())
    if n_available < 2:
        raise ValueError(
            "at least 2 expressed genes are required for HVG selection; "
            f"found {n_available} after excluding {n_excluded} MT/ribo genes")
    expressed_idx = np.flatnonzero(expressed)

    if n_hvg is None:
        select_expressed = np.ones(n_available, dtype=bool)
    elif n_hvg > n_available:
        warnings.warn(
            f"n_hvg={n_hvg} exceeds the {n_available} expressed genes; "
            "using all expressed genes.",
            UserWarning, stacklevel=3)
        select_expressed = np.ones(n_available, dtype=bool)
    elif n_hvg == n_available:
        select_expressed = np.ones(n_available, dtype=bool)
    else:
        # Keep only expressed genes in the temporary object: the dense
        # working matrices are never full-transcriptome.
        total_expr = (spliced[:, expressed_idx]
                      + unspliced[:, expressed_idx]).astype(np.float32)
        tmp = AnnData(X=total_expr.tocsr())
        sc.pp.normalize_total(tmp, target_sum=float(target_sum))
        sc.pp.log1p(tmp)
        sc.pp.highly_variable_genes(
            tmp, n_top_genes=int(n_hvg), flavor="seurat")
        select_expressed = np.asarray(
            tmp.var["highly_variable"].values, dtype=bool)
        if int(select_expressed.sum()) < 2:
            raise ValueError(
                "HVG selection produced fewer than 2 genes; the input may "
                "have too little variation. Use more cells/genes or pass "
                "n_hvg=None to keep all expressed genes.")

    hvg_mask = np.zeros(spliced.shape[1], dtype=bool)
    hvg_mask[expressed_idx] = select_expressed
    hvg_idx = np.flatnonzero(hvg_mask)
    if verbose:
        print(f"[burst_velo] expressed genes: {n_available}; "
              f"HVGs selected: {hvg_idx.size}")
    return hvg_idx, hvg_mask, n_available


def _build_working_adata(spliced, unspliced, hvg_idx, obs_index, var_index,
                         library_size, target_sum, n_pcs, random_state,
                         verbose):
    """Build the lean HVG-only AnnData used for training, prediction and
    velocity."""
    n_cells = spliced.shape[0]
    n_vars = hvg_idx.size
    if n_cells < 4:
        raise ValueError(
            "burst_velo needs at least 4 cells to build the feature and "
            f"velocity neighbour graphs; got {n_cells}")

    spl_hvg = spliced[:, hvg_idx].tocsr().astype(np.float32)
    uns_hvg = unspliced[:, hvg_idx].tocsr().astype(np.float32)
    counts = (spl_hvg + uns_hvg).tocsr()

    # Normalize total HVG counts to the median selected-HVG library size
    # (target_sum), the same depth reference used by the model and velocity.
    row_sums = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    scale = np.zeros(n_cells, dtype=np.float64)
    np.divide(float(target_sum), row_sums, out=scale, where=row_sums > 0)
    scaled_data = (counts.data.astype(np.float32, copy=True)
                   * np.repeat(scale.astype(np.float32),
                               np.diff(counts.indptr)))
    scaled = sp.csr_matrix(
        (scaled_data, counts.indices, counts.indptr), shape=counts.shape)
    dense_expr = np.log1p(scaled.toarray()).astype(np.float32)

    var_index_hvg = var_index.take(hvg_idx)
    adata = AnnData(
        X=dense_expr,
        obs=pd.DataFrame(index=obs_index),
        var=pd.DataFrame(index=var_index_hvg),
    )
    # X and dense_expr reference the same array (the dense HVG matrix is
    # required by the feature extractor); no full-transcriptome dense copy.
    adata.layers["counts"] = counts
    adata.layers["spliced"] = spl_hvg
    adata.layers["unspliced"] = uns_hvg
    adata.layers["dense_expr"] = adata.X

    adata.obs["library_size"] = library_size.astype(np.float64)
    log_lib = np.log1p(library_size)
    log_lib_sd = float(log_lib.std())
    if log_lib_sd > 0:
        adata.obs["library_size_logz"] = (
            (log_lib - log_lib.mean()) / log_lib_sd)
    else:
        adata.obs["library_size_logz"] = np.zeros(n_cells)

    adata.var["expr_cell_pcnt"] = (
        np.asarray((counts > 0).sum(axis=0)).ravel() / n_cells)
    adata.obs["expr_gene_pcnt"] = (
        np.asarray((counts > 0).sum(axis=1)).ravel() / n_vars)
    # scVelo moments may consult this flag if a graph has to be rebuilt;
    # every gene in this working object is an HVG.
    adata.var["highly_variable"] = np.ones(n_vars, dtype=bool)

    n_pcs_eff = min(int(n_pcs), n_cells - 1, n_vars - 1)
    n_pcs_eff = max(1, n_pcs_eff)
    if n_pcs_eff < int(n_pcs):
        warnings.warn(
            f"n_pcs={n_pcs} was reduced to {n_pcs_eff} (limited by "
            f"n_cells={n_cells} and n_hvg={n_vars}).",
            UserWarning, stacklevel=3)
    sc.tl.pca(adata, n_comps=int(n_pcs_eff), svd_solver="arpack",
              random_state=random_state)
    if verbose:
        print(f"[burst_velo] working object: {n_cells} cells x {n_vars} HVGs; "
              f"PCA components: {n_pcs_eff}; target_sum: {target_sum:.6g}")
    return adata, n_pcs_eff


def _build_graphs(adata, n_neighbors, velocity_n_neighbors, random_state,
                  verbose):
    """Build exact feature (100-NN) and velocity (30-NN) neighbour graphs."""
    n_cells = adata.n_obs
    n_neighbors = int(n_neighbors)
    velocity_n_neighbors = int(velocity_n_neighbors)
    k_exact = min(max(n_neighbors, velocity_n_neighbors), n_cells - 1)
    if k_exact < 2:
        raise ValueError(
            "not enough cells for neighbour graphs (need at least 3)")
    indices_full, distances_full = exact_knn(adata.obsm["X_pca"], k_exact)

    n_neighbors_eff = min(n_neighbors, k_exact)
    n_velocity = min(velocity_n_neighbors, k_exact)
    indices = indices_full[:, :n_neighbors_eff]
    distances = distances_full[:, :n_neighbors_eff]
    idx_vel = indices_full[:, :n_velocity]
    dist_vel = distances_full[:, :n_velocity]

    # Exact 30-NN topology for UMAP/Leiden/PAGA/scVelo.  Fuzzy weights are
    # derived from the exact distances, so the neighbour search stays exact.
    adata.obsp["connectivities"] = fuzzy_connectivities_from_knn(
        idx_vel, dist_vel, n_cells)
    adata.obsp["distances"] = knn_to_csr(idx_vel, dist_vel, n_cells)
    adata.obsp["burstkin_connectivities"] = binary_connectivities_from_knn(
        idx_vel, n_cells)
    n_pcs = int(adata.obsm["X_pca"].shape[1])
    adata.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "indices": idx_vel,
        "params": {
            "n_neighbors": int(n_velocity),
            "method": "umap",          # scanpy-compatible label
            "metric": "euclidean",
            "n_pcs": n_pcs,
            "use_rep": "X_pca",
            "graph_method": "exact_brute",
        },
    }
    adata.uns["burstkin_neighbor_indices"] = idx_vel
    adata.uns["burstkin_neighbor_distances"] = dist_vel
    adata.uns["graph_method"] = "exact_brute"

    n_nm = int(min(30, n_neighbors_eff))
    if n_nm < 1:
        raise ValueError(
            "not enough non-self neighbours for neighbor_means; "
            "add cells or lower n_neighbors")
    compute_neighbor_means(adata, indices, n_neighbor=n_nm)

    adata.uns["neighbor_indices"] = indices
    adata.uns["neighbor_distances"] = distances.astype(np.float32, copy=False)
    adata.uns["feature_n_neighbors"] = int(n_neighbors_eff)
    adata.uns["feature_graph_n_neighbors"] = int(k_exact)
    adata.uns["neighbor_means_neighbors"] = n_nm
    if verbose:
        print(f"[burst_velo] exact feature graph: {n_neighbors_eff} "
              f"neighbours; exact velocity graph: {n_velocity} neighbours; "
              f"neighbor_means: {n_nm}")
    return n_neighbors_eff


# -------------------- training / prediction --------------------
def _train_options(train_kwargs, model_name, lr, max_epochs, n_genes,
                   n_cells, device, adata, verbose):
    """Resolve train kwargs and cap n_genes by the number of trainable genes."""
    options = dict(train_kwargs or {})
    for key in ("model_name", "target_sum"):
        if key in options:
            raise ValueError(
                f"{key} is controlled by burst_velo and must not be passed "
                "through train_kwargs")
    options = {
        "lr": lr, "max_epochs": max_epochs, "n_genes": n_genes,
        "n_cells": n_cells, "device": device, **options,
    }
    options["lr"] = float(options["lr"])
    if not np.isfinite(options["lr"]) or options["lr"] <= 0:
        raise ValueError("lr must be finite and positive")
    options["max_epochs"] = _positive_int(
        options["max_epochs"], "max_epochs")
    options["n_cells"] = _positive_int(options["n_cells"], "n_cells")
    options["n_genes"] = _positive_int(options["n_genes"], "n_genes")

    min_pcnt = float(options.get("min_pcnt", _DEFAULT_MIN_PCNT))
    n_trainable = int(np.sum(
        np.asarray(adata.var["expr_cell_pcnt"].values) > min_pcnt))
    if n_trainable == 0:
        raise ValueError(
            f"no HVG has expr_cell_pcnt > min_pcnt={min_pcnt}; "
            "loosen min_pcnt or select more/variable genes")
    if options["n_genes"] > n_trainable:
        if verbose:
            print(f"[burst_velo] n_genes={options['n_genes']} reduced to "
                  f"{n_trainable} (genes passing min_pcnt={min_pcnt})")
        options["n_genes"] = n_trainable

    options["model_name"] = model_name
    options["target_sum"] = None
    return options


def _dense_layer(adata, key):
    """Return a dense layer, validating its shape."""
    if key not in adata.layers:
        raise ValueError(f"predicted layer {key!r} is missing")
    arr = adata.layers[key]
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    arr = np.asarray(arr, dtype=np.float32)
    expected = (adata.n_obs, adata.n_vars)
    if arr.shape != expected:
        raise ValueError(
            f"layer {key!r} has shape {arr.shape}, expected {expected}")
    return arr


def _prepare_burst_parameters(adata, model_name):
    """Validate BP3R predictions or convert NB2D (r, b) to BP3 rates.

    NB2D uses mean ``r * b * lib / target_sum`` and variance
    ``mean + mean**2 / r``.  With ``koff = 1`` the BP3 variance coefficient
    ``koff / (kon * (kon + koff + 1))`` equals ``1 / r`` when
    ``kon = sqrt(1 + r) - 1``; ``ksyn = r * b / pon`` then matches the NB2D
    mean for ``pon = kon / (kon + koff)``.
    """
    if model_name == "NB2D":
        r = _dense_layer(adata, "r")
        b = _dense_layer(adata, "b")
        for name, arr in (("r", r), ("b", b)):
            if not np.isfinite(arr).all():
                n_bad = int((~np.isfinite(arr)).sum())
                raise ValueError(
                    f"non-finite NB2D {name} predictions ({n_bad} entries); "
                    "check training convergence and input counts")
            np.clip(arr, 0.0, None, out=arr)
        adata.layers["r"] = r
        adata.layers["b"] = b

        kon = np.sqrt(1.0 + r) - 1.0
        koff = np.ones_like(kon, dtype=np.float32)
        pon = kon / (kon + koff)
        ksyn = np.divide(r * b, np.maximum(pon, _EPS)).astype(np.float32)
        for name, arr in (("kon", kon), ("koff", koff), ("ksyn", ksyn)):
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"non-finite {name} produced from NB2D parameters")
            adata.layers[name] = np.asarray(arr, dtype=np.float32)
        return

    if model_name == "BP3R":
        for key in ("kon", "koff", "ksyn"):
            arr = _dense_layer(adata, key)
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"non-finite BP3R {key} predictions; check training "
                    "convergence and input counts")
            if np.any(arr < 0):
                raise ValueError(f"negative BP3R {key} predictions")
            adata.layers[key] = arr
        return

    raise RuntimeError(
        f"unsupported trained model {model_name!r}; expected BP3R or NB2D")


# -------------------- UMAP / clustering / scVelo integration --------------------
def _bool_option(value, name):
    """Validate a boolean option (numeric 0/1 is rejected)."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}")
    return bool(value)


def _positive_float(value, name):
    """Validate a finite positive float."""
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number; got {value!r}") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive; got {value}")
    return value


def _resolve_resolutions(leiden_resolution, leiden_resolutions):
    """Return the base resolution and a de-duplicated list of extra ones."""
    base = _positive_float(leiden_resolution, "leiden_resolution")
    if leiden_resolutions is None:
        return base, []
    if isinstance(leiden_resolutions, (str, bytes)):
        raise TypeError("leiden_resolutions must be a sequence of numbers")
    try:
        values = list(leiden_resolutions)
    except TypeError as exc:
        raise TypeError(
            "leiden_resolutions must be a sequence of numbers") from exc
    extra = []
    for value in values:
        res = _positive_float(value, "leiden_resolutions entries")
        if np.isclose(res, base):
            continue
        if any(np.isclose(res, other) for other in extra):
            continue
        extra.append(res)
    return base, extra


def _run_leiden(adata, resolution, key_added, random_state):
    """Run Leiden on the stored neighbour graph and write a categorical column."""
    try:
        sc.tl.leiden(
            adata, resolution=float(resolution), key_added=key_added,
            flavor="igraph", n_iterations=2, random_state=random_state)
    except (ImportError, TypeError):
        # Older scanpy versions / installations without python-igraph fall
        # back to the default leidenalg backend.
        sc.tl.leiden(
            adata, resolution=float(resolution), key_added=key_added,
            random_state=random_state)
    if key_added not in adata.obs:
        raise RuntimeError(
            f"Leiden clustering did not create obs[{key_added!r}]")
    adata.obs[key_added] = adata.obs[key_added].astype("category")


def _ensure_moments(adata, n_pcs, n_neighbors, verbose):
    """Make sure the scVelo moments ``Ms``/``Mu`` are stored as layers.

    :func:`burstkin.velocity.compute_burst_velocity` already runs
    :func:`burstkin.velocity.run_moments`, which writes both layers.  This
    guard covers future call paths where the velocity step is replaced, and
    keeps the returned object directly usable by
    ``scvelo.tl.velocity_graph`` (which reads ``Ms`` by default).
    """
    if "Ms" in adata.layers and "Mu" in adata.layers:
        return
    uns_s, spl_s = run_moments(
        adata, n_pcs=int(n_pcs), n_neighbors=int(n_neighbors))
    adata.layers["Mu"] = np.asarray(uns_s, dtype=np.float32)
    adata.layers["Ms"] = np.asarray(spl_s, dtype=np.float32)
    if verbose:
        print("[burst_velo] stored Ms/Mu moments for scVelo")


def _fallback_velocity_graph(adata):
    """Local cosine velocity graph on the existing kNN edges.

    Used when scVelo is unavailable or cannot build the graph (for example
    when no velocity genes were selected).  For every kNN connectivity edge
    ``(i, j)`` the weight is the cosine similarity between the velocity
    vectors of cells ``i`` and ``j``, restricted to ``velocity_genes``.
    Positive and negative parts are stored separately, mirroring scVelo's
    ``velocity_graph`` / ``velocity_graph_neg`` convention.
    """
    n_obs = adata.n_obs
    empty = sp.csr_matrix((n_obs, n_obs), dtype=np.float32)
    if "connectivities" not in adata.obsp:
        adata.uns["velocity_graph"] = empty
        adata.uns["velocity_graph_neg"] = empty.copy()
        return
    vgenes = np.flatnonzero(
        np.asarray(adata.var["velocity_genes"].values, dtype=bool))
    if vgenes.size == 0:
        adata.uns["velocity_graph"] = empty
        adata.uns["velocity_graph_neg"] = empty.copy()
        return

    conn = sp.csr_matrix(adata.obsp["connectivities"], dtype=np.float64)
    velocities = np.asarray(adata.layers["velocity"], dtype=np.float64)
    velocities = velocities[:, vgenes]
    velocities = np.nan_to_num(
        velocities, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(velocities, axis=1)
    normalised = np.divide(
        velocities, norms[:, None],
        out=np.zeros_like(velocities), where=norms[:, None] > 0)

    coo = conn.tocoo()
    keep = (coo.row != coo.col) & (coo.data != 0)
    rows = coo.row[keep]
    cols = coo.col[keep]
    cos = np.einsum("ij,ij->i", normalised[rows], normalised[cols])
    cos = np.clip(cos, -1.0, 1.0)
    pos = sp.csr_matrix(
        (np.maximum(cos, 0.0), (rows, cols)), shape=(n_obs, n_obs))
    neg = sp.csr_matrix(
        (np.maximum(-cos, 0.0), (rows, cols)), shape=(n_obs, n_obs))
    adata.uns["velocity_graph"] = pos.astype(np.float32)
    adata.uns["velocity_graph_neg"] = neg.astype(np.float32)


def _fallback_velocity_embedding(adata, embedding_key="X_umap"):
    """Project velocity onto an embedding with a local cosine projection.

    For cell ``i`` and its kNN neighbours ``j`` the gene-space displacement is
    ``d_ij = Ms[j] - Ms[i]`` and the local transition weight is::

        w_ij = connectivity(i, j) * max(cos(v_i, d_ij), 0)

    The embedded velocity is the ``w``-weighted mean of the unit embedding
    displacements ``(x_j - x_i) / ||x_j - x_i||``::

        v_emb[i] = sum_j w_ij * unit(x_j - x_i) / sum_j w_ij

    Only neighbours whose expression change aligns with the velocity vector
    contribute; cells without such neighbours (or without velocity genes) get
    a zero vector.  This is a lightweight stand-in for scVelo's transition
    matrix projection and preserves the direction information that
    :func:`burstkin.cross_boundary_correctness` scores.
    """
    if embedding_key not in adata.obsm:
        raise ValueError(
            f"{embedding_key} is required to compute velocity_umap")
    if "connectivities" not in adata.obsp:
        raise ValueError(
            "obsp['connectivities'] is required to compute velocity_umap")
    emb = np.asarray(adata.obsm[embedding_key], dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] != adata.n_obs:
        raise ValueError(
            f"{embedding_key} has shape {emb.shape}, expected "
            f"({adata.n_obs}, n_components)")
    if not np.isfinite(emb).all():
        raise ValueError(f"{embedding_key} contains non-finite values")

    v_emb = np.zeros((adata.n_obs, emb.shape[1]), dtype=np.float64)
    vgenes = np.flatnonzero(
        np.asarray(adata.var["velocity_genes"].values, dtype=bool))
    if vgenes.size == 0:
        adata.obsm["velocity_umap"] = v_emb.astype(np.float32)
        return

    velocities = np.asarray(adata.layers["velocity"], dtype=np.float64)
    velocities = velocities[:, vgenes]
    velocities = np.nan_to_num(
        velocities, nan=0.0, posinf=0.0, neginf=0.0)
    v_norm = np.linalg.norm(velocities, axis=1)

    if "Ms" in adata.layers:
        ms = adata.layers["Ms"]
        if hasattr(ms, "toarray"):
            ms = ms.toarray()
        expr = np.asarray(ms, dtype=np.float64)[:, vgenes]
    else:
        expr = np.asarray(
            _dense_layer(adata, "dense_expr"), dtype=np.float64)[:, vgenes]
    expr = np.nan_to_num(expr, nan=0.0, posinf=0.0, neginf=0.0)

    conn = sp.csr_matrix(adata.obsp["connectivities"], dtype=np.float64)
    for i in range(adata.n_obs):
        lo, hi = conn.indptr[i], conn.indptr[i + 1]
        if hi <= lo:
            continue
        neighbours = conn.indices[lo:hi]
        weights = conn.data[lo:hi]
        keep = neighbours != i
        neighbours, weights = neighbours[keep], weights[keep]
        if neighbours.size == 0:
            continue

        delta = expr[neighbours] - expr[i]
        d_norm = np.linalg.norm(delta, axis=1)
        denom = d_norm * v_norm[i]
        cos = np.zeros(neighbours.size, dtype=np.float64)
        valid = denom > 0
        cos[valid] = (delta[valid] @ velocities[i]) / denom[valid]
        w = weights * np.maximum(cos, 0.0)
        total = float(w.sum())
        if total <= 0:
            continue

        displacement = emb[neighbours] - emb[i]
        disp_norm = np.linalg.norm(displacement, axis=1)
        disp_norm[disp_norm == 0] = 1.0
        unit = displacement / disp_norm[:, None]
        v_emb[i] = (w @ unit) / total

    adata.obsm["velocity_umap"] = v_emb.astype(np.float32)


def _compute_velocity_graph(adata, n_neighbors, verbose):
    """Try scVelo's velocity graph, falling back to a local cosine graph."""
    n_obs = adata.n_obs
    try:
        import scvelo as scv
        scv.tl.velocity_graph(
            adata, vkey="velocity", n_neighbors=int(n_neighbors),
            show_progress_bar=False)
        graph = adata.uns.get("velocity_graph", None)
        if graph is None:
            raise RuntimeError("scVelo did not write uns['velocity_graph']")
        graph = sp.csr_matrix(graph)
        if graph.shape != (n_obs, n_obs):
            raise RuntimeError(
                f"scVelo velocity graph has shape {graph.shape}")
        if not np.isfinite(graph.data).all():
            raise RuntimeError("scVelo velocity graph is non-finite")
        graph_neg = adata.uns.get("velocity_graph_neg", None)
        graph_neg = (sp.csr_matrix(graph_neg) if graph_neg is not None
                     else sp.csr_matrix((n_obs, n_obs), dtype=np.float32))
        if graph_neg.shape != (n_obs, n_obs):
            raise RuntimeError(
                f"scVelo negative velocity graph has shape {graph_neg.shape}")
        if not np.isfinite(graph_neg.data).all():
            raise RuntimeError("scVelo negative velocity graph is non-finite")
        adata.uns["velocity_graph"] = graph.astype(np.float32)
        adata.uns["velocity_graph_neg"] = graph_neg.astype(np.float32)
        return "scvelo"
    except Exception as exc:
        if verbose:
            print(f"[burst_velo] scVelo velocity graph unavailable "
                  f"({type(exc).__name__}: {exc}); using a local cosine "
                  "projection on the kNN graph")
        _fallback_velocity_graph(adata)
        return "local_projection"


def _compute_velocity_embedding(adata, verbose):
    """Try scVelo's UMAP velocity embedding, falling back to local projection."""
    try:
        import scvelo as scv
        scv.tl.velocity_embedding(adata, basis="umap", vkey="velocity")
        emb = adata.obsm.get("velocity_umap", None)
        if emb is None:
            raise RuntimeError("scVelo did not write obsm['velocity_umap']")
        emb = np.asarray(emb, dtype=np.float64)
        n_components = np.asarray(adata.obsm["X_umap"]).shape[1]
        if emb.shape != (adata.n_obs, n_components):
            raise RuntimeError(
                f"scVelo velocity_umap has shape {emb.shape}, expected "
                f"({adata.n_obs}, {n_components})")
        if not np.isfinite(emb).all():
            raise RuntimeError("scVelo velocity_umap is non-finite")
        adata.obsm["velocity_umap"] = emb.astype(np.float32)
        return "scvelo"
    except Exception as exc:
        if verbose:
            print(f"[burst_velo] scVelo velocity embedding unavailable "
                  f"({type(exc).__name__}: {exc}); using local kNN "
                  "projection")
        _fallback_velocity_embedding(adata)
        return "local_projection"


# -------------------- public entry point --------------------
def burst_velo(
    data,
    unspliced=None,
    *,
    spliced_key="spliced",
    unspliced_key="unspliced",
    var_names=None,
    obs_names=None,
    n_pcs=50,
    n_hvg=3000,
    min_shared_counts=20,
    hvg_min_shared_counts=None,
    exclude_mt_ribo=True,
    model="NB2D",
    max_genes=700,
    libsize_correction=True,
    n_neighbors=100,
    velocity_n_neighbors=30,
    max_epochs=600,
    lr=3e-3,
    n_genes=200,
    n_cells=200,
    random_state=0,
    device=None,
    library_size=None,
    compute_umap=True,
    compute_clusters=True,
    leiden_resolution=1.0,
    leiden_resolutions=None,
    return_model=False,
    train_kwargs=None,
    predict_kwargs=None,
    velocity_kwargs=None,
    verbose=True,
):
    """Run the complete HVG-only burst-velocity pipeline.

    Parameters
    ----------
    data : AnnData or array-like
        Either an :class:`~anndata.AnnData` whose layers hold raw spliced and
        unspliced counts, or a raw spliced count matrix of shape
        ``(n_cells, n_genes)`` (sparse or dense).
    unspliced : array-like, optional
        Raw unspliced count matrix, required when ``data`` is a matrix and
        forbidden when ``data`` is an AnnData.
    spliced_key, unspliced_key : str
        Layer names for AnnData input.  The output always contains the
        standard ``spliced``/``unspliced`` layers (plus aliases when custom
        keys are used).
    var_names, obs_names : sequence of str, optional
        Gene and cell names for matrix input.  Defaults are stable
        ``gene_<i>`` / ``cell_<i>`` names.  They are validated against the
        other axis to catch genes x cells orientation.  For AnnData input
        they are only validated, not applied.
    n_pcs : int, default 50
        Number of PCA components (capped by ``n_cells - 1`` and
        ``n_hvg - 1``).
    n_hvg : int or None, default 3000
        Number of highly variable genes selected on log-normalized total
        counts (spliced + unspliced, Seurat flavor).  All-zero genes are
        excluded first.  ``None`` keeps all expressed genes.
    min_shared_counts : int or None, default 20
        Minimum shared spliced+unspliced counts for a HVG to be eligible as
        a velocity gene.  This is applied in the
        :func:`burstkin.velocity.compute_burst_velocity` gate, not during
        HVG selection.  Shared counts are summed only in cells where both
        layers are positive.  ``0`` or ``None`` disables this filter.
    hvg_min_shared_counts : int or None, default None
        If set, also filter genes by shared spliced+unspliced support
        *before* HVG selection.  This produces a shared-HVG universe (genes
        with shared counts >= the threshold compete for the ``n_hvg``
        slots) instead of selecting HVGs on total expression and applying
        the shared-count filter only in the velocity gate.  The gate's
        ``min_shared_counts`` still applies afterwards.  ``None`` keeps the
        expression-only HVG selection used by earlier versions.
    exclude_mt_ribo : bool, default True
        Remove mitochondrial genes (``mt-``/``mt_`` prefix) and structural
        ribosomal genes (strict ``RPS/RPL/MRPS/MRPL`` + digit rule) from the
        gene universe before HVG selection.
    model : {"NB2D", "BP3R"}, default "NB2D"
        Public burst model passed to :func:`burstkin.train`.
    max_genes : int or None, default 700
        Maximum number of velocity genes retained by
        :func:`burstkin.velocity.compute_burst_velocity`.  ``None`` means no
        cap beyond the HVG universe.
    libsize_correction : bool, default True
        Remove the per-gene linear component of each selected gene's velocity
        explained by standardized log library size before field smoothing.
        Gene selection (R²/gamma/shared-count gate and the ``max_genes`` cap)
        is unchanged.  See
        :func:`burstkin.velocity.compute_burst_velocity`.
    n_neighbors : int, default 100
        Neighbours in the **exact** feature graph used for training features.
    velocity_n_neighbors : int, default 30
        Neighbours in the exact 30-NN graph used for ``neighbor_means``,
        scVelo moments, burst velocity, UMAP and Leiden.  The first
        ``velocity_n_neighbors`` entries of the same exact kNN list are
        stored in ``uns['burstkin_neighbor_indices']`` and
        ``obsp['burstkin_connectivities']``; scanpy/scVelo-compatible fuzzy
        connectivities are derived from these exact edges.
    max_epochs : int, default 600
        Training budget passed to :func:`burstkin.train`.
    lr : float, default 3e-3
        Adam learning rate.
    n_genes, n_cells : int
        Batch size (genes x cells per training step).
    random_state : int, default 0
        Seed for PCA, neighbour graphs, sampling and training.
    device : str, optional
        Training device (``"cuda"`` / ``"cpu"``); auto-detected when None.
    library_size : array-like, optional
        Per-cell library size used as the model depth factor.  When None it
        is computed from the *selected HVG counts* as
        ``spliced.sum(1) + unspliced.sum(1)`` after HVG selection, matching
        the total-median moments and the velocity null.  An explicit vector
        is used as given; supply it on the same selected-HVG scale unless
        you deliberately want a different depth reference.
    compute_umap : bool, default True
        Compute ``obsm['X_umap']`` and, after the velocity step, the UMAP
        velocity embedding ``obsm['velocity_umap']``.  Set to False to skip
        both (Leiden clustering can still run on the neighbour graph).
    compute_clusters : bool, default True
        Run Leiden clustering and store ``obs['leiden']`` plus the
        ``obs['clusters']`` alias.
    leiden_resolution : float, default 1.0
        Resolution for the default ``obs['leiden']`` clustering.
    leiden_resolutions : sequence of float, optional
        Extra resolutions.  Each is stored as ``obs['leiden_res_<value>']``;
        the value equal to ``leiden_resolution`` is skipped.  Requires
        ``compute_clusters=True``.
    return_model : bool, default False
        Return ``(adata, model)`` instead of only ``adata``.
    train_kwargs, predict_kwargs, velocity_kwargs : dict, optional
        Extra keyword arguments for :func:`burstkin.train`,
        :func:`burstkin.predict` and
        :func:`burstkin.velocity.compute_burst_velocity`.  ``model_name``,
        ``target_sum`` and ``all_genes`` (train/predict) and ``hvg_mask``,
        ``n_neighbors``, ``n_pcs``/``max_genes`` (velocity) are managed by
        this wrapper and cannot be overridden.
    verbose : bool, default True
        Print pipeline progress.

    Returns
    -------
    adata : AnnData
        HVG-restricted object with raw ``counts``, ``spliced`` and
        ``unspliced`` layers, burst parameters, ``layers['velocity']``,
        scVelo moments (``layers['Ms']``/``layers['Mu']``),
        ``obs['velocity']``, ``obsm['X_pca']``, ``obsm['X_umap']``,
        ``obsm['velocity_umap']``, ``obs['leiden']``/``obs['clusters']``,
        ``obsp['connectivities']``/``obsp['distances']``,
        ``uns['velocity_graph']`` and ``velocity_*`` var fields.  Selected
        velocity genes are corrected for log library size by default
        (``libsize_correction=True``); ``var['velocity_lib_r2']`` records the
        fraction of each gene's velocity variance explained by log library
        size.  Metadata live in ``uns['burst_velo']``; the full-gene mapping is stored in
        ``uns['burst_velo_full_var_names']`` and
        ``uns['burst_velo_hvg_mask']``.

        The velocity graph and embedding come from scVelo when it succeeds
        and otherwise from a local kNN projection; the method used is recorded
        in ``uns['burst_velo']['velocity_graph_method']`` and
        ``uns['burst_velo']['velocity_embedding_method']``.
    model : sckModel
        Only returned when ``return_model=True``.

    Notes
    -----
    PAGA is intentionally left to the caller (there is no ``compute_paga``
    option).  See the module docstring for PAGA-on-all-clusters,
    PAGA-on-a-cluster-subset and full-graph-context snippets.
    """
    warnings.warn(
        "burst_velo is deprecated and will be removed; use "
        "burstkin.build_graph + burstkin.train + burstkin.predict + "
        "burstkin.burst_velocity.",
        DeprecationWarning, stacklevel=2)
    start = time.perf_counter()
    if not isinstance(spliced_key, str) or not isinstance(unspliced_key, str):
        raise TypeError("spliced_key and unspliced_key must be strings")
    n_pcs = _positive_int(n_pcs, "n_pcs")
    requested_hvg = _optional_positive_int(n_hvg, "n_hvg")
    if min_shared_counts is not None:
        if not _is_int(min_shared_counts):
            raise TypeError("min_shared_counts must be an integer or None")
        if int(min_shared_counts) < 0:
            raise ValueError("min_shared_counts must be >= 0 or None")
        min_shared_counts = int(min_shared_counts)
    if hvg_min_shared_counts is not None:
        if not _is_int(hvg_min_shared_counts):
            raise TypeError(
                "hvg_min_shared_counts must be an integer or None")
        if int(hvg_min_shared_counts) < 0:
            raise ValueError(
                "hvg_min_shared_counts must be >= 0 or None")
        hvg_min_shared_counts = int(hvg_min_shared_counts)
    exclude_mt_ribo = _bool_option(exclude_mt_ribo, "exclude_mt_ribo")
    requested_max_genes = _optional_positive_int(max_genes, "max_genes")
    libsize_correction = _bool_option(
        libsize_correction, "libsize_correction")
    n_neighbors = _positive_int(n_neighbors, "n_neighbors")
    velocity_n_neighbors = _positive_int(
        velocity_n_neighbors, "velocity_n_neighbors")
    max_epochs = _positive_int(max_epochs, "max_epochs")
    n_genes = _positive_int(n_genes, "n_genes")
    n_cells = _positive_int(n_cells, "n_cells")
    lr = float(lr)
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if not _is_int(random_state):
        raise TypeError("random_state must be an integer")
    random_state = int(random_state)
    compute_umap = _bool_option(compute_umap, "compute_umap")
    compute_clusters = _bool_option(compute_clusters, "compute_clusters")
    leiden_resolution, extra_resolutions = _resolve_resolutions(
        leiden_resolution, leiden_resolutions)
    if extra_resolutions and not compute_clusters:
        raise ValueError(
            "leiden_resolutions requires compute_clusters=True")
    for name, kw in (("train_kwargs", train_kwargs),
                     ("predict_kwargs", predict_kwargs),
                     ("velocity_kwargs", velocity_kwargs)):
        if kw is not None and not isinstance(kw, dict):
            raise TypeError(f"{name} must be a dict or None")

    set_global_seed(random_state)

    spliced, unspliced_mat, obs_index, var_index = _resolve_input(
        data, unspliced, spliced_key, unspliced_key, var_names, obs_names)
    full_n_cells, full_n_genes = spliced.shape
    # A kNN graph cannot have more neighbours than other cells.  Cap the two
    # graph sizes (the default n_neighbors=100 otherwise fails on tiny
    # datasets) and report the reduction to the caller.
    if n_neighbors > full_n_cells - 1:
        warnings.warn(
            f"n_neighbors={n_neighbors} exceeds n_cells-1="
            f"{full_n_cells - 1}; using {full_n_cells - 1}.",
            UserWarning, stacklevel=2)
        n_neighbors = full_n_cells - 1
    if velocity_n_neighbors > full_n_cells - 1:
        warnings.warn(
            f"velocity_n_neighbors={velocity_n_neighbors} exceeds "
            f"n_cells-1={full_n_cells - 1}; using {full_n_cells - 1}.",
            UserWarning, stacklevel=2)
        velocity_n_neighbors = full_n_cells - 1
    if n_cells > full_n_cells:
        # sample with replacement is supported, but flag obviously wrong use
        if verbose:
            print(f"[burst_velo] n_cells={n_cells} > n_obs={full_n_cells}; "
                  "cells are sampled with replacement")
    if library_size is not None:
        library_size = _validate_library_size(library_size, full_n_cells)
    # Full-input totals are used only to normalise counts for HVG selection.
    full_totals = _cell_totals(spliced, unspliced_mat)
    if not np.isfinite(full_totals).all():
        raise ValueError("computed full-input totals contain non-finite values")
    zero = np.flatnonzero(full_totals <= 0)
    if zero.size:
        raise ValueError(
            "all-zero cells found (spliced + unspliced total is 0); "
            f"first offending cells: {zero[:5].tolist()}")
    hvg_select_target = float(np.median(full_totals))
    if not np.isfinite(hvg_select_target) or hvg_select_target <= 0:
        raise ValueError(
            "median(full-input total counts) must be finite and positive")

    mt_mask, ribo_mask = _mt_ribo_gene_mask(var_index)
    excluded_mask = (mt_mask | ribo_mask) if exclude_mt_ribo else None
    n_mt_genes = int(mt_mask.sum())
    n_ribo_genes = int(ribo_mask.sum())

    if verbose:
        print(f"[burst_velo] input: {full_n_cells} cells x "
              f"{full_n_genes} genes; model: {model}; "
              f"full-input median counts: {hvg_select_target:.6g}")
        if exclude_mt_ribo:
            print(f"[burst_velo] removing {n_mt_genes} MT and "
                  f"{n_ribo_genes} ribosomal genes before HVG selection")

    hvg_idx, hvg_mask, n_available = _select_hvg(
        spliced, unspliced_mat, requested_hvg, hvg_select_target, verbose,
        exclude_mask=excluded_mask,
        min_shared_counts=hvg_min_shared_counts)
    hvg_genes = [str(x) for x in var_index.take(hvg_idx)]

    # Depth reference: the transcriptome the model actually sees is the
    # selected HVG universe, so the default library size is the per-cell
    # spliced+unspliced total over those genes.  This matches the
    # total-median moments (T = sum of HVG counts) and the velocity null.
    if library_size is None:
        library_size = _cell_totals(
            spliced[:, hvg_idx], unspliced_mat[:, hvg_idx])
        if not np.isfinite(library_size).all():
            raise ValueError(
                "computed HVG library_size contains non-finite values")
        zero = np.flatnonzero(library_size <= 0)
        if zero.size:
            raise ValueError(
                "cells with zero spliced + unspliced counts in the selected "
                "HVGs found; these cells carry counts only outside the HVG "
                "universe. Increase n_hvg, or exclude them before calling "
                "burst_velo; first offending cells: "
                f"{zero[:5].tolist()}")
    else:
        library_size = np.asarray(library_size, dtype=np.float64)
    target_sum = float(np.median(library_size))
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError(
            "median(library_size) must be finite and positive")
    if verbose:
        print(f"[burst_velo] library_size: median selected-HVG S+U total = "
              f"{target_sum:.6g}")

    adata, n_pcs_eff = _build_working_adata(
        spliced, unspliced_mat, hvg_idx, obs_index, var_index,
        library_size, target_sum, n_pcs, random_state, verbose)
    if spliced_key != "spliced":
        adata.layers[spliced_key] = adata.layers["spliced"]
    if unspliced_key != "unspliced":
        adata.layers[unspliced_key] = adata.layers["unspliced"]

    feature_n_neighbors = _build_graphs(
        adata, n_neighbors, velocity_n_neighbors, random_state, verbose)

    train_options = _train_options(
        train_kwargs, model, lr, max_epochs, n_genes, n_cells, device,
        adata, verbose)
    if verbose:
        print("[burst_velo] training ...")
    model_obj = _train(adata, **train_options)
    model_name = str(getattr(model_obj, "name", model))

    predict_options = dict(predict_kwargs or {})
    if "all_genes" in predict_options:
        raise ValueError(
            "burst_velo predicts all HVGs; all_genes must not be passed "
            "through predict_kwargs")
    if verbose:
        print("[burst_velo] predicting burst parameters ...")
    adata = _predict(adata, model_obj, **predict_options)
    _prepare_burst_parameters(adata, model_name)

    velocity_options = dict(velocity_kwargs or {})
    managed_velocity = {
        "hvg_mask": "the velocity candidate universe is fixed to the HVG "
                    "working object",
        "n_neighbors": "the velocity graph size is fixed by "
                       "velocity_n_neighbors",
        "n_pcs": "the PCA space is fixed by n_pcs",
        "max_genes": "the velocity gene cap is fixed by max_genes",
        "min_shared_counts": "the velocity shared-count filter is fixed by "
                              "the wrapper argument",
        "libsize_correction": "the velocity library-size correction is fixed "
                              "by the wrapper argument",
    }
    for key, reason in managed_velocity.items():
        if key in velocity_options:
            raise ValueError(
                f"{key} is managed by burst_velo and must not be passed "
                f"through velocity_kwargs ({reason})")
    velocity_options["n_neighbors"] = int(velocity_n_neighbors)
    velocity_options["n_pcs"] = int(n_pcs_eff)
    velocity_options["max_genes"] = (
        int(adata.n_vars) if requested_max_genes is None
        else int(requested_max_genes))
    velocity_options["min_shared_counts"] = min_shared_counts
    velocity_options["libsize_correction"] = libsize_correction
    velocity_options.setdefault("field_smooth_w", 0.5)
    velocity_options.setdefault("verbose", bool(verbose))
    velocity_options["spliced_key"] = "spliced"
    velocity_options["unspliced_key"] = "unspliced"
    velocity_options["hvg_mask"] = np.ones(adata.n_vars, dtype=bool)

    if verbose:
        print("[burst_velo] computing burst velocity ...")
    adata = compute_burst_velocity(adata, **velocity_options)

    # Ms/Mu are written by run_moments inside compute_burst_velocity; make
    # sure they are present because scVelo's velocity graph reads Ms.
    _ensure_moments(adata, n_pcs_eff, velocity_n_neighbors, verbose)

    if compute_umap:
        sc.tl.umap(adata, random_state=random_state)
        if verbose:
            print("[burst_velo] UMAP: "
                  f"{adata.obsm['X_umap'].shape[1]} components")

    leiden_columns = []
    if compute_clusters:
        _run_leiden(adata, leiden_resolution, "leiden", random_state)
        adata.obs["clusters"] = adata.obs["leiden"].copy()
        leiden_columns = ["leiden", "clusters"]
        for res in extra_resolutions:
            key = f"leiden_res_{res:g}"
            _run_leiden(adata, res, key, random_state)
            leiden_columns.append(key)
        if verbose:
            print("[burst_velo] Leiden resolution "
                  f"{leiden_resolution:g}: "
                  f"{adata.obs['leiden'].nunique()} clusters")

    # scVelo-compatible velocity graph and UMAP embedding.  Both are
    # attempted after burst velocity; the local projection fallback is
    # documented in the helper docstrings.
    velocity_graph_method = _compute_velocity_graph(
        adata, velocity_n_neighbors, verbose)
    velocity_embedding_method = None
    if compute_umap:
        velocity_embedding_method = _compute_velocity_embedding(adata, verbose)

    elapsed = float(time.perf_counter() - start)
    n_clusters = (int(adata.obs["leiden"].nunique())
                  if compute_clusters else None)
    adata.uns["burst_velo"] = {
        "model": model_name,
        "n_pcs": int(n_pcs_eff),
        "n_pcs_requested": int(n_pcs),
        "n_hvg": requested_hvg,
        "n_hvg_requested": requested_hvg,
        "n_hvg_selected": int(hvg_idx.size),
        "n_genes_expressed": int(n_available),
        "min_shared_counts": (None if min_shared_counts is None
                              else int(min_shared_counts)),
        "hvg_min_shared_counts": (
            None if hvg_min_shared_counts is None
            else int(hvg_min_shared_counts)),
        "libsize_correction": bool(libsize_correction),
        "exclude_mt_ribo": bool(exclude_mt_ribo),
        "n_mt_genes_removed": int(n_mt_genes) if exclude_mt_ribo else 0,
        "n_ribo_genes_removed": int(n_ribo_genes) if exclude_mt_ribo else 0,
        "max_genes": requested_max_genes,
        "max_genes_effective": int(velocity_options["max_genes"]),
        "max_epochs": int(train_options["max_epochs"]),
        "n_genes": int(train_options["n_genes"]),
        "n_cells": int(train_options["n_cells"]),
        "n_neighbors": int(feature_n_neighbors),
        "velocity_n_neighbors": int(velocity_n_neighbors),
        "compute_umap": compute_umap,
        "compute_clusters": compute_clusters,
        "leiden_resolution": float(leiden_resolution),
        "leiden_resolutions": [float(r) for r in extra_resolutions],
        "leiden_columns": list(leiden_columns),
        "n_clusters": n_clusters,
        "velocity_graph_method": velocity_graph_method,
        "velocity_embedding_method": velocity_embedding_method,
        "target_sum": float(adata.uns["burstkin_target_sum"]),
        "input_shape": [int(full_n_cells), int(full_n_genes)],
        "hvg_names": hvg_genes,
        "random_state": int(random_state),
        "elapsed_seconds": elapsed,
    }
    adata.uns["burst_velo_full_var_names"] = np.asarray(
        [str(x) for x in var_index], dtype=str)
    adata.uns["burst_velo_hvg_mask"] = hvg_mask.copy()

    if verbose:
        print(f"[burst_velo] done in {elapsed:.1f}s; output: "
              f"{adata.n_obs} cells x {adata.n_vars} HVGs; velocity genes: "
              f"{int(adata.var['velocity_genes'].sum())}; velocity graph: "
              f"{velocity_graph_method}")
    if return_model:
        return adata, model_obj
    return adata
