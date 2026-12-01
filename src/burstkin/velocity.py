# -*- coding: utf-8 -*-
"""Burst velocity inference.

Compute per-gene velocity from fitted burst parameters (NB2D r/b or BP3R
kon/koff/ksyn) and kNN-smoothed spliced/unspliced counts, then select velocity
genes by detection/shared-count gates plus cross-scale determinability R² and
gamma criteria, and write per-cell velocity and a direction-coherence metric.

Covers only the steps needed for burst velocity itself (smoothing/formula/gene gating/coherence).
Visualizations such as the scVelo stream/velocity graph are done downstream by calling scVelo.

scVelo is used only by the public ``run_moments`` helper; ``burst_velocity``
uses the graph moment operator directly.

Main functions:
    burst_velocity          model- and graph-agnostic velocity step
    velocity_graph          cell-cell cosine velocity graph
    velocity_embedding      project a velocity graph onto an embedding
    cluster_transitions     cluster transition details / edge table / AUC
    velocity_coherence      velocity direction-coherence metric (cosine)
    cross_boundary_correctness, inner_cluster_coh, velocity_consistency,
    lineage_consistency, top_target_accuracy
    run_moments             scVelo kNN moments (public helper)
    smooth_velocity_field   kNN velocity-field smoothing (public helper)
"""
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
from numba import njit, prange
from scipy.sparse import csr_matrix, diags, issparse


# -------------------- 1. Internal helpers --------------------

def _as_dense(arr):
    """Convert a sparse array to a dense ndarray (float64)."""
    if hasattr(arr, "toarray"):
        return arr.toarray()
    return np.asarray(arr)


def _dense_selected(layer, mask):
    """Densify only the selected columns of a sparse or dense layer."""
    if hasattr(layer, "tocsr"):
        return layer.tocsr()[:, mask].toarray()
    return np.asarray(layer)[:, mask]


def _velocity_gene_mask(adata):
    """Selected velocity genes, or None when the mask is absent/empty."""
    if "velocity_genes" in adata.var:
        mask = np.asarray(adata.var["velocity_genes"], dtype=bool)
        if mask.any():
            return mask
    return None


def _shared_counts(spliced, unspliced):
    """Per-gene counts summed over cells where S and U are both positive."""
    if hasattr(spliced, "tocsr") and hasattr(unspliced, "tocsr"):
        S = spliced.tocsr()
        U = unspliced.tocsr()
        both = (S > 0).multiply(U > 0)
        return np.asarray((S + U).multiply(both).sum(axis=0)).ravel()
    S = np.asarray(spliced)
    U = np.asarray(unspliced)
    both = (S > 0) & (U > 0)
    return ((S + U) * both).sum(axis=0)


def _shared_count_mask(shared_counts, min_shared_counts):
    """Genes with enough counts in cells where S and U are both positive."""
    shared_counts = np.asarray(shared_counts).ravel()
    if min_shared_counts is None:
        return np.ones(shared_counts.size, dtype=bool)
    min_shared_counts = int(min_shared_counts)
    if min_shared_counts < 0:
        raise ValueError("min_shared_counts must be >= 0 or None")
    return shared_counts >= min_shared_counts


def _libsize_residualize(v, lib):
    """Remove the per-gene linear component of velocity explained by log library size.

    ``v`` is (n_cells, n_selected_genes).  Each gene is regressed on
    ``[1, zscore(log1p(lib))]`` and replaced by its residual, so the residual
    velocity is orthogonal to library size in that gene.  Gene selection is
    performed before this step and is not affected.

    Returns
    -------
    residual : ndarray, same shape as ``v``
    r2 : ndarray (n_selected_genes,)
        Fraction of each gene's velocity variance explained by log library
        size (NaN when the library size has no variance).
    """
    v = np.asarray(v, dtype=np.float64)
    loglib = np.log1p(np.asarray(lib, dtype=np.float64).ravel())
    r2 = np.full(v.shape[1], np.nan)
    if v.size == 0:
        return v, r2
    sd = float(loglib.std())
    if not np.isfinite(sd) or sd <= 0:
        return v, r2
    libz = (loglib - loglib.mean()) / sd
    X = np.column_stack([np.ones(v.shape[0]), libz])
    beta = np.linalg.lstsq(X, v, rcond=None)[0]
    residual = v - X @ beta
    ss_tot = ((v - v.mean(axis=0)) ** 2).sum(axis=0)
    ss_res = (residual ** 2).sum(axis=0)
    ok = ss_tot > 0
    r2[ok] = 1.0 - ss_res[ok] / (ss_tot[ok] + 1e-10)
    return residual, r2


def _detected_from_raw(layer):
    """Value-based detection mask from raw counts.

    A gene is detected when at least one cell stores a *positive* count.
    ``getnnz`` must not be used here: StarSolo/10x Matrix Market files store
    explicit zeros, so ``getnnz > 0`` counts unobserved genes as detected
    (GSE226097: 4,635/20,633 all-zero genes have ``getnnz > 0``).

    Works for both sparse and dense layers without densifying.
    """
    if hasattr(layer, "tocsr"):
        X = layer.tocsr()
        return np.asarray((X > 0).sum(axis=0)).ravel() > 0
    return (np.asarray(layer) > 0).any(axis=0)


def run_moments(adata, n_pcs=30, n_neighbors=30):
    """Run scv.pp.moments and return the smoothed (uns_s, spl_s).

    scv.pp.moments normalizes the raw spliced/unspliced layers in place and reuses the existing
    neighbor graph (rebuilding only when the neighbor count < n_neighbors). Here we save raw copies
    before the call and restore them after, keeping the function idempotent and input layers untouched.

    Parameters
    ----------
    adata : AnnData
        Must contain raw ``layers['spliced']`` and ``layers['unspliced']``.
    n_pcs : int, default=30
        Number of principal components used when a neighbor graph has to be built.
    n_neighbors : int, default=30
        Number of neighbours used when a neighbor graph has to be built.

    Returns
    -------
    uns_s : ndarray, shape (n_cells, n_vars)
        kNN-smoothed unspliced expression.
    spl_s : ndarray, shape (n_cells, n_vars)
        kNN-smoothed spliced expression.

    Notes
    -----
    Requires the optional scvelo dependency (declared in pyproject).
    """
    import scvelo as scv
    orig_s = adata.layers["spliced"].copy()
    orig_u = adata.layers["unspliced"].copy()
    if "connectivities" not in adata.obsp:
        sc.tl.pca(adata, n_comps=n_pcs)
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)
    scv.pp.moments(adata, n_pcs=n_pcs, n_neighbors=n_neighbors)
    uns_s = _as_dense(adata.layers["Mu"]).astype(np.float32)   # smoothed unspliced
    spl_s = _as_dense(adata.layers["Ms"]).astype(np.float32)   # smoothed spliced
    adata.layers["spliced"] = orig_s
    adata.layers["unspliced"] = orig_u
    return uns_s, spl_s



_MOMENT_NORM_MODES = ("per_layer", "total_median")


def _velocity_connectivities(adata):
    """Return the velocity graph: exact binary 30-NN if available, else scanpy."""
    if "burstkin_connectivities" in adata.obsp:
        return adata.obsp["burstkin_connectivities"]
    if "connectivities" in adata.obsp:
        return adata.obsp["connectivities"]
    raise ValueError(
        "burstkin.velocity: missing obsp['burstkin_connectivities'] or "
        "obsp['connectivities']")


def _coherence_from(vb, adata):
    """Direction coherence: mean cosine between z-scored per-cell velocity and its kNN-mean direction."""
    vb = np.nan_to_num(vb).astype(np.float64)
    conn = _velocity_connectivities(adata)
    d = np.asarray(conn.sum(1)).ravel()
    d[d == 0] = 1.0
    W = conn.multiply(1.0 / d)
    z = (vb - vb.mean(axis=0)) / (vb.std(axis=0) + 1e-10)
    zs = W @ z
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-10)
    zsn = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-10)
    return float(np.mean((zn * zsn).sum(1)))


def smooth_velocity_field(v, adata, w=0.5):
    """Smooth a per-cell velocity field over the kNN graph.

    V2 velocity-field smoothing: ``v_s = w * v + (1 - w) * kNN neighborhood mean``
    (gene space).  Uses the exact binary 30-NN ``obsp['burstkin_connectivities']``
    when present, otherwise ``obsp['connectivities']``.  This is the main
    remedy for swirls: it removes sub-neighborhood-scale per-gene residual
    sign flips (the direct source of swirls) without moving the macro
    direction.

    Parameters
    ----------
    v : ndarray, shape (n_obs, n_vars)
        Dense per-cell velocity field.
    adata : AnnData
        Must contain ``obsp['burstkin_connectivities']`` (exact 30-NN binary)
        or ``obsp['connectivities']``.
    w : float, default=0.5
        Weight of the cell's own velocity; ``1 - w`` is the kNN mean.

    Returns
    -------
    ndarray, shape (n_obs, n_vars), dtype float32
        Smoothed velocity field.
    """
    conn = _velocity_connectivities(adata).tocsr()
    deg = np.asarray(conn.sum(1)).ravel()
    deg[deg == 0] = 1.0
    nbr_mean = conn @ v / deg[:, None]
    return (w * v + (1 - w) * nbr_mean).astype(np.float32)



# -------------------- 2b. Main velocity step (model- and graph-agnostic) --------------------

def _graph_moment_operator(conn):
    """scVelo moments operator on an arbitrary cell-cell graph.

    Binarise, force self connections, row-normalise.
    """
    C = (conn.tocsr() > 0).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C.setdiag(1.0)
    rs = np.asarray(C.sum(1)).ravel()
    rs[rs == 0] = 1.0
    return (diags(1.0 / rs) @ C).astype(np.float32)


def _layer_totals(adata):
    st = np.asarray(adata.layers["spliced"].sum(1)).ravel().astype(np.float64)
    ut = np.asarray(adata.layers["unspliced"].sum(1)).ravel().astype(np.float64)
    return st, ut


def _moments_for_columns(adata, cols, conn, moment_norm):
    """scVelo-style moments for ``cols`` with per-layer or total-median scaling."""
    if moment_norm not in _MOMENT_NORM_MODES:
        raise ValueError(
            f"moment_norm must be one of {_MOMENT_NORM_MODES}; "
            f"got {moment_norm!r}")
    W = _graph_moment_operator(conn)
    S = adata.layers["spliced"][:, cols].astype(np.float32)
    U = adata.layers["unspliced"][:, cols].astype(np.float32)
    st, ut = _layer_totals(adata)
    if moment_norm == "per_layer":
        sfn = np.median(st) / np.where(st > 0, st, 1.0)
        ufn = np.median(ut) / np.where(ut > 0, ut, 1.0)
    else:
        total = st + ut
        common = np.median(total) / np.where(total > 0, total, 1.0)
        sfn = ufn = common
    Ms = np.asarray((W @ S.multiply(sfn[:, None])).todense(),
                    dtype=np.float32)
    Mu = np.asarray((W @ U.multiply(ufn[:, None])).todense(),
                    dtype=np.float32)
    return Ms, Mu


def _resolve_model_params(adata, model_family, params):
    """Resolve model family and raw parameter arrays without densifying them."""
    layers = adata.layers
    if params is None:
        if model_family is None:
            if "r" in layers and "b" in layers:
                model_family = "NB2D"
            elif all(k in layers for k in ("kon", "koff", "ksyn")):
                model_family = "BP3R"
            else:
                raise ValueError(
                    "cannot infer model family: provide model_family or "
                    "layers r/b (NB2D) or kon/koff/ksyn (BP3R)")
        if model_family == "NB2D":
            params = {"r": layers["r"], "b": layers["b"]}
        elif model_family == "BP3R":
            params = {k: layers[k] for k in ("kon", "koff", "ksyn")}
        else:
            raise ValueError(
                f"model_family must be 'NB2D' or 'BP3R'; got {model_family!r}")
    else:
        keys = set(params)
        if model_family is None:
            if {"r", "b"} <= keys:
                model_family = "NB2D"
            elif {"kon", "koff", "ksyn"} <= keys:
                model_family = "BP3R"
            else:
                raise ValueError(
                    "params must contain r/b (NB2D) or kon/koff/ksyn (BP3R)")
    if model_family == "NB2D":
        keys = ("r", "b")
    elif model_family == "BP3R":
        keys = ("kon", "koff", "ksyn")
    else:
        raise ValueError(
            f"model_family must be 'NB2D' or 'BP3R'; got {model_family!r}")
    raw = {}
    for key in keys:
        if key not in params:
            raise ValueError(f"params missing {key!r}")
        x = params[key]
        if x.shape != (adata.n_obs, adata.n_vars):
            raise ValueError(
                f"params[{key!r}] must have shape "
                f"({adata.n_obs}, {adata.n_vars}); got {x.shape}")
        raw[key] = x
    return str(model_family), raw


def _param_gene_mask(x, positive=False, nonneg=False):
    """Per-gene validity mask without converting a full matrix to float64."""
    if hasattr(x, "tocsr"):
        X = x.tocsr()
        n = X.shape[0]
        finite = np.ones(X.shape[1], dtype=bool)
        if X.nnz:
            bad = ~np.isfinite(X.data)
            if bad.any():
                finite[np.unique(X.indices[bad])] = False
        if positive:
            return finite & (np.asarray((X > 0).sum(0)).ravel() == n)
        if nonneg:
            negative = np.zeros(X.shape[1], dtype=bool)
            if X.nnz:
                bad = X.data < 0
                if bad.any():
                    negative[np.unique(X.indices[bad])] = True
            return finite & ~negative
        return finite
    arr = np.asarray(x)
    ok = np.isfinite(arr).all(axis=0)
    if positive:
        ok &= (arr > 0).all(axis=0)
    if nonneg:
        ok &= (arr >= 0).all(axis=0)
    return ok


def _model_validity(model_family, raw):
    if model_family == "NB2D":
        return (_param_gene_mask(raw["r"], positive=True)
                & _param_gene_mask(raw["b"], positive=True))
    return (_param_gene_mask(raw["kon"], positive=True)
            & _param_gene_mask(raw["ksyn"], positive=True)
            & _param_gene_mask(raw["koff"], nonneg=True))


def _take_columns(x, cols):
    if hasattr(x, "tocsr"):
        return x.tocsr()[:, cols].toarray()
    return np.asarray(x)[:, cols]


def _model_params_for_columns(model_family, raw, cols):
    """Dense (n_cells, n_cols) BP3 parameters for the candidate columns only."""
    if model_family == "NB2D":
        r = _take_columns(raw["r"], cols).astype(np.float64)
        b = _take_columns(raw["b"], cols).astype(np.float64)
        r = np.clip(r, 0.0, None)
        b = np.clip(b, 0.0, None)
        kon = np.sqrt(1.0 + r) - 1.0
        koff = np.ones_like(kon, dtype=np.float64)
        pon = kon / (kon + koff + 1e-10)
        ksyn = np.divide(r * b, pon, out=np.zeros_like(r), where=pon > 0)
    else:
        kon = _take_columns(raw["kon"], cols).astype(np.float64)
        koff = _take_columns(raw["koff"], cols).astype(np.float64)
        ksyn = _take_columns(raw["ksyn"], cols).astype(np.float64)
    return kon, koff, ksyn


def _bp3_ne_var(kon, koff, ksyn, lib, ratio, ts):
    pon = kon / (kon + koff + 1e-10)
    ne = ksyn * pon * (lib[:, None] / float(ts)) * ratio[None, :]
    var = ne + ne ** 2 * koff / (kon * (kon + koff + 1.0) + 1e-10)
    return ne, var


def _columns_to_sparse(mat, cols, n_vars):
    """Write a dense (n_cells, n_cols) block into a full-gene sparse matrix."""
    mat = np.asarray(mat, dtype=np.float32)
    n, k = mat.shape
    rows = np.repeat(np.arange(n, dtype=np.int64), k)
    c = np.tile(np.asarray(cols, dtype=np.int64), n)
    out = csr_matrix((mat.ravel(), (rows, c)),
                     shape=(n, int(n_vars)), dtype=np.float32)
    out.eliminate_zeros()
    return out


def _smooth_field(v, conn, w):
    if w <= 0:
        return np.asarray(v, dtype=np.float32)
    conn = conn.tocsr()
    deg = np.asarray(conn.sum(1)).ravel()
    deg[deg == 0] = 1.0
    nbr = np.asarray(conn @ v, dtype=np.float64) / deg[:, None]
    return (w * np.asarray(v) + (1.0 - w) * nbr).astype(np.float32)


def _ribosome_mask(var_names):
    import re
    pat = re.compile(r"^(?:RPS|RPL|MRPS|MRPL)\d", re.IGNORECASE)
    return np.array([pat.match(str(g)) is not None for g in var_names],
                    dtype=bool)


def burst_velocity(
    adata,
    *,
    model_family=None,
    params=None,
    graph_key="connectivities",
    connectivities=None,
    smooth_graph_key=None,
    moment_norm="per_layer",
    min_shared_counts=20,
    min_r2=0.01,
    min_gamma=0.01,
    max_genes=4000,
    exclude_ribo=False,
    field_smooth_w=0.5,
    libsize_correction=False,
    verbose=True,
):
    """Compute a BurstKin velocity field on an arbitrary graph.

    This is the main velocity step.  It does **not** train, predict, build a
    graph, cluster, or compute evaluation metrics.  It consumes fitted
    parameters and an existing cell-cell graph.

    Parameters
    ----------
    adata
        AnnData with raw ``layers['spliced']`` / ``layers['unspliced']``,
        ``obs['library_size']`` (or ``layers['counts']``), and either
        ``layers['r']`` / ``layers['b']`` (NB2D) or ``layers['kon']`` /
        ``['koff']`` / ``['ksyn']`` (BP3R).
    model_family
        ``"NB2D"``, ``"BP3R"``, or ``None`` to infer from the available
        layers/params.
    params
        Optional dict with ``r``/``b`` or ``kon``/``koff``/``ksyn`` arrays
        aligned to ``adata.var``.  Overrides the layers.
    graph_key
        ``adata.obsp`` key for the velocity / moments graph.
    connectivities
        Optional sparse cell-cell graph that overrides ``graph_key``.
    smooth_graph_key
        Optional separate graph for field smoothing; defaults to ``graph_key``.
    moment_norm
        ``"per_layer"`` (main protocol; spliced and unspliced are each scaled
        to their layer median) or ``"total_median"`` (one common S+U factor).
    min_shared_counts
        Candidate genes require this many shared spliced+unspliced counts.
    min_r2, min_gamma
        Cross-scale determinability R² and direction gamma thresholds.
        ``ne`` is on the absolute-count scale while ``Mu`` is
        median-normalised; the R² gate excludes genes whose residual is
        dominated by per-cell depth/unspliced fraction. Retained genes use
        the raw P0 residual.
    max_genes
        Safety cap on gate-passing genes (default 4000), ranked by cross-cell
        velocity std.  A value of ``None`` disables the cap and keeps all
        gate-passing genes.
    exclude_ribo
        Exclude mitochondrial/ribosomal genes from the candidate set.
    field_smooth_w
        ``0.5`` = 0.5 * v + 0.5 * kNN mean; 0 disables smoothing.
    libsize_correction
        If True, residualise selected genes on log library size before
        smoothing.  Off by default (rootbest main protocol).
    verbose
        Print gate diagnostics.

    Returns
    -------
    AnnData
        Writes ``layers['velocity']`` (full-gene sparse), ``layers['Ms']`` /
        ``layers['Mu']`` (selected genes), ``obs['velocity']``, ``var`` gate
        columns and ``uns['burstkin_velocity']``.
    """
    if moment_norm not in _MOMENT_NORM_MODES:
        raise ValueError(
            f"moment_norm must be one of {_MOMENT_NORM_MODES}; "
            f"got {moment_norm!r}")
    if not isinstance(libsize_correction, (bool, np.bool_)):
        raise TypeError("libsize_correction must be a bool")
    if max_genes is not None:
        if not isinstance(max_genes, (int, np.integer)) or int(max_genes) < 1:
            raise ValueError("max_genes must be a positive integer or None")
        max_genes = int(max_genes)
    for key in ("spliced", "unspliced"):
        if key not in adata.layers:
            raise ValueError(f"burstkin.velocity: missing layers[{key!r}]")
    if "library_size" in adata.obs:
        lib = np.asarray(adata.obs["library_size"].values,
                         dtype=np.float64).ravel()
    elif "counts" in adata.layers:
        lib = np.asarray(adata.layers["counts"].sum(1)).ravel().astype(
            np.float64)
    else:
        raise ValueError(
            "burstkin.velocity: obs['library_size'] or layers['counts'] "
            "required")
    if (lib <= 0).any():
        raise ValueError("burstkin.velocity: library_size must be positive")
    ts = float(np.median(lib))
    stored = adata.uns.get("burstkin_target_sum", None)
    if stored is not None:
        stored = float(stored)
        if not np.isfinite(stored) or stored <= 0:
            raise ValueError("uns['burstkin_target_sum'] must be positive")
        if not np.isclose(stored, ts, rtol=1e-6, atol=1e-6):
            raise ValueError(
                "uns['burstkin_target_sum'] does not match "
                "median(library_size); use matching data")

    family, raw_params = _resolve_model_params(adata, model_family, params)
    pred_valid = _model_validity(family, raw_params)

    if connectivities is None:
        if graph_key not in adata.obsp:
            raise ValueError(
                f"burstkin.velocity: connectivities not found in "
                f"obsp[{graph_key!r}]")
        conn = adata.obsp[graph_key].tocsr()
    else:
        conn = csr_matrix(connectivities, dtype=np.float32)
    if conn.shape != (adata.n_obs, adata.n_obs):
        raise ValueError(
            "connectivities must be (n_cells, n_cells); got "
            f"{conn.shape} vs ({adata.n_obs}, {adata.n_obs})")
    if smooth_graph_key is None:
        smooth_conn = conn
    else:
        if smooth_graph_key not in adata.obsp:
            raise ValueError(
                f"burstkin.velocity: obsp[{smooth_graph_key!r}] not found")
        smooth_conn = adata.obsp[smooth_graph_key].tocsr()

    S = adata.layers["spliced"]
    U = adata.layers["unspliced"]
    det_s = np.asarray(_detected_from_raw(S), dtype=bool)
    det_u = np.asarray(_detected_from_raw(U), dtype=bool)
    shared = np.asarray(_shared_counts(S, U)).ravel()
    shared_ok = (np.ones(adata.n_vars, dtype=bool)
                 if min_shared_counts in (None, 0)
                 else shared >= int(min_shared_counts))
    cand = det_s & det_u & shared_ok & pred_valid
    if exclude_ribo:
        cand &= ~_ribosome_mask(adata.var_names)
    cols = np.flatnonzero(cand)
    if cols.size == 0:
        raise ValueError("burstkin.velocity: no candidate genes")

    Ms, Mu = _moments_for_columns(adata, cols, conn, moment_norm)
    ratio = Mu.sum(0) / (Mu + Ms + 1e-10).sum(0)
    kon, koff, ksyn = _model_params_for_columns(family, raw_params, cols)
    ne, var = _bp3_ne_var(kon, koff, ksyn, lib, ratio, ts)
    v = (np.asarray(Mu, dtype=np.float64)
         - np.asarray(ne, dtype=np.float64)) / np.sqrt(
             np.asarray(var, dtype=np.float64) + 1.0)
    v = np.nan_to_num(v, nan=0.0).astype(np.float32)

    ss_tot = ((Mu - Mu.mean(axis=0)) ** 2).sum(axis=0) + 1e-10
    ss_res = ((Mu - ne) ** 2).sum(axis=0)
    u_sum_raw = np.asarray(U[:, cols].sum(0)).ravel()
    mu_max = np.abs(Mu).max(axis=0)
    mu_range = Mu.max(axis=0) - Mu.min(axis=0)
    degenerate = ((u_sum_raw <= 0)
                  | (mu_range <= 1e-6 * np.maximum(1.0, mu_max))
                  | ~np.isfinite(Mu).all(axis=0)
                  | ~np.isfinite(ne).all(axis=0))
    r2 = np.full(cols.size, np.nan, dtype=np.float64)
    ok = ~degenerate
    if ok.any():
        r2[ok] = 1.0 - ss_res[ok] / ss_tot[ok]
    uns_n = Mu / (Mu.sum(axis=1, keepdims=True) + 1e-10)
    spl_n = Ms / (Ms.sum(axis=1, keepdims=True) + 1e-10)
    gamma = ((spl_n * uns_n).sum(axis=0)
             / ((spl_n * spl_n).sum(axis=0) + 1e-10))
    std = np.nanstd(v, axis=0)
    keep = (np.isfinite(r2) & (r2 > float(min_r2))
            & (gamma > float(min_gamma)))
    n_gate_pass = int(keep.sum())
    cap_bound = bool(max_genes is not None and n_gate_pass > int(max_genes))
    if cap_bound:
        cand_local = np.flatnonzero(keep)
        ranked = cand_local[np.argsort(std[cand_local])[::-1][
            :int(max_genes)]]
        keep = np.zeros(cols.size, dtype=bool)
        keep[ranked] = True

    sel_cols = cols[keep]
    V_sel = v[:, keep]
    lib_r2 = np.full(sel_cols.size, np.nan, dtype=np.float64)
    if libsize_correction and sel_cols.size:
        V_sel, lib_r2 = _libsize_residualize(V_sel, lib)
    if field_smooth_w > 0:
        V_sel = _smooth_field(V_sel, smooth_conn, float(field_smooth_w))

    adata.layers["velocity"] = _columns_to_sparse(
        V_sel, sel_cols, adata.n_vars)
    adata.layers["Ms"] = _columns_to_sparse(
        Ms[:, keep], sel_cols, adata.n_vars)
    adata.layers["Mu"] = _columns_to_sparse(
        Mu[:, keep], sel_cols, adata.n_vars)

    def _full_float(fill):
        out = np.full(adata.n_vars, np.nan, dtype=np.float64)
        out[cols] = fill
        return out

    def _full_bool(fill):
        out = np.zeros(adata.n_vars, dtype=bool)
        out[cols] = fill
        return out

    selected = np.zeros(adata.n_vars, dtype=bool)
    selected[sel_cols] = True
    adata.var["velocity_genes"] = selected
    adata.var["velocity_model"] = family
    adata.var["velocity_r2"] = _full_float(r2)
    adata.var["velocity_gamma"] = _full_float(gamma)
    adata.var["velocity_ratio_g"] = _full_float(ratio)
    adata.var["velocity_std"] = _full_float(std)
    adata.var["velocity_shared_counts"] = shared
    adata.var["velocity_detected_spliced"] = det_s
    adata.var["velocity_detected_unspliced"] = det_u
    adata.var["velocity_predicted"] = pred_valid
    adata.var["velocity_candidate"] = cand
    adata.var["velocity_degenerate"] = _full_bool(degenerate)
    if libsize_correction:
        adata.var["velocity_lib_r2"] = _full_float(lib_r2)

    if sel_cols.size:
        adata.obs["velocity"] = np.nanmean(V_sel, axis=1)
    else:
        adata.obs["velocity"] = np.nan
    adata.uns["burstkin_velocity"] = dict(
        model_family=family,
        moment_norm=moment_norm,
        graph_key=("custom" if connectivities is not None else graph_key),
        smooth_graph_key=(smooth_graph_key or graph_key),
        n_cells=int(adata.n_obs),
        n_genes=int(adata.n_vars),
        n_candidates=int(cols.size),
        n_gate_pass=int(n_gate_pass),
        n_velocity_genes=int(sel_cols.size),
        cap_bound=bool(cap_bound),
        min_shared_counts=min_shared_counts,
        min_r2=float(min_r2),
        min_gamma=float(min_gamma),
        max_genes=max_genes,
        exclude_ribo=bool(exclude_ribo),
        field_smooth_w=float(field_smooth_w),
        libsize_correction=bool(libsize_correction),
        target_sum=ts,
    )
    if verbose:
        cap_msg = (f"; cap={max_genes} (bound)" if cap_bound
                   else f"; cap={max_genes}")
        print(f"burst velocity [{family}]: candidates={cols.size}; "
              f"gate_pass={n_gate_pass}; selected={sel_cols.size}"
              f"{cap_msg}; "
              f"r2>{min_r2}: {int((r2 > min_r2).sum())}; "
              f"gamma>{min_gamma}: {int((gamma > min_gamma).sum())}")
        if sel_cols.size == 0:
            print("  WARNING: no velocity genes selected")
    return adata


# -------------------- 2c. Velocity graph and embedding --------------------

def _two_hop_graph(conn):
    """Binary two-hop graph ``(A + I) @ (A + I)`` with self connections."""
    A = (conn.tocsr() > 0).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A.setdiag(1.0)
    B = (A @ A).tocsr()
    B.data[:] = 1.0
    B.eliminate_zeros()
    return B


@njit(parallel=True, fastmath=True, cache=False)
def _graph_cosines(Ms, V, indptr, cols, sqrt_transform):
    n, g = Ms.shape
    npair = len(cols)
    vals = np.zeros(npair, dtype=np.float32)
    for i in prange(n):
        vi = np.empty(g, dtype=np.float32)
        if sqrt_transform:
            for k in range(g):
                x = V[i, k]
                vi[k] = np.sqrt(abs(x)) * np.sign(x)
        else:
            for k in range(g):
                vi[k] = V[i, k]
        m = 0.0
        for k in range(g):
            m += vi[k]
        m /= g
        vn = 0.0
        for k in range(g):
            vi[k] -= m
            vn += vi[k] * vi[k]
        vn = np.sqrt(vn)
        if vn == 0.0:
            continue
        for p in range(indptr[i], indptr[i + 1]):
            j = cols[p]
            sd = 0.0
            ss = 0.0
            dot = 0.0
            for k in range(g):
                if sqrt_transform:
                    d = Ms[j, k] - Ms[i, k]
                    d = np.sqrt(abs(d)) * np.sign(d)
                else:
                    d = Ms[j, k] - Ms[i, k]
                sd += d
                ss += d * d
                dot += d * vi[k]
            mean = sd / g
            var = ss - g * mean * mean
            if var <= 0.0:
                continue
            c = dot / (np.sqrt(var) * vn)
            if c > 0.0:
                vals[p] = c if c < 1.0 else 1.0
    return vals


def velocity_graph(
    adata,
    *,
    graph_key="connectivities",
    vkey="velocity",
    xkey="Ms",
    sqrt_transform=False,
    two_hop=True,
    store=True,
):
    """Build a cell-cell velocity graph by cosine similarity.

    The default follows the benchmark / rootbest convention: binarise the
    supplied graph, add self connections, take the two-hop graph, and compute
    scVelo-style cosine similarities between each cell velocity and the
    ``xkey`` expression displacement to its graph neighbours.

    Parameters
    ----------
    adata
        AnnData with ``obsp[graph_key]``, ``layers[vkey]`` and ``layers[xkey]``.
        ``var['velocity_genes']`` selects the genes when present.
    graph_key
        Cell-cell graph used for the neighbourhood.
    vkey, xkey
        Velocity and expression layers.  ``xkey='Ms'`` is the scVelo
        convention.
    sqrt_transform
        Apply the scVelo stochastic square-root transform.
    two_hop
        Use the two-hop graph (default) or the one-step graph.
    store
        Write ``adata.uns['velocity_graph']``.

    Returns
    -------
    scipy.sparse.csr_matrix
        Non-negative cosine velocity graph.
    """
    if graph_key not in adata.obsp:
        raise ValueError(f"obsp[{graph_key!r}] not found")
    for key in (vkey, xkey):
        if key not in adata.layers:
            raise ValueError(f"layers[{key!r}] not found")
    if "velocity_genes" in adata.var:
        mask = np.asarray(adata.var["velocity_genes"], dtype=bool)
    else:
        mask = np.ones(adata.n_vars, dtype=bool)
    if not mask.any():
        raise ValueError("no velocity genes available for velocity_graph")

    # Slice before densifying: a full-gene sparse layer would otherwise be
    # expanded to n_cells x n_genes even though only velocity genes are used.
    V = _dense_selected(adata.layers[vkey], mask).astype(np.float32)
    Ms = _dense_selected(adata.layers[xkey], mask).astype(np.float32)
    conn = adata.obsp[graph_key].tocsr()
    graph = _two_hop_graph(conn) if two_hop else (conn > 0).astype(np.float32)
    vals = _graph_cosines(
        np.ascontiguousarray(Ms, dtype=np.float32),
        np.ascontiguousarray(V, dtype=np.float32),
        graph.indptr.astype(np.int64),
        graph.indices.astype(np.int64),
        bool(sqrt_transform))
    G = csr_matrix((vals, graph.indices.copy(), graph.indptr.copy()),
                   shape=graph.shape)
    G.eliminate_zeros()
    if store:
        adata.uns["velocity_graph"] = G
    return G


def velocity_embedding(
    adata,
    *,
    basis="umap",
    graph_key="velocity_graph",
    store=True,
):
    """Project a velocity graph onto an existing embedding.

    ``v_emb = row_normalize(G) @ X_basis - X_basis`` following the benchmark
    projection.  For ``basis="umap"`` the result is written to
    ``obsm['velocity_umap']``.

    Returns
    -------
    ndarray
        Embedded velocity vectors, shape (n_cells, n_components).
    """
    if graph_key not in adata.uns:
        raise ValueError(f"uns[{graph_key!r}] not found")
    obsm_key = basis if basis in adata.obsm else f"X_{basis}"
    if obsm_key not in adata.obsm:
        raise ValueError(f"obsm[{obsm_key!r}] not found")
    X = np.asarray(adata.obsm[obsm_key], dtype=np.float32)
    G = csr_matrix(adata.uns[graph_key]).tocsr()
    if G.shape != (adata.n_obs, adata.n_obs):
        raise ValueError(
            f"velocity graph shape {G.shape} does not match n_cells")
    rowsum = np.asarray(G.sum(1)).ravel()
    rs = np.where(rowsum > 0, rowsum, 1.0)
    Gn = diags(1.0 / rs) @ G
    v_emb = np.asarray(Gn @ X, dtype=np.float32) - X
    v_emb[rowsum <= 0] = 0.0
    if store:
        adata.obsm[f"velocity_{basis}"] = v_emb
    return v_emb


# -------------------- 2d. Cluster transitions --------------------

@dataclass
class ClusterTransitions:
    """Cluster-level transition details from a cell-cell velocity graph."""

    clusters: np.ndarray
    counts: np.ndarray
    frac: np.ndarray
    mass: np.ndarray
    M: np.ndarray
    E: np.ndarray
    cluster_table: pd.DataFrame
    edges: Optional[pd.DataFrame]
    summary: Optional[dict]
    cell_mass: Optional[np.ndarray]
    zero_rows: int
    graph_nnz: int


def _status_e(eab, eba, rule=1.3, min_enrichment=0.0, delta=0.05):
    hi, lo = max(eab, eba), min(eab, eba)
    ratio = hi / lo if lo > 0 else (np.inf if hi > 0 else np.nan)
    directed = bool(hi > 0 and np.isfinite(ratio) and ratio >= rule
                    and hi >= min_enrichment and abs(eab - eba) > delta)
    if not directed:
        return "undirected", ratio
    return ("correct" if eab >= eba else "reverse"), ratio


def _resolve_labels(adata, labels, cluster_key, n_cells):
    if labels is not None:
        if isinstance(labels, pd.Series):
            if adata is not None:
                aligned = labels.reindex(adata.obs_names)
                if aligned.isna().any():
                    raise ValueError(
                        "labels Series does not cover all adata.obs_names")
                values = aligned.values
            else:
                values = labels.values
        else:
            values = np.asarray(labels)
    elif cluster_key is not None:
        if adata is None or cluster_key not in adata.obs:
            raise ValueError(f"cluster_key {cluster_key!r} not found")
        values = np.asarray(adata.obs[cluster_key])
    else:
        raise ValueError("provide labels, cluster_key, or an AnnData with labels")
    if values.ndim != 1 or values.size != int(n_cells):
        raise ValueError(
            f"labels must have length {n_cells}; got shape {values.shape}")
    return values


def _edge_frame(edges):
    if isinstance(edges, pd.DataFrame):
        if "source" not in edges or "target" not in edges:
            raise ValueError("edges DataFrame needs source/target columns")
        return edges.copy()
    rows = []
    for item in edges:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            rows.append({"source": item[0], "target": item[1]})
        else:
            raise ValueError(
                "edges must be a DataFrame or (source, target) pairs")
    return pd.DataFrame(rows)


def cluster_transitions(
    adata=None,
    labels=None,
    *,
    cluster_key=None,
    graph=None,
    graph_key="velocity_graph",
    edges=None,
    ratio_rule=1.3,
    min_enrichment=0.0,
    delta=0.05,
    include_all_pairs=False,
    return_cell_mass=False,
    eps=1e-6,
):
    """Compute cluster-to-cluster transition details.

    Parameters
    ----------
    adata
        Optional AnnData carrying ``uns[graph_key]`` and ``obs[cluster_key]``.
    labels
        Cluster label per cell.  A pandas Series is aligned to
        ``adata.obs_names``; an array is assumed to follow ``adata`` order.
        Labels may come from annotations, another clustering, or any external
        source.
    cluster_key
        ``adata.obs`` column to use when ``labels`` is None.
    graph
        Optional cell x cell velocity graph.  Defaults to
        ``adata.uns[graph_key]``.
    graph_key
        Key in ``adata.uns`` for the velocity graph.
    edges
        Optional truth/candidate edges (DataFrame with source/target, or
        pairs).  Adds per-edge details and a paired AUC summary.
    ratio_rule, min_enrichment, delta
        Direction rule: ``max(E) / min(E) >= ratio_rule``,
        ``max(E) >= min_enrichment`` and
        ``|E_ab - E_ba| > delta``.  The defaults match the manuscript rule
        (no ``max(E) >= 1`` floor and ``delta = 0.05``).
    include_all_pairs
        Return all cluster pairs when ``edges`` is None.
    return_cell_mass
        Store the (n_cells, n_clusters) normalized transition mass.
    eps
        Pseudocount for the log forward/reverse ratio.

    Returns
    -------
    ClusterTransitions
    """
    if graph is None:
        if adata is None or graph_key not in adata.uns:
            raise ValueError(
                f"provide graph or adata.uns[{graph_key!r}]")
        G = csr_matrix(adata.uns[graph_key]).tocsr()
    else:
        G = csr_matrix(graph).tocsr()
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError("graph must be a square cell x cell matrix")
    n = int(G.shape[0])
    values = _resolve_labels(
        adata, labels, cluster_key, n)
    cats = np.asarray(sorted(pd.unique(values)))
    if cats.size == 0:
        raise ValueError("empty cluster labels")
    pos = {c: i for i, c in enumerate(cats)}
    try:
        codes = np.array([pos[v] for v in values], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"unknown cluster label {exc.args[0]!r}") from None
    counts = np.bincount(codes, minlength=cats.size).astype(np.float64)
    frac = counts / float(n)

    rowsum = np.asarray(G.sum(1)).ravel()
    rs = np.where(rowsum > 0, rowsum, 1.0)
    Gn = diags(1.0 / rs) @ G
    onehot = csr_matrix(
        (np.ones(n, dtype=np.float32), (np.arange(n), codes)),
        shape=(n, cats.size))
    cell_mass = np.asarray((Gn @ onehot).toarray(), dtype=np.float64)
    source = csr_matrix(
        (np.ones(n, dtype=np.float32), (codes, np.arange(n))),
        shape=(cats.size, n))
    mass = np.asarray((source @ cell_mass), dtype=np.float64)
    row = mass.sum(1, keepdims=True)
    row[row == 0] = 1.0
    M = mass / row
    E = np.zeros_like(M)
    nz = frac > 0
    E[:, nz] = M[:, nz] / frac[nz][None, :]

    out_mass = mass.sum(1)
    in_mass = mass.sum(0)
    self_transition = np.diag(M).copy()
    entropy = np.zeros(cats.size, dtype=np.float64)
    for i in range(cats.size):
        p = M[i][M[i] > 0]
        entropy[i] = float(-(p * np.log(p)).sum()) if p.size else 0.0
    cluster_table = pd.DataFrame({
        "cluster": cats,
        "n_cells": counts.astype(int),
        "frac": frac,
        "out_mass": out_mass,
        "in_mass": in_mass,
        "self_transition": self_transition,
        "entropy": entropy,
    })

    edge_df = None
    summary = None
    if edges is not None:
        ef = _edge_frame(edges)
        rows = []
        for r in ef.itertuples(index=False):
            src, dst = r.source, r.target
            base = dict(edge_id=getattr(r, "edge_id", None),
                        source=src, target=dst)
            if src not in pos or dst not in pos:
                base.update(n_source=np.nan, n_target=np.nan,
                            mass_ab=np.nan, mass_ba=np.nan,
                            M_ab=np.nan, M_ba=np.nan,
                            E_ab=np.nan, E_ba=np.nan,
                            ratio=np.nan, status="missing",
                            log_ratio=np.nan)
                rows.append(base)
                continue
            i, j = pos[src], pos[dst]
            Eab = float(E[i, j])
            Eba = float(E[j, i])
            st, ratio = _status_e(Eab, Eba, rule=ratio_rule,
                                  min_enrichment=min_enrichment,
                                  delta=delta)
            base.update(
                n_source=int(counts[i]), n_target=int(counts[j]),
                mass_ab=float(mass[i, j]), mass_ba=float(mass[j, i]),
                M_ab=float(M[i, j]), M_ba=float(M[j, i]),
                E_ab=Eab, E_ba=Eba, ratio=float(ratio), status=st,
                log_ratio=float(np.log((Eab + eps) / (Eba + eps))))
            rows.append(base)
        edge_df = pd.DataFrame(rows)
        if edge_df.empty:
            # No edge matched the observed clusters (e.g. an external truth
            # file for a dataset whose labels lack those cluster types).
            # Keep the documented column schema so the summary below can
            # still be built instead of raising KeyError: 'log_ratio'.
            edge_df = pd.DataFrame(columns=[
                "edge_id", "source", "target", "n_source", "n_target",
                "mass_ab", "mass_ba", "M_ab", "M_ba", "E_ab", "E_ba",
                "ratio", "status", "log_ratio"])
        s = edge_df["log_ratio"].to_numpy(dtype=float)
        s = s[np.isfinite(s)]
        if s.size:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(
                np.r_[np.ones(s.size), np.zeros(s.size)],
                np.r_[s, -s]))
        else:
            auc = float("nan")
        vc = edge_df["status"].value_counts()
        summary = dict(
            auc=auc,
            n_edges=int(edge_df.shape[0]),
            correct=int(vc.get("correct", 0)),
            reverse=int(vc.get("reverse", 0)),
            undirected=int(vc.get("undirected", 0)),
            missing=int(vc.get("missing", 0)),
        )
    elif include_all_pairs:
        rows = []
        for i, a in enumerate(cats):
            for j, b in enumerate(cats):
                rows.append(dict(
                    source=a, target=b, n_source=int(counts[i]),
                    n_target=int(counts[j]), mass_ab=float(mass[i, j]),
                    mass_ba=float(mass[j, i]), M_ab=float(M[i, j]),
                    M_ba=float(M[j, i]), E_ab=float(E[i, j]),
                    E_ba=float(E[j, i])))
        edge_df = pd.DataFrame(rows)

    return ClusterTransitions(
        clusters=cats, counts=counts.astype(int), frac=frac, mass=mass,
        M=M, E=E, cluster_table=cluster_table, edges=edge_df,
        summary=summary,
        cell_mass=(cell_mass if return_cell_mass else None),
        zero_rows=int((rowsum <= 0).sum()), graph_nnz=int(G.nnz))


# -------------------- 3. Direction coherence --------------------

def velocity_coherence(adata, vkey="velocity"):
    """Direction coherence of the velocity field.

    Mean cosine similarity between the z-scored per-cell velocity vector and the direction of its
    kNN neighborhood mean.  Uses the exact binary 30-NN graph when present
    (``obsp['burstkin_connectivities']``), otherwise ``obsp['connectivities']``.
    0 = white noise, 1 = fully coherent (scVelo ~0.71).

    Parameters
    ----------
    adata : AnnData
        Must contain layers[vkey], var['velocity_genes'] and
        ``obsp['burstkin_connectivities']`` or ``obsp['connectivities']``.
    vkey : str

    Returns
    -------
    float
    """
    if vkey not in adata.layers:
        raise ValueError(f"burstkin.velocity: missing layers['{vkey}']")
    if "burstkin_connectivities" not in adata.obsp \
            and "connectivities" not in adata.obsp:
        raise ValueError(
            "burstkin.velocity: missing obsp['burstkin_connectivities'] "
            "or obsp['connectivities']")
    if "velocity_genes" in adata.var:
        mask = adata.var["velocity_genes"].values
    else:
        mask = np.ones(adata.n_vars, dtype=bool)
    vb = _dense_selected(adata.layers[vkey], mask)
    return _coherence_from(vb, adata)

# -------------------- 4. Direction metrics (merged from velocity_metrics) --------------------

def _dense_layer(adata, key, mask=None):
    """Return a dense float64 layer, optionally restricted to ``mask`` columns."""
    if key not in adata.layers:
        raise ValueError(f"missing layer '{key}'")
    arr = adata.layers[key]
    if mask is not None:
        arr = _dense_selected(arr, mask)
    elif issparse(arr):
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float64)


def _pad_neighbor_array(idx):
    """Convert a ragged/object neighbour array to a padded 2D integer array."""
    if isinstance(idx, np.ndarray) and idx.dtype != object:
        return np.asarray(idx, dtype=np.int64)
    if len(idx) == 0:
        return np.empty((0, 0), dtype=np.int64)
    width = max((len(np.asarray(x)) for x in idx), default=0)
    out = np.full((len(idx), width), -1, dtype=np.int64)
    for i, x in enumerate(idx):
        x = np.asarray(x, dtype=np.int64)
        out[i, :x.size] = x
    return out


def _neighbor_indices(adata, k=None):
    """Return per-cell neighbour index arrays.

    Preference order: ``uns['burstkin_neighbor_indices']`` (exact 30-NN),
    then ``uns['neighbors']['indices']`` (scanpy/scVelo), then the
    ``obsp['distances']`` rows ordered by increasing distance, then
    ``obsp['connectivities']`` rows ordered by decreasing weight.  Invalid,
    self and duplicate entries are removed.  Padded values (for example -1 or
    0-padding from scVelo) are handled safely.
    """
    n_obs = adata.n_obs
    idx = None
    if "burstkin_neighbor_indices" in adata.uns:
        idx = _pad_neighbor_array(adata.uns["burstkin_neighbor_indices"])
    elif "neighbors" in adata.uns and "indices" in adata.uns["neighbors"]:
        idx = _pad_neighbor_array(adata.uns["neighbors"]["indices"])
    elif "distances" in adata.obsp:
        D = adata.obsp["distances"].tocsr()
        idx = np.full((n_obs, min(k or 30, n_obs - 1)), -1, dtype=np.int64)
        for i in range(n_obs):
            lo, hi = D.indptr[i], D.indptr[i + 1]
            cols, vals = D.indices[lo:hi], D.data[lo:hi]
            order = np.argsort(vals, kind="stable")
            take = order[:idx.shape[1]]
            idx[i, :take.size] = cols[take]
    elif "connectivities" in adata.obsp:
        C = adata.obsp["connectivities"].tocsr()
        idx = np.full((n_obs, min(k or 30, n_obs - 1)), -1, dtype=np.int64)
        for i in range(n_obs):
            lo, hi = C.indptr[i], C.indptr[i + 1]
            cols, vals = C.indices[lo:hi], C.data[lo:hi]
            order = np.argsort(-vals, kind="stable")
            take = order[:idx.shape[1]]
            idx[i, :take.size] = cols[take]
    else:
        raise ValueError(
            "neighbour graph required: provide uns['neighbors']['indices'], "
            "obsp['distances'] or obsp['connectivities']")

    out = []
    for i in range(n_obs):
        row = idx[i]
        row = row[(row >= 0) & (row < n_obs) & (row != i)]
        # Remove duplicates while preserving the first (nearest) occurrence.
        _, pos = np.unique(row, return_index=True)
        out.append(row[np.sort(pos)])
    return out


def _velocity_embedding(adata, velocity_key, embedding_key, velocity_embedding_key):
    """Locate the velocity embedding in ``adata.obsm``.

    Tries the explicit key, the scVelo convention ``<velocity_key>_<basis>``,
    the generic ``velocity_embedding`` key and any key that starts with the
    velocity key.  Raises a clear error when no candidate exists.
    """
    if velocity_embedding_key is not None:
        if velocity_embedding_key not in adata.obsm:
            raise ValueError(
                f"velocity embedding '{velocity_embedding_key}' not in obsm")
        key = velocity_embedding_key
    else:
        basis = embedding_key[2:] if embedding_key.startswith("X_") else embedding_key
        candidates = [
            f"{velocity_key}_{basis}",
            f"{velocity_key}_umap",
            "velocity_embedding",
        ]
        candidates += [k for k in adata.obsm if k.startswith(velocity_key)]
        key = next((k for k in candidates if k in adata.obsm), None)
        if key is None:
            raise ValueError(
                "velocity embedding not found in obsm; pass "
                "velocity_embedding_key=... (tried: "
                + ", ".join(dict.fromkeys(candidates)) + ")")
    emb = np.asarray(adata.obsm[key], dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] != adata.n_obs:
        raise ValueError(f"velocity embedding '{key}' has shape {emb.shape}")
    if not np.isfinite(emb).all():
        raise ValueError(f"velocity embedding '{key}' contains non-finite values")
    return emb


def _edge_list(edges):
    """Normalize one edge or a sequence of edges to a list of pairs."""
    if isinstance(edges, tuple) and len(edges) == 2 and \
            not isinstance(edges[0], (tuple, list, np.ndarray)):
        return [edges]
    edges = list(edges)
    if len(edges) == 2 and not isinstance(edges[0], (tuple, list, np.ndarray)):
        # A bare two-element array such as np.array(["A", "B"]).
        return [tuple(edges)]
    return edges


def _cosine_rows(diff, vec):
    """Row-wise cosine similarity between displacements and one vector."""
    vec = np.asarray(vec, dtype=np.float64).ravel()
    dnorm = np.linalg.norm(diff, axis=1)
    vnorm = np.linalg.norm(vec)
    if vnorm == 0:
        return np.zeros(diff.shape[0], dtype=np.float64)
    denom = dnorm * vnorm
    out = np.zeros(diff.shape[0], dtype=np.float64)
    nz = denom > 0
    out[nz] = (diff[nz] @ vec) / denom[nz]
    return np.clip(out, -1.0, 1.0)


# ---------------------------------------------------------------------------
# per-cell velocity metrics
# ---------------------------------------------------------------------------

def cross_boundary_correctness(adata, cluster_key, velocity_key, edges,
                               embedding_key="X_umap",
                               velocity_embedding_key=None, return_raw=False):
    """Cross-Boundary Direction Correctness (CBDir, unitvelo formula).

    For each cluster edge ``u -> v``, each cell in ``u`` is scored by the mean
    cosine similarity between its velocity embedding and the displacements to
    its neighbours that belong to ``v``.  Cells without a ``v`` neighbour are
    skipped.  The dataset score is the mean over edges.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs[cluster_key]``, ``obsm[embedding_key]`` and a
        velocity embedding (see ``velocity_embedding_key``).  A neighbour
        graph is read from ``uns['neighbors']['indices']`` when available,
        otherwise from ``obsp['distances']`` or ``obsp['connectivities']``.
    cluster_key : str
        Cluster label column.
    velocity_key : str
        Name of the velocity layer; also the prefix of the default velocity
        embedding key.
    edges : sequence of (str, str)
        Directed cluster edges to score.
    embedding_key : str, default="X_umap"
        Expression embedding in ``obsm``.
    velocity_embedding_key : str, optional
        Explicit ``obsm`` key for the velocity embedding.  Defaults to
        ``<velocity_key>_<basis>`` (for example ``velocity_umap``), then
        ``velocity_embedding``.
    return_raw : bool, default=False
        If True, return only the per-edge dictionaries of per-cell scores.
        Otherwise return ``(scores, mean_score)``.

    Returns
    -------
    dict or tuple
        ``scores`` maps each edge to the mean per-cell CBDir.  Raw mode maps
        each edge to the list of per-cell scores.  Edges with no boundary
        neighbours are kept with ``NaN`` in the summary.
    """
    if embedding_key not in adata.obsm:
        raise ValueError(f"expression embedding '{embedding_key}' not in obsm")
    if cluster_key not in adata.obs:
        raise ValueError(f"cluster key '{cluster_key}' not in obs")
    x_emb = np.asarray(adata.obsm[embedding_key], dtype=np.float64)
    v_emb = _velocity_embedding(adata, velocity_key, embedding_key,
                                velocity_embedding_key)
    clusters = np.asarray(adata.obs[cluster_key].astype(str))
    nbrs = _neighbor_indices(adata)
    edges = _edge_list(edges)
    if not edges:
        raise ValueError("edges must contain at least one (source, target) pair")

    scores, all_scores = {}, {}
    for u, v in edges:
        u, v = str(u), str(v)
        sel = np.flatnonzero(clusters == u)
        type_score = []
        for i in sel:
            nodes = nbrs[i]
            nodes = nodes[clusters[nodes] == v]
            if nodes.size == 0:
                continue
            diff = x_emb[nodes] - x_emb[i]
            type_score.append(float(np.mean(_cosine_rows(diff, v_emb[i]))))
        all_scores[(u, v)] = type_score
        scores[(u, v)] = float(np.mean(type_score)) if type_score else float("nan")

    if return_raw:
        return all_scores
    vals = [s for s in scores.values() if np.isfinite(s)]
    mean_score = float(np.mean(vals)) if vals else float("nan")
    return scores, mean_score


def inner_cluster_coh(adata, cluster_key, velocity_key, return_raw=False):
    """In-Cluster Coherence (ICCoh, unitvelo formula).

    For each cluster, each cell's velocity is compared (cosine) with the
    velocities of its same-cluster neighbours.  The score is the mean over
    cluster means.

    Parameters
    ----------
    adata : AnnData
        Must contain ``obs[cluster_key]``, ``layers[velocity_key]`` and a
        neighbour graph (see :func:`cross_boundary_correctness`).
    cluster_key : str
    velocity_key : str
    return_raw : bool, default=False
        If True, return per-cluster lists of per-cell scores.  Otherwise
        return ``(scores, mean_score)``.

    Returns
    -------
    dict or tuple
    """
    if cluster_key not in adata.obs:
        raise ValueError(f"cluster key '{cluster_key}' not in obs")
    velocities = np.nan_to_num(_dense_layer(
        adata, velocity_key, mask=_velocity_gene_mask(adata)))
    clusters = np.asarray(adata.obs[cluster_key].astype(str))
    nbrs = _neighbor_indices(adata)

    scores, all_scores = {}, {}
    for cat in np.unique(clusters):
        sel = np.flatnonzero(clusters == cat)
        cat_score = []
        for i in sel:
            nodes = nbrs[i]
            nodes = nodes[clusters[nodes] == cat]
            if nodes.size == 0:
                continue
            cat_score.append(float(np.mean(_cosine_rows(
                velocities[nodes], velocities[i]))))
        all_scores[cat] = cat_score
        scores[cat] = float(np.mean(cat_score)) if cat_score else float("nan")

    if return_raw:
        return all_scores
    vals = [s for s in scores.values() if np.isfinite(s)]
    mean_score = float(np.mean(vals)) if vals else float("nan")
    return scores, mean_score


def velocity_consistency(adata, velocity_key="velocity", scope_key="clusters"):
    """Per-cell cosine of velocity to its same-scope mean velocity.

    DeepVelo ``velocity_confidence`` with ``method='cosine'``: within each
    cluster, cosine similarity between a cell's velocity and the mean velocity
    direction of that cluster.

    Parameters
    ----------
    adata : AnnData
    velocity_key : str, default="velocity"
        Layer holding the velocity field.
    scope_key : str, default="clusters"
        ``obs`` column defining the scope (cluster).

    Returns
    -------
    ndarray, shape (n_obs,)
        Per-cell consistency in ``[-1, 1]``.
    """
    if scope_key not in adata.obs:
        raise ValueError(f"scope key '{scope_key}' not in obs")
    V = np.nan_to_num(_dense_layer(
        adata, velocity_key, mask=_velocity_gene_mask(adata)))
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    cl = np.asarray(adata.obs[scope_key].astype(str))
    out = np.zeros(adata.n_obs, dtype=np.float64)
    for c in np.unique(cl):
        m = Vn[cl == c].mean(axis=0)
        norm = np.linalg.norm(m)
        if norm > 0:
            m = m / norm
        out[cl == c] = Vn[cl == c] @ m
    return out


# ---------------------------------------------------------------------------
# lineage direction metrics
# ---------------------------------------------------------------------------

def _transition_frame(transition_matrix, index=None, columns=None,
                      index_labels=None, column_labels=None, labels=None):
    """Return a validated float DataFrame (source x target).

    ``index_labels`` / ``column_labels`` are accepted as aliases for
    ``index`` / ``columns`` to make array calls readable.  ``labels`` sets
    both when neither is supplied.
    """
    if index is None:
        index = index_labels if index_labels is not None else labels
    if columns is None:
        columns = column_labels if column_labels is not None else labels
    if isinstance(transition_matrix, pd.DataFrame):
        df = transition_matrix.astype(float)
        if index is not None or columns is not None:
            df = df.reindex(index=index, columns=columns)
    else:
        arr = np.asarray(transition_matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("transition_matrix must be a 2D array or DataFrame")
        if index is None:
            raise ValueError(
                "index labels are required when transition_matrix is an array")
        index = list(index)
        columns = list(columns) if columns is not None else list(index)
        if len(index) != arr.shape[0] or len(columns) != arr.shape[1]:
            raise ValueError(
                f"label lengths ({len(index)}, {len(columns)}) do not match "
                f"matrix shape {arr.shape}")
        df = pd.DataFrame(arr, index=index, columns=columns)
    if df.index.has_duplicates or df.columns.has_duplicates:
        raise ValueError("transition matrix labels must be unique")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("transition matrix contains non-finite values")
    if (df.to_numpy() < 0).any():
        raise ValueError("transition matrix must be non-negative")
    return df


def _normalize_rows(df):
    """Row-normalize a transition matrix; zero rows stay zero."""
    arr = df.to_numpy(dtype=np.float64, copy=True)
    rs = arr.sum(axis=1)
    nz = rs > 0
    arr[nz] /= rs[nz, None]
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


def _source_weights(weights, sources, all_sources):
    """Resolve source weights to a non-negative array over ``sources``."""
    if weights is None:
        return np.ones(len(sources), dtype=np.float64)
    if isinstance(weights, (pd.Series, dict)):
        w = np.array([float(weights[s]) for s in sources], dtype=np.float64)
    else:
        arr = np.asarray(weights, dtype=np.float64).ravel()
        if arr.size == len(all_sources):
            lookup = dict(zip(all_sources, arr))
            w = np.array([lookup[s] for s in sources], dtype=np.float64)
        elif arr.size == len(sources):
            w = arr.copy()
        else:
            raise ValueError(
                "weights must have one entry per source row or per defined source")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and non-negative")
    return w


def _lineage_sources(df, lineage, weights):
    """Return defined sources, normalized rows, descendant columns and weights."""
    if not isinstance(lineage, dict):
        raise ValueError("lineage must be a dict source -> iterable of descendants")
    norm = _normalize_rows(df)
    cols = set(norm.columns)
    sources, desc_sets, rows = [], [], []
    for src in norm.index:
        if src not in lineage:
            continue
        total = float(norm.loc[src].sum())
        if total <= 0:
            continue
        sources.append(src)
        desc_sets.append(set(lineage[src]) & cols)
        rows.append(norm.loc[src].to_numpy(dtype=np.float64))
    w = _source_weights(weights, sources, list(norm.index))
    return sources, desc_sets, np.asarray(rows), w


def lineage_consistency(transition_matrix, lineage, weights=None,
                        index=None, columns=None, labels=None):
    """Fraction of transition mass that points to known descendants.

    For every source cell type present in ``lineage``, the row-normalized
    transition mass falling on the source's known descendant types is
    computed.  The score is the weighted mean over sources (equal weights by
    default, reproducing the paper's direction-matrix score).

    Parameters
    ----------
    transition_matrix : DataFrame or 2D array
        Source x target transition / direction matrix.  Rows are normalized
        internally, so raw weights or row-normalized fractions are accepted.
    lineage : dict
        ``source -> set/list`` of known descendants (including intermediate
        steps).  Only sources present in the matrix are scored.
    weights : dict, pandas.Series, or array-like, optional
        Source weights (for example source cluster sizes).  A dict/Series is
        looked up by source label; an array may have one entry per matrix row
        or one entry per defined source.  Defaults to equal weights.
    index, columns : sequence, optional
        Labels for an array ``transition_matrix``.  ``columns`` defaults to
        ``index``.  Ignored for DataFrame input.
    labels : sequence, optional
        Convenience alias that sets both ``index`` and ``columns`` when they
        are not supplied.

    Returns
    -------
    float
        Weighted fraction in ``[0, 1]``, or ``NaN`` when no source is
        defined / has non-zero mass.
    """
    df = _transition_frame(transition_matrix, index=index, columns=columns,
                           labels=labels)
    sources, desc_sets, rows, w = _lineage_sources(df, lineage, weights)
    if not sources:
        return float("nan")
    pos = {c: j for j, c in enumerate(df.columns)}
    score = 0.0
    for row, desc, wi in zip(rows, desc_sets, w):
        if desc:
            score += wi * float(sum(row[pos[c]] for c in desc))
    total_w = float(w.sum())
    return float(score / total_w) if total_w > 0 else float("nan")


def top_target_accuracy(transition_matrix, lineage, weights=None,
                        index=None, columns=None, labels=None):
    """Fraction of sources whose dominant target is a known descendant.

    Parameters
    ----------
    transition_matrix : DataFrame or 2D array
        Source x target transition / direction matrix.
    lineage : dict
        ``source -> set/list`` of known descendants.
    weights : optional
        Source weights.  As in the paper's ``lineage_score``, the top-target
        accuracy itself is an unweighted fraction of defined sources; weights
        are used only to drop sources with zero weight.  When omitted every
        defined source with non-zero transition mass is scored.
    index, columns : sequence, optional
        Labels for array input (see :func:`lineage_consistency`).
    labels : sequence, optional
        Convenience alias that sets both ``index`` and ``columns``.

    Returns
    -------
    float
        ``NaN`` when no source is defined / has non-zero mass.
    """
    df = _transition_frame(transition_matrix, index=index, columns=columns,
                           labels=labels)
    sources, desc_sets, _, w = _lineage_sources(df, lineage, weights)
    keep = [(src, desc) for src, desc, wi in zip(sources, desc_sets, w)
            if wi > 0]
    if not keep:
        return float("nan")
    norm = _normalize_rows(df)
    correct = sum(1 for src, desc in keep if norm.loc[src].idxmax() in desc)
    return float(correct / len(keep))
