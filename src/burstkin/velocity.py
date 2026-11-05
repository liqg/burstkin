# -*- coding: utf-8 -*-
"""Burst velocity inference.

Compute per-gene velocity from BP3 burst parameters (kon/koff/ksyn) and kNN-smoothed
spliced/unspliced counts, then select velocity genes by scVelo-style HVG + R² + gamma
gating, and write per-cell velocity and a direction-coherence metric.

Covers only the steps needed for burst velocity itself (smoothing/formula/gene gating/coherence).
Visualizations such as the scVelo stream/velocity graph are done downstream by calling scVelo.

Depends on scvelo for moments smoothing and HVG (lazily imported; a hint is shown if absent).

Main functions:
    compute_burst_velocity  burst velocity computation and gene selection
    velocity_coherence      velocity direction-coherence metric (cosine)
    run_moments             scVelo kNN moments (public helper)
    smooth_velocity_field   kNN velocity-field smoothing (public helper)
"""
import warnings
from typing import List, Tuple

import numpy as np
import scanpy as sc
from scipy.sparse import csr_matrix, diags


# -------------------- 1. Internal helpers --------------------

def _as_dense(arr):
    """Convert a sparse array to a dense ndarray (float64)."""
    if hasattr(arr, "toarray"):
        return arr.toarray()
    return np.asarray(arr)


def _check_required(adata, spliced_key, unspliced_key):
    """Validate required inputs; raise a clear error when anything is missing."""
    need = ["kon", "koff", "ksyn", spliced_key, unspliced_key]
    missing = [k for k in need if k not in adata.layers]
    if missing:
        raise ValueError(
            "burstkin.velocity: missing required layers: "
            + ", ".join(missing)
            + " (run burstkin.predict and set spliced/unspliced layers)"
        )
    if "library_size" not in adata.obs and "counts" not in adata.layers:
        raise ValueError(
            "burstkin.velocity: obs['library_size'] or layers['counts'] required"
        )
    if "connectivities" not in adata.obsp and "X_pca" not in adata.obsm:
        print("  WARNING: no neighbors graph; will build one via PCA")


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


def _prediction_mask(adata, keys=("kon", "koff", "ksyn")):
    """Genes with usable burst-parameter predictions.

    ``burstkin.predict`` writes exact zeros outside the model's gene universe,
    so an all-zero parameter column means "not predicted" rather than "zero
    transcription".  kon and ksyn must be finite and positive in at least one
    cell; koff must be finite and non-negative (koff = 0 is a valid stable
    transcript, so it is not by itself a non-prediction).  This mask aligns the
    gate's candidate universe with the model universe; without it the gate can
    spend its whole candidate budget on genes that have no predictions.
    """
    n = adata.n_vars
    pred = np.ones(n, dtype=bool)
    for key in keys:
        X = adata.layers[key]
        if hasattr(X, "tocsr"):
            X = X.tocsr()
            finite = np.ones(n, dtype=bool)
            nonfinite = ~np.isfinite(X.data)
            if nonfinite.any():
                finite[np.unique(X.indices[nonfinite])] = False
            if key == "koff":
                negative = np.zeros(n, dtype=bool)
                neg = X.data < 0
                if neg.any():
                    negative[np.unique(X.indices[neg])] = True
                pred &= finite & ~negative
            else:
                pos = np.asarray((X > 0).sum(axis=0)).ravel() > 0
                pred &= pos & finite
        else:
            X = np.asarray(X)
            finite = np.isfinite(X).all(axis=0)
            if key == "koff":
                pred &= finite & (X >= 0).all(axis=0)
            else:
                pred &= finite & (X > 0).any(axis=0)
    return pred


def _build_shared_hvg(adata, n_top_genes, hvg_min_shared_counts):
    """Reproduce the legacy scVelo shared-HVG pipeline.

    Run on a temporary AnnData of total=spliced+unspliced:
    filter_genes -> normalize_per_cell -> log1p -> highly_variable_genes(seurat).

    The temporary object keeps the raw layers sparse (no dense copy of the
    transcriptome); the numerical result is unchanged.

    Returns
    -------
    hvg : np.ndarray[bool]
        (n_vars,) boolean mask, aligned with adata.var_names.
    tmp : AnnData
        Normalized temporary object (scvelo_overlap reuses it for scVelo's independent selection).
    """
    import scvelo as scv
    spl = adata.layers["spliced"]
    uns = adata.layers["unspliced"]
    spl = spl.tocsr() if hasattr(spl, "tocsr") else csr_matrix(np.asarray(spl))
    uns = uns.tocsr() if hasattr(uns, "tocsr") else csr_matrix(np.asarray(uns))
    total = (spl + uns).astype(np.float32).tocsr()
    tmp = sc.AnnData(X=total)
    tmp.obs_names = adata.obs_names
    tmp.var_names = adata.var_names
    tmp.layers["spliced"] = csr_matrix(spl.astype(np.float32))
    tmp.layers["unspliced"] = csr_matrix(uns.astype(np.float32))
    # official scVelo preprocessing (0.3.4: filter_and_normalize does not log, no n_top_genes)
    scv.pp.filter_and_normalize(tmp, min_shared_counts=hvg_min_shared_counts)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=n_top_genes, flavor="seurat")
    hvg = np.zeros(adata.n_vars, dtype=bool)
    hvg[np.isin(adata.var_names, tmp.var_names[tmp.var["highly_variable"]])] = True
    return hvg, tmp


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


# Backward-compatible private alias.
_run_moments = run_moments


_MOMENT_NORM_MODES = ("per_layer", "total_median")


def _exact_moment_operator(indices, n_neighbors=None, n_obs=None):
    """Directed exact-kNN operator with self, row-normalised.

    This matches the reference ``binary_self_loops`` operator: the exact kNN
    edges are binarised, self is forced on, and each row is normalised to sum
    to one.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 2:
        raise ValueError("exact neighbour indices must be 2-D")
    if n_neighbors is not None:
        indices = indices[:, :int(n_neighbors)]
    if np.any(indices < 0):
        raise ValueError("exact neighbour indices contain negative entries")
    n_obs = indices.shape[0] if n_obs is None else int(n_obs)
    rows = np.repeat(np.arange(indices.shape[0]), indices.shape[1])
    A = csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, indices.ravel())),
        shape=(n_obs, n_obs))
    A.sum_duplicates()
    A.data[:] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A.setdiag(1.0)
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1.0
    return (diags(1.0 / deg) @ A).astype(np.float32)


def _moment_operator(adata, n_neighbors, n_pcs):
    """Return scVelo's moments kNN operator for the current graph.

    When ``uns['burstkin_neighbor_indices']`` is present (the exact 30-NN
    graph written by ``preprocess_data``/``burst_velo``), the operator is the
    directed exact-kNN + self row-normalised operator, matching the reference
    ``binary_self_loops``.  Otherwise it falls back to scVelo's operator on
    ``obsp['connectivities']``: binarise, force self, row-normalise.

    ``scv.pp.moments`` does not use the fuzzy connectivities directly: it
    binarises the graph, forces a self connection (diagonal = 1) and
    row-normalises, so each cell's smoothed value is the mean over itself plus
    its neighbours.  This helper reproduces that operator without running
    ``scv.pp.moments``, which would renormalise pre-scaled spliced/unspliced
    layers per layer.
    """
    if "burstkin_neighbor_indices" in adata.uns:
        idx = np.asarray(adata.uns["burstkin_neighbor_indices"])
        if idx.ndim != 2 or idx.shape[0] != adata.n_obs:
            raise ValueError(
                "uns['burstkin_neighbor_indices'] must have shape "
                f"({adata.n_obs}, k); got {idx.shape}")
        return _exact_moment_operator(
            idx, n_neighbors=n_neighbors, n_obs=adata.n_obs)
    if "connectivities" not in adata.obsp:
        sc.tl.pca(adata, n_comps=n_pcs)
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)
    C = adata.obsp["connectivities"].tocsr().copy()
    C.sum_duplicates()
    # scVelo only subsets when the requested k is smaller than the graph's
    # declared k (0 when the metadata is absent -> keep the graph as is).
    graph_k = adata.uns.get("neighbors", {}).get("params", {}).get(
        "n_neighbors", 0)
    if n_neighbors is not None and graph_k and n_neighbors < graph_k:
        counts = np.diff(C.indptr)
        n_keep = int(min(counts.min(), n_neighbors))
        for row in np.flatnonzero(counts > n_keep):
            lo, hi = C.indptr[row], C.indptr[row + 1]
            order = np.argsort(C.data[lo:hi])[::-1]
            C.data[lo + order[n_keep:]] = 0.0
        C.eliminate_zeros()
    C = (C > 0).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C.setdiag(1.0)  # self is always included (scVelo behaviour)
    deg = np.asarray(C.sum(1)).ravel()
    deg[deg == 0] = 1.0
    return (diags(1.0 / deg) @ C).astype(np.float32)


def _total_median_moments(adata, universe_mask, n_neighbors, n_pcs):
    """Smooth per-cell total-normalised spliced/unspliced counts.

    For the HVG universe ``g``, ``T_cell = sum_g (spliced + unspliced)`` and
    ``factor = median(T) / T`` is applied to *both* layers (one factor per
    cell), so ``spliced_norm + unspliced_norm = median(T)`` and the raw
    ``U / (S + U)`` fraction is preserved before smoothing.  Moments are
    ``Ms = W @ spliced_norm`` and ``Mu = W @ unspliced_norm`` with ``W`` the
    row-normalised scVelo moments operator (self included; see
    :func:`_moment_operator`).  Only genes in ``universe_mask`` are
    normalised or smoothed; the returned full-gene arrays are zero elsewhere.

    Returns
    -------
    Ms, Mu : ndarray (n_obs, n_vars), float32
        Full-gene smoothed moments (zero outside the universe).
    ratio : ndarray (n_vars,), float64
        Per-gene unspliced fraction from the summed moments, zero outside
        the universe.
    """
    mask = np.asarray(universe_mask, dtype=bool)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise ValueError(
            "burstkin.velocity: moment_norm='total_median' requires a "
            "non-empty HVG universe")
    S = adata.layers["spliced"]
    U = adata.layers["unspliced"]
    S_h = S[:, idx]
    U_h = U[:, idx]
    sparse = hasattr(S_h, "tocsr")
    if sparse:
        S_h = S_h.tocsr()
        U_h = U_h.tocsr()
        T = np.asarray((S_h + U_h).sum(axis=1)).ravel().astype(np.float64)
    else:
        S_h = np.asarray(S_h)
        U_h = np.asarray(U_h)
        T = np.asarray(S_h + U_h, dtype=np.float64).sum(axis=1)
    if not np.isfinite(T).all():
        raise ValueError(
            "burstkin.velocity: non-finite per-cell total HVG counts "
            "in moment_norm='total_median'")
    if (T <= 0).any():
        bad = int(np.flatnonzero(T <= 0)[0])
        raise ValueError(
            "burstkin.velocity: cell "
            f"{adata.obs_names[bad]!r} has zero total HVG counts "
            f"(T = {T[bad]:g}); moment_norm='total_median' requires a "
            "positive spliced+unspliced total in every cell")
    m = float(np.median(T))
    if not np.isfinite(m) or m <= 0:
        raise ValueError(
            "burstkin.velocity: median total HVG count is not positive and "
            f"finite (m = {m:g}); moment_norm='total_median' is undefined")
    factor = m / T
    if sparse:
        S_norm = S_h.multiply(factor[:, None]).tocsr()
        U_norm = U_h.multiply(factor[:, None]).tocsr()
    else:
        S_norm = S_h * factor[:, None]
        U_norm = U_h * factor[:, None]

    W = _moment_operator(adata, n_neighbors, n_pcs)
    Ms_h = W @ S_norm
    Mu_h = W @ U_norm
    if hasattr(Ms_h, "toarray"):
        Ms_h = Ms_h.toarray()
        Mu_h = Mu_h.toarray()
    Ms_h = np.asarray(Ms_h, dtype=np.float32)
    Mu_h = np.asarray(Mu_h, dtype=np.float32)

    Ms = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float32)
    Mu = np.zeros_like(Ms)
    Ms[:, idx] = Ms_h
    Mu[:, idx] = Mu_h
    ratio = np.zeros(adata.n_vars, dtype=np.float64)
    u_sum = Mu_h.sum(axis=0, dtype=np.float64)
    s_sum = Ms_h.sum(axis=0, dtype=np.float64)
    ratio[idx] = u_sum / (u_sum + s_sum + 1e-10)
    return Ms, Mu, ratio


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


# Backward-compatible private alias.
_smooth_velocity_field = smooth_velocity_field


# -------------------- 2. Burst velocity computation --------------------

def compute_burst_velocity(adata, spliced_key="spliced", unspliced_key="unspliced",
                           n_neighbors=30, n_pcs=30, min_ratio_g=0.0, min_r2=0.01,
                           min_gamma=0.01, max_genes=700,
                           min_shared_counts=20,
                           n_top_genes=3000, hvg_min_shared_counts=20,
                           field_smooth_w=0.5, verbose=True, hvg_mask=None,
                           require_predictions=True,
                           moment_norm="total_median",
                           libsize_correction=True):
    """Compute per-cell-gene burst velocity and select velocity genes.

    Standardized residuals of the kNN-smoothed unspliced against the BP3 expectation
    ne = ksyn·pon·(lib/ts)·ratio_g and the Beta-Poisson variance Var[new]:

        Var[new] = ne + ne² · koff/[kon(kon + koff + 1)]
        v = (uns_s - ne) / sqrt(Var[new] + 1)

    If total RNA has mean mu and variance mu + mu²c, binomial thinning at any
    fraction rho gives Var[new] = rho·mu + rho²·mu²c = ne + ne²c, with
    ne = rho·mu. The variance therefore has no 1/rho factor.

    Gene selection (scVelo-style key criteria + cap):
        1) shared HVG (scVelo 3000 seurat) and, by default, the model universe
           (genes with finite, positive kon/koff/ksyn predictions)
        2) no ratio_g threshold by default (min_ratio_g=0.0; ratio_g remains in
           the velocity formula but is no longer used to exclude stable,
           high-expression genes such as globins)
        3) prediction R² > min_r2: absolute-scale check that ne
           (raw-count scale, ksyn·pon·(lib/ts)·ratio_g) predicts the
           median-normalised smoothed unspliced better than the gene mean.
           R² < 0 means the model cannot predict even the mean (systematic
           depth mismatch, model misspecification, ...); such genes cannot
           be used for velocity.  Degenerate genes (zero unspliced, constant
           smoothed profile) have R² = NaN and are excluded.
        4) direction gamma > min_gamma  (smoothed unspliced~spliced slope, per-cell normalized)
        5) value-based spliced/unspliced detection (explicit zeros are not detections)
        6) shared spliced+unspliced counts >= min_shared_counts
        7) keep at most max_genes (ranked by cross-cell std)

    After selection, each retained gene's velocity is optionally regressed on
    standardized log library size and replaced by its residual
    (``libsize_correction``).  This step does not change the selected genes.

    Parameters
    ----------
    adata : AnnData
        Must contain layers['kon'|'koff'|'ksyn'] (burstkin.predict output),
        layers[spliced_key]/[unspliced_key] (raw counts),
        obs['library_size'] or layers['counts'] (preprocess_data output),
        obsp['connectivities'] (optional; a graph is built automatically if absent).
        If ``adata.uns['burstkin_target_sum']`` is present (burstkin.train
        writes it), it must equal ``median(library_size)``; this is the depth
        reference shared with the model's velocity null.
    spliced_key, unspliced_key : str
        Layer names holding raw spliced/unspliced.
    n_neighbors, n_pcs : int
        ``n_neighbors`` selects the exact kNN depth when
        ``uns['burstkin_neighbor_indices']`` is present (the exact graph
        written by ``preprocess_data``/``burst_velo``); otherwise it is used
        only when a scanpy neighbour graph has to be built.  The moments and
        velocity smoothing use ``obsp['burstkin_connectivities']`` when
        present, falling back to ``obsp['connectivities']``.
    min_ratio_g : float, default=0.0
        Optional ratio_g floor. The default 0.0 disables the ratio filter;
        ratio_g is still used to compute the expected new-RNA fraction ne.
    min_r2, min_gamma : float
        Prediction-R² and directionality thresholds.  R² is the
        absolute-scale prediction check described above: genes whose
        absolute ne cannot beat the gene mean (R² <= 0) are excluded.
    max_genes : int
        Maximum number of retained velocity genes.
    min_shared_counts : int or None, default=20
        Minimum shared spliced+unspliced counts for a candidate velocity
        gene.  Counts are summed only in cells where both layers are positive.
        ``0`` or ``None`` disables this gate.
    n_top_genes, hvg_min_shared_counts : int
        scVelo shared-HVG parameters (ignored when `hvg_mask` is given).
    field_smooth_w : float
        V2 velocity-field smoothing weight (0 disables; 0.5 default: v_s=0.5·v+0.5·kNN mean,
        gene-space connectivities-weighted). Main swirl remedy, kills sub-neighborhood residual sign flips.
    verbose : bool
    hvg_mask : ndarray[bool] or None, optional
        Explicit candidate universe (aligned with ``adata.var_names``).  Use this
        to pass the model's training HVG universe instead of recomputing the
        scVelo shared HVG.  When None the scVelo shared HVG is built as before.
        For an already HVG-only object, pass an all-True mask so every gene is
        used (``burst_velo`` does this).
    require_predictions : bool, default=True
        Intersect the candidate universe with genes that carry finite, positive
        kon/koff/ksyn predictions.  This keeps the gate universe aligned with the
        model universe (fixes the silent zero-prediction genes that otherwise
        consume the candidate budget).
    moment_norm : {'per_layer', 'total_median'}, default='total_median'
        Moment normalization.  ``'total_median'`` (default) uses one common
        per-cell factor ``median(T) / T`` (with
        ``T = spliced + unspliced`` summed over the HVG universe) for both
        layers, so each cell's normalized HVG total equals ``median(T)`` and
        ``U/(S+U)`` is preserved before smoothing.  The normalized layers are
        smoothed with scVelo's moments graph operator (binarised
        ``obsp['connectivities']``, self forced to one, row-normalised); only
        HVG genes enter moments, ratio, gate and velocity.  For a full-gene
        input, non-HVG velocity entries remain zero and their moments/ratio
        are not computed.  ``layers['Ms']``/``layers['Mu']`` are written from
        the total-median moments in this mode.  ``'per_layer'`` is the opt-in
        legacy path: spliced and unspliced are independently library-size
        normalized by scVelo before kNN smoothing.
    libsize_correction : bool, default=True
        After gene selection, regress each retained gene's velocity on
        standardized ``log1p(library_size)`` and replace it with the residual
        before field smoothing.  The R²/gamma/shared-count gate and the
        ``max_genes`` cap are computed first and are unchanged;
        ``var['velocity_lib_r2']`` records the fraction of each selected
        gene's velocity variance explained by log library size.  Set False to
        keep the uncorrected velocity.

    Returns
    -------
    adata : AnnData
        Writes in place layers['velocity'] (full gene space, 0 outside the mask),
        var['velocity_genes'] (bool), var['velocity_r2'|'velocity_gamma'|'velocity_std'],
        var['velocity_hvg'] (bool, scVelo shared HVG), var['velocity_ratio_g'],
        var['velocity_predicted'] (bool, usable kon/koff/ksyn),
        var['velocity_candidate'] (bool, hvg & predicted),
        var['velocity_degenerate'] (bool, R^2 undefined),
        var['velocity_detected_spliced'|'velocity_detected_unspliced'] (bool, value-based),
        var['velocity_shared_counts'] (int, shared S+U support) and
        var['velocity_shared_pass'] (bool, >= min_shared_counts),
        var['velocity_lib_r2'] (float, velocity variance explained by log
        library size; NaN outside the selected genes),
        obs['velocity'] (per-cell mean velocity).
    """
    if moment_norm not in _MOMENT_NORM_MODES:
        raise ValueError(
            "burstkin.velocity: moment_norm must be one of "
            f"{_MOMENT_NORM_MODES}, got {moment_norm!r}")
    if not isinstance(libsize_correction, (bool, np.bool_)):
        raise TypeError("libsize_correction must be a bool")
    _check_required(adata, spliced_key, unspliced_key)
    if spliced_key != "spliced":
        adata.layers["spliced"] = adata.layers[spliced_key]
    if unspliced_key != "unspliced":
        adata.layers["unspliced"] = adata.layers[unspliced_key]

    # 1) Candidate universe: explicit mask if given, else scVelo shared HVG.
    #    The universe must be aligned with the model prediction universe,
    #    otherwise genes without kon/koff/ksyn enter the gate with ne=0 and
    #    either fail R^2 for the wrong reason or (if degenerate) pass spuriously.
    if hvg_mask is None:
        shared_hvg, _ = _build_shared_hvg(adata, n_top_genes, hvg_min_shared_counts)
    else:
        shared_hvg = np.asarray(hvg_mask, dtype=bool).copy()
        if shared_hvg.shape != (adata.n_vars,):
            raise ValueError(
                "burstkin.velocity: hvg_mask must have shape (n_vars,), got "
                f"{shared_hvg.shape} vs ({adata.n_vars},)")
    pred_mask = (_prediction_mask(adata) if require_predictions
                 else np.ones(adata.n_vars, dtype=bool))
    cand_mask = shared_hvg & pred_mask
    if verbose and require_predictions:
        n_hvg = int(shared_hvg.sum())
        print(f"  candidate universe: {int(cand_mask.sum())} genes "
              f"(shared HVG {n_hvg}, predicted {int(pred_mask.sum())}, "
              f"HVG x predicted {int(cand_mask.sum())})")
        if n_hvg and cand_mask.sum() < 0.5 * n_hvg:
            print("  WARNING: prediction coverage of the HVG universe is below "
                  "50% — the gate is restricted to the model universe; pass "
                  "hvg_mask to evaluate a different candidate set")

    # 2) raw detection gate (must precede moments, uses raw counts; float32 is
    #    enough, saves memory on many genes).  Value-based: explicit zeros are
    #    not detections (getnnz would count them).
    uns_raw = adata.layers["unspliced"]
    spl_raw = adata.layers["spliced"]
    det_u = _detected_from_raw(uns_raw)
    det_s = _detected_from_raw(spl_raw)
    # Shared spliced+unspliced support: summed only in cells where both
    # layers are positive, so a gene detected in many cells but never with
    # both species does not pass the velocity gate.
    shared_counts = _shared_counts(spl_raw, uns_raw)
    shared_ok = _shared_count_mask(shared_counts, min_shared_counts)

    # 3) kNN smoothing.  The default per-layer branch is the existing scVelo
    #    moments path, unchanged.  The opt-in total-median branch applies one
    #    per-cell factor to both layers over the HVG universe and smooths it
    #    with the same moments graph operator (never scVelo moments on
    #    pre-scaled layers, which would renormalise each layer again).
    if moment_norm == "per_layer":
        uns_s, spl_s = _run_moments(adata, n_pcs, n_neighbors)
        total_s = uns_s + spl_s
        ratio_g = uns_s.sum(axis=0) / (total_s.sum(axis=0) + 1e-10)
    else:
        Ms_tn, Mu_tn, ratio_g = _total_median_moments(
            adata, shared_hvg, n_neighbors, n_pcs)
        spl_s, uns_s = Ms_tn, Mu_tn
        adata.layers["Ms"] = Ms_tn
        adata.layers["Mu"] = Mu_tn

    # 4) burst velocity formula
    kon = adata.layers["kon"]
    koff = adata.layers["koff"]
    ksyn = adata.layers["ksyn"]
    pon = kon / (kon + koff + 1e-10)
    if "library_size" in adata.obs:
        lib = _as_dense(adata.obs["library_size"].values[:, None])
    else:
        lib = _as_dense(adata.layers["counts"]).sum(axis=1, keepdims=True)
    # The model and velocity must share one depth reference.  Training stores
    # median(library_size) in adata.uns['burstkin_target_sum']; enforce that it
    # equals this object's median before using it.  A mismatch would rescale
    # ne and invalidate the raw-R^2 null.
    ts_median = float(np.median(lib))
    stored_target = adata.uns.get("burstkin_target_sum", None)
    if stored_target is None:
        ts = ts_median
    else:
        ts = float(stored_target)
        if not np.isfinite(ts) or ts <= 0:
            raise ValueError(
                "adata.uns['burstkin_target_sum'] must be finite and positive")
        if not np.isclose(ts, ts_median, rtol=1e-6, atol=1e-6):
            raise ValueError(
                "adata.uns['burstkin_target_sum'] = "
                f"{ts:.6g} does not match median(library_size) = "
                f"{ts_median:.6g}. The velocity null requires the model's "
                "training target_sum to equal the median total library of "
                "this object; use matching data or remove the stale key.")
    flux = ksyn * pon * (lib / ts)
    ne = flux * ratio_g[np.newaxis, :]
    # Binomial thinning: Var[new] = rho*mu + rho^2*mu^2*c = ne + ne^2*c.
    # There is no 1/ratio_g factor (ratio_g is a fraction, not a variance scale).
    var_new = ne + ne ** 2 * koff / (kon * (kon + koff + 1) + 1e-10)
    v_burst = (uns_s - ne) / np.sqrt(var_new + 1)

    # 5) scVelo-style key criteria
    vg_mask = ratio_g > min_ratio_g
    # R^2 gate: an absolute-scale prediction check.  ne is on the raw-count
    # scale (ksyn*pon*lib/ts*ratio_g) while uns_s is the median-normalised
    # smoothed unspliced.  A gene passes only if the absolute ne predicts its
    # unspliced level better than the gene's own mean.  R^2 < 0 means the
    # model cannot predict even the mean (systematic depth mismatch, model
    # misspecification, ...); such genes are not usable for velocity.
    ss_tot = ((uns_s - uns_s.mean(axis=0)) ** 2).sum(axis=0)
    ss_res = ((uns_s - ne) ** 2).sum(axis=0)
    # Degenerate genes: no unspliced counts at all, a constant smoothed
    # profile (zero variance -> 0/0), or non-finite values.  Their R^2 is
    # undefined; set it to NaN instead of "1 - 0/1e-10 = 1.0".
    u_sum_raw = np.asarray(uns_raw.sum(axis=0)).ravel()
    mu_max = np.abs(uns_s).max(axis=0)
    mu_range = uns_s.max(axis=0) - uns_s.min(axis=0)
    # Relative tolerance: a constant profile picks up ~1e-7 float32 noise after
    # kNN smoothing, so `range == 0` alone would miss it.
    constant = mu_range <= 1e-6 * np.maximum(1.0, mu_max)
    degenerate = ((u_sum_raw <= 0)
                  | constant
                  | ~np.isfinite(uns_s).all(axis=0)
                  | ~np.isfinite(ne).all(axis=0))
    r2_g = np.full(adata.n_vars, np.nan, dtype=np.float64)
    ok = ~degenerate
    if ok.any():
        r2_g[ok] = 1.0 - ss_res[ok] / (ss_tot[ok] + 1e-10)
    uns_n = uns_s / (uns_s.sum(axis=1, keepdims=True) + 1e-10)
    spl_n = spl_s / (spl_s.sum(axis=1, keepdims=True) + 1e-10)
    gamma_g = (spl_n * uns_n).sum(axis=0) / ((spl_n * spl_n).sum(axis=0) + 1e-10)
    velo_key = ((r2_g > min_r2) & np.isfinite(r2_g)
                & (gamma_g > min_gamma) & det_u & det_s)
    mask_v = cand_mask & vg_mask & velo_key & shared_ok

    # 6) cap ≤ max_genes (by cross-cell std; do not argsort globally or -1 entries get picked)
    gvs = np.nanstd(v_burst, axis=0)
    gvs[~mask_v] = -1.0
    if mask_v.sum() > max_genes:
        _cand = np.where(mask_v)[0]
        _keep = _cand[np.argsort(gvs[_cand])[::-1][:max_genes]]
        mask_v = np.zeros(adata.n_vars, dtype=bool)
        mask_v[_keep] = True
        gvs[~mask_v] = -1.0

    # 7) write out (optional V2 field smoothing before writing: gene-space kNN mixing of the velocity field)
    vh = np.nan_to_num(v_burst[:, mask_v], nan=0.0)
    v_full = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float32)
    v_full[:, mask_v] = vh
    # Library-size correction is applied only to the selected genes and only
    # after the gate and the max_genes cap, so it never changes the selection.
    lib_r2 = np.full(adata.n_vars, np.nan, dtype=np.float64)
    if libsize_correction and mask_v.any():
        residual, lib_r2_sel = _libsize_residualize(v_full[:, mask_v], lib)
        v_full[:, mask_v] = residual.astype(np.float32)
        lib_r2[mask_v] = lib_r2_sel
        if verbose:
            finite = np.isfinite(lib_r2_sel)
            share = (float(np.mean(lib_r2_sel[finite]))
                     if finite.any() else float("nan"))
            print(f"  library-size correction: {int(mask_v.sum())} genes; "
                  f"mean velocity variance explained by log(lib) = "
                  f"{share:.3f}")
    if field_smooth_w > 0:
        v_full = _smooth_velocity_field(v_full, adata, w=field_smooth_w)
    adata.layers["velocity"] = v_full
    adata.var["velocity_genes"] = mask_v
    adata.var["velocity_r2"] = r2_g
    adata.var["velocity_gamma"] = gamma_g
    adata.var["velocity_std"] = gvs
    adata.var["velocity_hvg"] = shared_hvg       # scVelo shared HVG (for scVelo's independent selection)
    adata.var["velocity_predicted"] = pred_mask  # usable kon/koff/ksyn
    adata.var["velocity_candidate"] = cand_mask  # hvg & predicted
    adata.var["velocity_degenerate"] = degenerate  # r2 undefined (NaN)
    adata.var["velocity_detected_spliced"] = det_s    # value-based
    adata.var["velocity_detected_unspliced"] = det_u  # value-based
    adata.var["velocity_shared_counts"] = shared_counts  # S+U where both > 0
    adata.var["velocity_shared_pass"] = shared_ok        # >= min_shared_counts
    adata.var["velocity_lib_r2"] = lib_r2        # velocity variance explained by log lib
    adata.var["velocity_ratio_g"] = ratio_g      # smoothed unspliced ratio (reused for diagnostics)
    if mask_v.sum() == 0:
        adata.obs["velocity"] = np.nan
        print("  WARNING: no velocity genes selected — loosen thresholds or check inputs")
        return adata
    vc = np.nanmean(v_full[:, mask_v], axis=1)   # use the smoothed field (consistent with the written layer)
    adata.obs["velocity"] = vc

    if verbose:
        coh = _coherence_from(v_full[:, mask_v], adata)
        print(f"burst velocity genes: {mask_v.sum()}  v>0: {(vc > 0).mean() * 100:.0f}%")
        finite_r2 = np.isfinite(r2_g)
        print(f"  r2_g>{min_r2}: {int(((r2_g > min_r2) & finite_r2).sum())} "
              f"(of {int(finite_r2.sum())} finite; "
              f"{int(degenerate.sum())} degenerate set to NaN)  "
              f"gamma_g>{min_gamma}: {int((gamma_g > min_gamma).sum())}")
        print(f"  coherence: {coh:.4f} (field_smooth_w={field_smooth_w}, scVelo reference ~0.71)")
    return adata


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
    vb = _as_dense(adata.layers[vkey])[:, mask]
    return _coherence_from(vb, adata)

