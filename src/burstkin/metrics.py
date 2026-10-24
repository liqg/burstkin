# -*- coding: utf-8 -*-
"""Evaluation metrics for burst parameters, denoising and network structure.

This module collects the metrics used in the paper that were previously only
implemented in analysis scripts:

* :func:`calibration` -- per-gene mean/variance calibration of estimates.
* :func:`reconstruction_error` -- per-gene and per-cell MSE / normalized MSE
  between a prediction and observed matrix.
* :func:`knn_retention` -- overlap of a network's per-cell kNN sets with a
  reference expression network, using the paper's common pipeline
  (library-size normalization -> log1p -> 2,000 HVGs -> PCA(50) -> kNN(30)).
* :func:`gene_shuffle_curve` -- kNN retention as a function of the fraction of
  genes whose non-zero counts are shuffled, plus the chance level.

The embedding/metric functions use scanpy for normalization, HVG selection,
PCA and neighbor construction; scanpy is an existing dependency of burstkin.

Depth conventions are explicit: :func:`calibration` and
:func:`reconstruction_error` operate on the arrays they are given and do not
residualise library size.  Pass depth-residualised values if that is the
intended comparison.
"""

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy.sparse import csr_matrix, issparse

__all__ = [
    "calibration",
    "reconstruction_error",
    "knn_retention",
    "gene_shuffle_curve",
]


# ---------------------------------------------------------------------------
# parameter calibration
# ---------------------------------------------------------------------------

def _calibration_summary(est, obs, min_value):
    """Slopes/correlations for mean and variance of per-gene values."""
    good_m = (obs > min_value) & (est > min_value) & np.isfinite(est) & np.isfinite(obs)
    good_v = (obs > min_value) & (est > min_value) & np.isfinite(est) & np.isfinite(obs)
    n_mean = int(good_m.sum())
    n_var = int(good_v.sum())

    def _slope_r(x, y):
        if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
            return float("nan"), float("nan")
        slope = float(np.polyfit(x, y, 1)[0])
        r = float(np.corrcoef(x, y)[0, 1])
        return slope, r

    mean_slope, mean_r = _slope_r(est[good_m], obs[good_m])
    with np.errstate(divide="ignore", invalid="ignore"):
        lx = np.log10(est[good_v])
        ly = np.log10(obs[good_v])
    var_slope, var_r = _slope_r(lx, ly)

    if n_mean:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = obs[good_m] / est[good_m]
        median_ratio = float(np.median(ratio))
    else:
        median_ratio = float("nan")

    return {
        "mean_slope": mean_slope,
        "mean_r": mean_r,
        "var_slope": var_slope,
        "var_r": var_r,
        "median_ratio": median_ratio,
        "n": n_mean,
        "n_mean": n_mean,
        "n_var": n_var,
    }


def calibration(est, obs, min_value=0.01):
    """Score per-gene mean and variance calibration.

    Parameters
    ----------
    est, obs : array-like
        Either two cell x gene matrices of the same shape, or two 1D per-gene
        arrays (already summarized values, for example per-gene means).
        For 2D input, per-gene means and population variances (``ddof=0``)
        are computed over cells.
    min_value : float, default=0.01
        Genes with a mean or variance at or below this value are excluded
        (and non-finite values are always excluded).

    Returns
    -------
    dict
        ``mean_slope`` / ``mean_r``
            Slope of the regression of observed on estimated per-gene means
            (1.0 = perfect calibration) and the Pearson correlation.
        ``var_slope`` / ``var_r``
            Slope of ``log10(observed variance)`` on
            ``log10(estimated variance)`` and the Pearson correlation.
        ``median_ratio``
            Median of ``observed_mean / estimated_mean`` over the genes used
            for the mean comparison (1.0 means no global scale bias).
        ``n``
            Number of genes used for the mean comparison.  ``n_mean`` and
            ``n_var`` are also returned; for 1D input the variance metrics
            are ``NaN`` and ``n_var`` is 0 because variances are unavailable.

    Notes
    -----
    Library size is not handled here: the arrays are compared on whatever
    scale they are supplied.  The paper compares depth-normalized means /
    variances (and log-transformed variances for the variance slope); apply
    the same normalization / residualisation to both inputs before calling.
    """
    est = np.asarray(est, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    if est.shape != obs.shape:
        raise ValueError(f"est and obs shapes differ: {est.shape} vs {obs.shape}")

    if est.ndim == 2:
        est_mean = est.mean(axis=0)
        obs_mean = obs.mean(axis=0)
        est_var = est.var(axis=0, ddof=0)
        obs_var = obs.var(axis=0, ddof=0)
    elif est.ndim == 1:
        # Already per-gene summaries; variance metrics are not defined.
        est_mean, obs_mean = est, obs
        empty = np.array([], dtype=np.float64)
        est_var, obs_var = empty, empty
    else:
        raise ValueError("est and obs must be 1D per-gene or 2D cell x gene arrays")

    out = _calibration_summary(est_mean, obs_mean, min_value)
    if est_var.size and obs_var.size:
        var_out = _calibration_summary(est_var, obs_var, min_value)
        out["var_slope"] = var_out["var_slope"]
        out["var_r"] = var_out["var_r"]
        out["n_var"] = var_out["n_var"]
    else:
        out["var_slope"] = float("nan")
        out["var_r"] = float("nan")
        out["n_var"] = 0
    # ``n`` is the primary (mean) gene count in both cases.
    out["n"] = out["n_mean"]
    return out


# ---------------------------------------------------------------------------
# reconstruction error
# ---------------------------------------------------------------------------

def _dense_2d(x, name):
    """Convert a dense/sparse matrix or a 1D vector to a dense 2D array."""
    if issparse(x):
        x = x.toarray()
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 1D or 2D array, got ndim={arr.ndim}")
    return arr


def _gene_mask(n_genes, mask):
    """Resolve a boolean or integer gene mask."""
    if mask is None:
        return np.ones(n_genes, dtype=bool)
    m = np.asarray(mask)
    if m.ndim != 1:
        raise ValueError("mask must be a 1D boolean array or integer gene index")
    if m.dtype == bool:
        if m.size != n_genes:
            raise ValueError(
                f"boolean mask has length {m.size}, expected {n_genes} genes")
        return m
    if not np.issubdtype(m.dtype, np.integer):
        raise TypeError("mask must contain booleans or integer gene positions")
    if m.size and (m.min() < 0 or m.max() >= n_genes):
        raise IndexError("mask gene index out of range")
    out = np.zeros(n_genes, dtype=bool)
    out[m.astype(np.int64)] = True
    return out


def reconstruction_error(pred, obs, mask=None, normalize=True):
    """Per-gene and per-cell reconstruction error between prediction and data.

    Parameters
    ----------
    pred, obs : array-like
        Matrices with the same shape (cells x genes).  1D vectors are treated
        as a single gene.
    mask : array-like of bool or int, optional
        Gene mask (boolean of length ``n_genes`` or integer positions).
        ``None`` uses all genes.
    normalize : bool, default=True
        Also return normalized MSE, defined as MSE divided by the mean squared
        observed value (``mean(obs**2)``) for that gene or cell.  This puts
        genes/cells of different expression levels on a comparable scale.

    Returns
    -------
    dict
        ``per_gene_mse``, ``per_gene_nmse``
            Arrays over the masked genes (``nmse`` is ``None`` when
            ``normalize=False``).
        ``per_observation_mse``, ``per_observation_nmse``
            Arrays over cells (``nmse`` is ``None`` when ``normalize=False``).
        ``mse``, ``nmse``
            Overall scalar MSE and, when requested, normalized MSE over all
            masked entries.
        ``n_genes``, ``n_observations``
            Sizes of the masked arrays.

    Notes
    -----
    This is a reconstruction error on aligned matrices.  It is **not** the
    molecular cross-validation (MCV) protocol: MCV requires splitting each
    cell's UMIs into two independent Poisson halves, denoising one half and
    scoring the other.  Construct that split in the caller and pass the
    predicted and held-out halves here.  The same applies to depth: no
    library-size normalization or residualisation is performed.
    """
    pred = _dense_2d(pred, "pred")
    obs = _dense_2d(obs, "obs")
    if pred.shape != obs.shape:
        raise ValueError(f"pred and obs shapes differ: {pred.shape} vs {obs.shape}")

    keep = _gene_mask(obs.shape[1], mask)
    if not keep.any():
        raise ValueError("mask selects no genes")
    pred = pred[:, keep]
    obs = obs[:, keep]

    sq = (pred - obs) ** 2
    per_gene_mse = sq.mean(axis=0)
    per_obs_mse = sq.mean(axis=1)
    mse = float(sq.mean())

    if normalize:
        gene_denom = (obs ** 2).mean(axis=0)
        obs_denom = (obs ** 2).mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_gene_nmse = np.where(gene_denom > 0, per_gene_mse / gene_denom, np.nan)
            per_obs_nmse = np.where(obs_denom > 0, per_obs_mse / obs_denom, np.nan)
            overall_denom = float((obs ** 2).mean())
            nmse = mse / overall_denom if overall_denom > 0 else float("nan")
    else:
        per_gene_nmse = None
        per_obs_nmse = None
        nmse = None

    return {
        "per_gene_mse": per_gene_mse,
        "per_gene_nmse": per_gene_nmse,
        "per_observation_mse": per_obs_mse,
        "per_observation_nmse": per_obs_nmse,
        "mse": mse,
        "nmse": nmse,
        "n_genes": int(keep.sum()),
        "n_observations": int(obs.shape[0]),
    }


# ---------------------------------------------------------------------------
# network structure: kNN retention and gene-shuffle baseline
# ---------------------------------------------------------------------------

def _matrix_from_layer(adata, layer):
    """Return ``adata.X`` or a named layer as CSR float32 counts."""
    if layer is None or layer == "X":
        mat = adata.X
    elif layer in adata.layers:
        mat = adata.layers[layer]
    else:
        raise ValueError(f"layer '{layer}' not found in AnnData")
    if issparse(mat):
        X = mat.tocsr().astype(np.float32)
    else:
        X = csr_matrix(np.asarray(mat, dtype=np.float32))
    if X.data.size and not np.isfinite(X.data).all():
        raise ValueError(f"layer '{layer}' contains non-finite values")
    if X.data.size and (X.data < 0).any():
        raise ValueError(f"layer '{layer}' contains negative values")
    return X


def _knn_sets(X, n_neighbors, n_top_genes, n_pcs):
    """Embed cells with the paper pipeline and return top-k neighbour sets.

    Pipeline: normalize_total to the median library size -> log1p -> HVG
    (seurat, ``n_top_genes``) -> PCA (``n_pcs``, arpack) -> kNN
    (``n_neighbors``).  The returned sets exclude self and are ordered by
    distance.
    """
    n_cells, n_vars = X.shape
    if n_cells < 3:
        raise ValueError("kNN retention needs at least 3 cells")
    if n_vars < 2:
        raise ValueError("kNN retention needs at least 2 genes")

    a = AnnData(X=X.copy())
    lib = np.asarray(a.X.sum(axis=1)).ravel()
    if (lib <= 0).any():
        raise ValueError("every cell must have a positive total count")
    sc.pp.normalize_total(a, target_sum=float(np.median(lib)))
    sc.pp.log1p(a)

    n_hvg = int(min(n_top_genes, n_vars))
    sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, flavor="seurat")

    n_comps = int(min(n_pcs, n_cells - 1, n_vars - 1))
    if n_comps < 1:
        raise ValueError("not enough cells/genes for PCA")
    sc.tl.pca(a, n_comps=n_comps, svd_solver="arpack", random_state=0)

    k = int(min(n_neighbors, n_cells - 1))
    if k < 1:
        raise ValueError("n_neighbors must be at least 1")
    sc.pp.neighbors(a, n_neighbors=k, n_pcs=n_comps, use_rep="X_pca",
                    random_state=0)

    D = a.obsp["distances"].tocsr()
    sets = []
    for i in range(n_cells):
        lo, hi = D.indptr[i], D.indptr[i + 1]
        idx = D.indices[lo:hi]
        dist = D.data[lo:hi]
        keep = idx != i
        idx, dist = idx[keep], dist[keep]
        if idx.size > k:
            cand = np.argpartition(dist, k - 1)[:k]
            idx = idx[cand[np.argsort(dist[cand], kind="stable")]]
        else:
            idx = idx[np.argsort(dist, kind="stable")]
        sets.append(set(np.asarray(idx, dtype=np.int64).tolist()))
    return sets, k


def _mean_overlap(sets_a, sets_b, k):
    """Mean fraction of a cell's kNN set shared with the reference set."""
    return float(np.mean([len(a & b) / k for a, b in zip(sets_a, sets_b)]))


def knn_retention(adata, layer, n_neighbors=30, n_top_genes=2000, n_pcs=50,
                  reference_layer=None):
    """kNN-set retention of one network against a reference network.

    Both matrices are embedded with the paper's common pipeline (median
    library-size normalization -> log1p -> ``n_top_genes`` HVGs -> PCA ->
    kNN), and the score is the mean overlap of each cell's top-k neighbour set
    with its reference top-k set (1.0 = identical neighbourhoods).

    Parameters
    ----------
    adata : AnnData
    layer : str
        Layer to score (or ``"X"`` for ``adata.X``).
    n_neighbors : int, default=30
        k for the kNN sets (capped at ``n_obs - 1``).
    n_top_genes : int, default=2000
        Number of HVGs (capped at ``n_vars``).
    n_pcs : int, default=50
        PCA components (capped by ``n_obs - 1`` and ``n_vars - 1``).
    reference_layer : str, optional
        Reference network.  Defaults to ``layers['counts']`` when present,
        otherwise ``X``.

    Returns
    -------
    float
        Mean kNN overlap in ``[0, 1]``.  Returns 1.0 when the scored and
        reference matrices are the same layer.

    Notes
    -----
    This follows ``paper/scripts/fibsck_metrics.py``: scanpy builds the
    normalized graph, HVG selection is Seurat-flavoured, PCA uses arpack, and
    neighbours are computed on ``X_pca``.  Runtime is dominated by
    PCA/neighbors on the full cell set.
    """
    if reference_layer is None:
        ref = "counts" if "counts" in adata.layers else "X"
    else:
        ref = reference_layer
    if layer == ref:
        return 1.0

    sets_ref, k = _knn_sets(_matrix_from_layer(adata, ref),
                            n_neighbors, n_top_genes, n_pcs)
    sets, k2 = _knn_sets(_matrix_from_layer(adata, layer),
                         n_neighbors, n_top_genes, n_pcs)
    return _mean_overlap(sets, sets_ref, min(k, k2))


def _permute_columns(X, fraction, rng):
    """Reassign the non-zero values of a random gene fraction to random cells.

    Mirrors ``permute_columns`` in ``paper/scripts/fibsck_metrics.py``: genes
    are selected once, and each selected gene keeps its number of detected
    cells and its multiset of non-zero values, but those values move to a
    random set of cells.  Genes with fewer than two non-zero values are left
    unchanged (a permutation cannot change them sensibly).
    """
    Y = X.tocsr().copy().tocsc()
    n_cells = Y.shape[0]
    n_sel = int(fraction * Y.shape[1])
    if n_sel <= 0:
        return Y.tocsr()
    sel = np.sort(rng.choice(Y.shape[1], size=n_sel, replace=False))
    for j in sel:
        lo, hi = int(Y.indptr[j]), int(Y.indptr[j + 1])
        k = hi - lo
        if k >= 2:
            Y.indices[lo:hi] = rng.choice(n_cells, size=k, replace=False)
    Y.sort_indices()
    return Y.tocsr()


def gene_shuffle_curve(adata, layer="counts", fractions=(0.1, 0.2, 0.3, 0.4,
                                                         0.5, 0.6, 0.7, 0.8,
                                                         0.9, 1.0),
                       n_neighbors=30, seed=0):
    """kNN retention as genes are progressively shuffled.

    For each fraction ``f``, the non-zero values of a random ``f`` fraction of
    genes are reassigned to random cells (detection rate and value multiset
    preserved), the cells are re-embedded with the paper pipeline, and the
    mean kNN overlap with the unshuffled network is computed.  A final chance
    row shifts every reference neighbour set by a fixed cell offset.

    Parameters
    ----------
    adata : AnnData
    layer : str, default="counts"
        Counts layer to shuffle (``"X"`` for ``adata.X``).
    fractions : sequence of float, default=(0.1, ..., 1.0)
        Fractions of genes to shuffle.
    n_neighbors : int, default=30
        k for the kNN sets (capped at ``n_obs - 1``).
    seed : int, default=0
        Seed for ``numpy.random.default_rng``.

    Returns
    -------
    pandas.DataFrame
        One row per fraction with columns ``fraction``, ``knn`` and ``kind``
        (``"perm"``), plus a final ``kind="chance"`` row whose ``fraction`` is
        ``NaN``.  A ``chance`` column repeats the chance value on every row.

    Notes
    -----
    Runtime grows linearly with the number of fractions because each fraction
    runs HVG selection, PCA and kNN construction.  Use a subset of fractions
    for quick checks.
    """
    fractions = [float(f) for f in fractions]
    bad = [f for f in fractions if not (0.0 <= f <= 1.0)]
    if bad:
        raise ValueError(f"fractions must be in [0, 1]; got {bad}")

    X = _matrix_from_layer(adata, layer)
    ref_sets, k = _knn_sets(X, n_neighbors, 2000, 50)

    rows = []
    for f in fractions:
        if f == 0.0:
            # No genes shuffled: the network is identical to the reference.
            rows.append({"fraction": f, "knn": 1.0, "kind": "perm"})
            continue
        # As in the paper, each fraction starts from the same seed; the gene
        # subset and its reassignment are therefore reproducible per fraction.
        rng = np.random.default_rng(seed)
        shuffled = _permute_columns(X, f, rng)
        sets, k2 = _knn_sets(shuffled, n_neighbors, 2000, 50)
        rows.append({"fraction": f,
                     "knn": _mean_overlap(sets, ref_sets, min(k, k2)),
                     "kind": "perm"})

    # Chance level: shift every reference neighbour set by a fixed offset.
    n_cells = X.shape[0]
    offset = 1000 % n_cells
    if offset == 0:
        offset = 1
    shifted = [{(j + offset) % n_cells for j in s} for s in ref_sets]
    chance = _mean_overlap(shifted, ref_sets, k)
    rows.append({"fraction": float("nan"), "knn": chance, "kind": "chance"})

    out = pd.DataFrame(rows, columns=["fraction", "knn", "kind"])
    out["chance"] = chance
    return out
