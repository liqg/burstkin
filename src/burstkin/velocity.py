# -*- coding: utf-8 -*-
"""Burst velocity inference.

Compute per-gene velocity from BP3 burst parameters (kon/koff/ksyn) and kNN-smoothed
spliced/unspliced counts, then select velocity genes by scVelo-style HVG + R² + gamma
gating (ribosomal genes excluded), and write per-cell velocity and a direction-coherence metric.

Covers only the steps needed for burst velocity itself (smoothing/formula/gene gating/coherence).
Visualizations such as the scVelo stream/velocity graph are done in the notebook by calling scvelo.

Depends on scvelo for moments smoothing and HVG (lazily imported; a hint is shown if absent).

Main functions:
    compute_burst_velocity  burst velocity computation and gene selection
    velocity_coherence      velocity direction-coherence metric (cosine)
    run_moments             scVelo kNN moments (public helper)
    smooth_velocity_field   kNN velocity-field smoothing (public helper)

Reference: scripts/gastrulation_e75_velocity.ipynb (validated: 700 genes, coherence ~0.68)
"""
import numpy as np
import scanpy as sc
from scipy.sparse import csr_matrix
from typing import List, Tuple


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


def _exclude_ribo(adata):
    """Ribosomal gene mask (RPS/RPL/MRPS/MRPL prefixes, case-insensitive)."""
    gn = np.array([str(g).upper() for g in adata.var_names])
    return np.array([
        g.startswith("RPS") or g.startswith("RPL")
        or g.startswith("MRPS") or g.startswith("MRPL")
        for g in gn
    ])


def _build_shared_hvg(adata, n_top_genes, hvg_min_shared_counts):
    """Reproduce the notebook's scVelo shared-HVG pipeline.

    Run on a temporary AnnData of total=spliced+unspliced:
    filter_genes -> normalize_per_cell -> log1p -> highly_variable_genes(seurat).

    Returns
    -------
    hvg : np.ndarray[bool]
        (n_vars,) boolean mask, aligned with adata.var_names.
    tmp : AnnData
        Normalized temporary object (scvelo_overlap reuses it for scVelo's independent selection).
    """
    import scvelo as scv
    uns_raw = _as_dense(adata.layers["unspliced"])
    spl_raw = _as_dense(adata.layers["spliced"])
    total = spl_raw + uns_raw
    tmp = sc.AnnData(X=csr_matrix(total.astype(np.float32)))
    tmp.obs_names = adata.obs_names
    tmp.var_names = adata.var_names
    tmp.layers["spliced"] = csr_matrix(spl_raw.astype(np.float32))
    tmp.layers["unspliced"] = csr_matrix(uns_raw.astype(np.float32))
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


def _coherence_from(vb, adata):
    """Direction coherence: mean cosine between z-scored per-cell velocity and its kNN-mean direction."""
    vb = np.nan_to_num(vb).astype(np.float64)
    conn = adata.obsp["connectivities"]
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
    (gene space, connectivities-weighted). This is the main remedy for swirls:
    it removes sub-neighborhood-scale per-gene residual sign flips (the direct
    source of swirls) without moving the macro direction.

    Parameters
    ----------
    v : ndarray, shape (n_obs, n_vars)
        Dense per-cell velocity field.
    adata : AnnData
        Must contain ``obsp['connectivities']``.
    w : float, default=0.5
        Weight of the cell's own velocity; ``1 - w`` is the kNN mean.

    Returns
    -------
    ndarray, shape (n_obs, n_vars), dtype float32
        Smoothed velocity field.
    """
    conn = adata.obsp["connectivities"].tocsr()
    deg = np.asarray(conn.sum(1)).ravel()
    deg[deg == 0] = 1.0
    nbr_mean = conn @ v / deg[:, None]
    return (w * v + (1 - w) * nbr_mean).astype(np.float32)


# Backward-compatible private alias.
_smooth_velocity_field = smooth_velocity_field


# -------------------- 2. Burst velocity computation --------------------

def compute_burst_velocity(adata, spliced_key="spliced", unspliced_key="unspliced",
                           n_neighbors=30, n_pcs=30, min_ratio_g=0.0, min_r2=0.01,
                           min_gamma=0.01, max_genes=700, exclude_ribosomal=True,
                           n_top_genes=2000, hvg_min_shared_counts=20,
                           field_smooth_w=0.5, verbose=True):
    """Compute per-cell-gene burst velocity and select velocity genes.

    Standardized residuals of the kNN-smoothed unspliced against the BP3 expectation
    ne = ksyn·pon·(lib/ts)·ratio_g and the Beta-Poisson variance Var[new]:

        Var[new] = ne + ne² · koff/[kon(kon + koff + 1)]
        v = (uns_s - ne) / sqrt(Var[new] + 1)

    If total RNA has mean mu and variance mu + mu²c, binomial thinning at any
    fraction rho gives Var[new] = rho·mu + rho²·mu²c = ne + ne²c, with
    ne = rho·mu. The variance therefore has no 1/rho factor.

    Gene selection (scVelo-style key criteria + cap):
        1) shared HVG (scVelo 2000 seurat)
        2) no ratio_g threshold by default (min_ratio_g=0.0; ratio_g remains in
           the velocity formula but is no longer used to exclude stable,
           high-expression genes such as globins)
        3) prediction R² > min_r2  (unspliced variance explained by the BP3 expectation)
        4) direction gamma > min_gamma  (smoothed unspliced~spliced slope, per-cell normalized)
        5) spliced/unspliced detection
        6) exclude ribosomal genes (optional)
        7) keep at most max_genes (ranked by cross-cell std)

    Parameters
    ----------
    adata : AnnData
        Must contain layers['kon'|'koff'|'ksyn'] (burstkin.predict output),
        layers[spliced_key]/[unspliced_key] (raw counts),
        obs['library_size'] or layers['counts'] (preprocess_data output),
        obsp['connectivities'] (optional; a graph is built automatically if absent).
    spliced_key, unspliced_key : str
        Layer names holding raw spliced/unspliced.
    n_neighbors, n_pcs : int
        Used only when building the neighbor graph; existing connectivities are reused (as in the notebook).
    min_ratio_g : float, default=0.0
        Optional ratio_g floor. The default 0.0 disables the ratio filter;
        ratio_g is still used to compute the expected new-RNA fraction ne.
    min_r2, min_gamma : float
        Prediction-R² and directionality thresholds.
    max_genes : int
        Maximum number of retained velocity genes.
    exclude_ribosomal : bool
        Whether to exclude ribosomal genes (RPS/RPL/MRPS/MRPL).
    n_top_genes, hvg_min_shared_counts : int
        scVelo shared-HVG parameters.
    field_smooth_w : float
        V2 velocity-field smoothing weight (0 disables; 0.5 default: v_s=0.5·v+0.5·kNN mean,
        gene-space connectivities-weighted). Main swirl remedy, kills sub-neighborhood residual sign flips.
    verbose : bool

    Returns
    -------
    adata : AnnData
        Writes in place layers['velocity'] (full gene space, 0 outside the mask),
        var['velocity_genes'] (bool), var['velocity_r2'|'velocity_gamma'|'velocity_std'],
        var['velocity_hvg'] (bool, scVelo shared HVG), var['velocity_ratio_g'],
        obs['velocity'] (per-cell mean velocity).
    """
    _check_required(adata, spliced_key, unspliced_key)
    if spliced_key != "spliced":
        adata.layers["spliced"] = adata.layers[spliced_key]
    if unspliced_key != "unspliced":
        adata.layers["unspliced"] = adata.layers[unspliced_key]

    # 1) Shared HVG
    shared_hvg, _ = _build_shared_hvg(adata, n_top_genes, hvg_min_shared_counts)

    # 2) raw detection gate (must precede moments, uses raw counts; float32 is enough, saves memory on many genes)
    uns_raw = _as_dense(adata.layers["unspliced"]).astype(np.float32)
    spl_raw = _as_dense(adata.layers["spliced"]).astype(np.float32)
    det_u = (uns_raw > 0).any(axis=0)
    det_s = (spl_raw > 0).any(axis=0)

    # 3) kNN smoothing
    uns_s, spl_s = _run_moments(adata, n_pcs, n_neighbors)
    total_s = uns_s + spl_s
    ratio_g = uns_s.sum(axis=0) / (total_s.sum(axis=0) + 1e-10)

    # 4) burst velocity formula
    kon = adata.layers["kon"]
    koff = adata.layers["koff"]
    ksyn = adata.layers["ksyn"]
    pon = kon / (kon + koff + 1e-10)
    if "library_size" in adata.obs:
        lib = _as_dense(adata.obs["library_size"].values[:, None])
    else:
        lib = _as_dense(adata.layers["counts"]).sum(axis=1, keepdims=True)
    ts = float(np.median(lib))
    flux = ksyn * pon * (lib / ts)
    ne = flux * ratio_g[np.newaxis, :]
    # Binomial thinning: Var[new] = rho*mu + rho^2*mu^2*c = ne + ne^2*c.
    # There is no 1/ratio_g factor (ratio_g is a fraction, not a variance scale).
    var_new = ne + ne ** 2 * koff / (kon * (kon + koff + 1) + 1e-10)
    v_burst = (uns_s - ne) / np.sqrt(var_new + 1)

    # 5) scVelo-style key criteria
    vg_mask = ratio_g > min_ratio_g
    ss_tot = ((uns_s - uns_s.mean(axis=0)) ** 2).sum(axis=0) + 1e-10
    ss_res = ((uns_s - ne) ** 2).sum(axis=0)
    r2_g = 1.0 - ss_res / ss_tot
    uns_n = uns_s / (uns_s.sum(axis=1, keepdims=True) + 1e-10)
    spl_n = spl_s / (spl_s.sum(axis=1, keepdims=True) + 1e-10)
    gamma_g = (spl_n * uns_n).sum(axis=0) / ((spl_n * spl_n).sum(axis=0) + 1e-10)
    velo_key = (r2_g > min_r2) & (gamma_g > min_gamma) & det_u & det_s
    excl = _exclude_ribo(adata) if exclude_ribosomal else np.zeros(adata.n_vars, bool)
    mask_v = shared_hvg & vg_mask & ~excl & velo_key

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
    if field_smooth_w > 0:
        v_full = _smooth_velocity_field(v_full, adata, w=field_smooth_w)
    adata.layers["velocity"] = v_full
    adata.var["velocity_genes"] = mask_v
    adata.var["velocity_r2"] = r2_g
    adata.var["velocity_gamma"] = gamma_g
    adata.var["velocity_std"] = gvs
    adata.var["velocity_hvg"] = shared_hvg       # scVelo shared HVG (for scVelo's independent selection)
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
        print(f"  r2_g>{min_r2}: {(r2_g > min_r2).sum()}  "
              f"gamma_g>{min_gamma}: {(gamma_g > min_gamma).sum()}")
        print(f"  coherence: {coh:.4f} (field_smooth_w={field_smooth_w}, scVelo reference ~0.71)")
    return adata


# -------------------- 3. Direction coherence --------------------

def velocity_coherence(adata, vkey="velocity"):
    """Direction coherence of the velocity field.

    Mean cosine similarity between the z-scored per-cell velocity vector and the direction of its
    kNN neighborhood mean (connectivities-weighted). 0 = white noise, 1 = fully coherent (scVelo ~0.71).

    Parameters
    ----------
    adata : AnnData
        Must contain layers[vkey], obsp['connectivities'], var['velocity_genes'].
    vkey : str

    Returns
    -------
    float
    """
    if vkey not in adata.layers:
        raise ValueError(f"burstkin.velocity: missing layers['{vkey}']")
    if "connectivities" not in adata.obsp:
        raise ValueError("burstkin.velocity: missing obsp['connectivities']")
    if "velocity_genes" in adata.var:
        mask = adata.var["velocity_genes"].values
    else:
        mask = np.ones(adata.n_vars, dtype=bool)
    vb = _as_dense(adata.layers[vkey])[:, mask]
    return _coherence_from(vb, adata)

