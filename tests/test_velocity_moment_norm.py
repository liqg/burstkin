# -*- coding: utf-8 -*-
"""Tests for the ``moment_norm`` modes.

The default ``moment_norm="total_median"`` scales spliced and unspliced with
one per-cell factor and smooths only the HVG universe with scVelo's moments
graph operator.  ``moment_norm="per_layer"`` remains available as the legacy
exact scVelo moments path.
"""

import numpy as np
import pytest
import scipy.sparse as sp
from anndata import AnnData

import burstkin.velocity as V
from burstkin.velocity import compute_burst_velocity

N_CELLS = 48
N_GENES = 16
N_HVG = 11

# Permissive gate so the synthetic counts always yield a non-empty velocity
# field; the assertions below are about moments/normalisation, not thresholds.
PERMISSIVE = dict(
    min_r2=-np.inf,
    min_gamma=-np.inf,
    min_ratio_g=-np.inf,
    max_genes=10_000,
    field_smooth_w=0.0,
    verbose=False,
    require_predictions=False,
)


def _make_adata(seed=0, n_cells=N_CELLS, n_genes=N_GENES):
    """Small deterministic AnnData with a binary kNN graph."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 1.2, size=(n_cells, n_genes))
    size = np.exp(rng.normal(0.0, 0.25, size=(n_cells, 1)))
    spliced = rng.poisson(base * size).astype(np.float32)
    unspliced = rng.poisson(0.4 * base * size).astype(np.float32)
    # Guarantee detection and a non-degenerate unspliced profile.
    spliced[:, :3] += 2.0
    unspliced[:, :3] += 1.0

    adata = AnnData(X=sp.csr_matrix(spliced + unspliced))
    adata.layers["spliced"] = sp.csr_matrix(spliced)
    adata.layers["unspliced"] = sp.csr_matrix(unspliced)
    adata.layers["counts"] = sp.csr_matrix(spliced + unspliced)
    adata.layers["kon"] = np.full((n_cells, n_genes), 0.7, dtype=np.float64)
    adata.layers["koff"] = np.full((n_cells, n_genes), 1.3, dtype=np.float64)
    adata.layers["ksyn"] = np.full((n_cells, n_genes), 4.0, dtype=np.float64)
    adata.obs["library_size"] = np.asarray(
        spliced.sum(1) + unspliced.sum(1)).ravel().astype(np.float64)
    adata.obs_names = [f"cell{i}" for i in range(n_cells)]
    adata.var_names = [f"gene{i}" for i in range(n_genes)]

    # Ring graph with self included.  Values are binary; the moments operator
    # additionally forces the diagonal to one, exactly as scVelo does.
    rows, cols = [], []
    for i in range(n_cells):
        for d in (-1, 0, 1, 2):
            rows.append(i)
            cols.append((i + d) % n_cells)
    conn = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_cells, n_cells))
    conn.sum_duplicates()
    conn.data[:] = 1.0
    adata.obsp["connectivities"] = conn
    adata.obsp["distances"] = conn.copy()
    return adata


def _hvg_mask(n_genes=N_GENES, n_hvg=N_HVG):
    mask = np.zeros(n_genes, dtype=bool)
    mask[:n_hvg] = True
    return mask


def _operator(conn):
    """Independent copy of scVelo's moments operator.

    Binarise, force self-connectivity, row-normalise.  ``select_connectivities``
    is not needed here because the synthetic graph is smaller than n_neighbors.
    """
    C = conn.tocsr().copy()
    C.data[:] = 1.0
    C.setdiag(1.0)
    C.eliminate_zeros()
    deg = np.asarray(C.sum(1)).ravel()
    deg[deg == 0] = 1.0
    return (sp.diags(1.0 / deg) @ C).astype(np.float32)


def _expected_total_median(adata, mask):
    """Reference implementation of the total-median moments and ratio."""
    idx = np.flatnonzero(mask)
    S = adata.layers["spliced"].tocsr()[:, idx]
    U = adata.layers["unspliced"].tocsr()[:, idx]
    T = np.asarray((S + U).sum(1)).ravel().astype(np.float64)
    m = float(np.median(T))
    factor = m / T
    S_norm = S.multiply(factor[:, None]).tocsr()
    U_norm = U.multiply(factor[:, None]).tocsr()
    W = _operator(adata.obsp["connectivities"])
    Ms = np.asarray((W @ S_norm).toarray(), dtype=np.float32)
    Mu = np.asarray((W @ U_norm).toarray(), dtype=np.float32)
    u_sum = Mu.sum(0, dtype=np.float64)
    s_sum = Ms.sum(0, dtype=np.float64)
    ratio = u_sum / (u_sum + s_sum + 1e-10)
    return dict(idx=idx, T=T, m=m, factor=factor, S_norm=S_norm,
                U_norm=U_norm, Ms=Ms, Mu=Mu, ratio=ratio)


def _run(adata, mask, **kwargs):
    options = dict(PERMISSIVE)
    options.update(kwargs)
    return compute_burst_velocity(adata, hvg_mask=mask, **options)


def test_default_is_total_median():
    """Default and explicit total_median are identical."""
    mask = _hvg_mask()
    a_default = _make_adata()
    a_explicit = _make_adata()

    _run(a_default, mask)
    _run(a_explicit, mask, moment_norm="total_median")

    assert np.array_equal(
        np.asarray(a_default.layers["velocity"]),
        np.asarray(a_explicit.layers["velocity"]), equal_nan=True)
    assert np.array_equal(a_default.obs["velocity"].values,
                          a_explicit.obs["velocity"].values, equal_nan=True)
    for key in ("Ms", "Mu"):
        assert np.array_equal(np.asarray(a_default.layers[key]),
                              np.asarray(a_explicit.layers[key]),
                              equal_nan=True)
    for key in ("velocity_r2", "velocity_gamma", "velocity_std",
                "velocity_ratio_g", "velocity_hvg", "velocity_candidate"):
        assert np.array_equal(a_default.var[key].values,
                              a_explicit.var[key].values, equal_nan=True)
    assert np.array_equal(a_default.var["velocity_genes"].values,
                          a_explicit.var["velocity_genes"].values,
                          equal_nan=True)


def test_explicit_per_layer_still_uses_scvelo_moments(monkeypatch):
    """per_layer remains the legacy scVelo moments path."""
    calls = {"n": 0}
    original = V._run_moments

    def _counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(V, "_run_moments", _counted)
    adata = _make_adata()
    _run(adata, _hvg_mask(), moment_norm="per_layer")

    assert calls["n"] == 1
    assert "Ms" in adata.layers and "Mu" in adata.layers


def test_total_median_scale_moments_and_ratio():
    adata = _make_adata()
    mask = _hvg_mask()
    exp = _expected_total_median(adata, mask)
    _run(adata, mask, moment_norm="total_median")

    # Per-cell total is the median over the HVG universe, and the raw
    # U/(S+U) fraction is preserved before smoothing.
    achieved = np.asarray(exp["S_norm"].sum(1) + exp["U_norm"].sum(1)).ravel()
    assert np.allclose(achieved, exp["m"], rtol=0.0, atol=1e-9)
    assert np.isclose(exp["m"], np.median(exp["T"]))
    S_h = adata.layers["spliced"].tocsr()[:, exp["idx"]]
    U_h = adata.layers["unspliced"].tocsr()[:, exp["idx"]]
    raw_frac = np.asarray(U_h.sum(1)).ravel() / (
        np.asarray(S_h.sum(1)).ravel() + np.asarray(U_h.sum(1)).ravel())
    norm_frac = np.asarray(exp["U_norm"].sum(1)).ravel() / achieved
    # float32 raw counts: the preserved fraction agrees to ~1e-8.
    assert np.max(np.abs(norm_frac - raw_frac)) < 1e-6

    # Smoothed moments and the ratio are the independent expectation.
    Ms = np.asarray(adata.layers["Ms"])
    Mu = np.asarray(adata.layers["Mu"])
    assert Ms.shape == (N_CELLS, N_GENES)
    assert Mu.shape == (N_CELLS, N_GENES)
    assert np.allclose(Ms[:, exp["idx"]], exp["Ms"], rtol=1e-5, atol=1e-6)
    assert np.allclose(Mu[:, exp["idx"]], exp["Mu"], rtol=1e-5, atol=1e-6)
    assert np.all(Ms[:, ~mask] == 0) and np.all(Mu[:, ~mask] == 0)
    ratio = np.asarray(adata.var["velocity_ratio_g"].values)
    assert np.allclose(ratio[exp["idx"]], exp["ratio"],
                       rtol=1e-5, atol=1e-6)
    assert np.all(ratio[~mask] == 0)
    assert np.isfinite(ratio).all()

    # Shapes, gate output and the non-HVG zero velocity rule.
    velocity = np.asarray(adata.layers["velocity"])
    assert velocity.shape == (N_CELLS, N_GENES)
    assert adata.obs["velocity"].shape == (N_CELLS,)
    assert np.isfinite(adata.obs["velocity"].values).all()
    assert np.all(velocity[:, ~mask] == 0)
    assert "velocity_genes" in adata.var
    assert np.asarray(adata.var["velocity_genes"].values).dtype == bool
    assert not np.any(adata.var["velocity_genes"].values[~mask])
    assert int(adata.var["velocity_genes"].sum()) > 0
    assert np.array_equal(adata.var["velocity_hvg"].values, mask)


def test_total_median_hvg_only_object_uses_all_genes():
    adata = _make_adata()
    mask = np.ones(N_GENES, dtype=bool)
    exp = _expected_total_median(adata, mask)
    _run(adata, mask, moment_norm="total_median")

    assert np.allclose(np.asarray(adata.layers["Ms"]), exp["Ms"],
                       rtol=1e-5, atol=1e-6)
    assert np.allclose(np.asarray(adata.layers["Mu"]), exp["Mu"],
                       rtol=1e-5, atol=1e-6)
    assert np.allclose(adata.var["velocity_ratio_g"].values, exp["ratio"],
                       rtol=1e-5, atol=1e-6)
    assert np.isclose(exp["m"], np.median(exp["T"]))


def test_total_median_does_not_call_scvelo_moments(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("total_median must not call scVelo moments")

    monkeypatch.setattr(V, "_run_moments", _fail)
    adata = _make_adata()
    _run(adata, _hvg_mask(), moment_norm="total_median")
    assert "Ms" in adata.layers and "Mu" in adata.layers


def test_total_median_ignores_non_hvg_counts():
    """Only HVG counts enter the normalisation, moments and gate universe."""
    mask = _hvg_mask()
    a = _make_adata()
    b = _make_adata()
    non_hvg = ~mask
    spliced = b.layers["spliced"].toarray()
    unspliced = b.layers["unspliced"].toarray()
    spliced[:, non_hvg] = spliced[:, non_hvg] * 3 + 5
    unspliced[:, non_hvg] = unspliced[:, non_hvg] * 2 + 1
    b.layers["spliced"] = sp.csr_matrix(spliced)
    b.layers["unspliced"] = sp.csr_matrix(unspliced)

    _run(a, mask, moment_norm="total_median")
    _run(b, mask, moment_norm="total_median")

    # Library sizes are fixed obs columns, so the non-HVG counts cannot leak
    # into the HVG moments or velocity.
    assert np.array_equal(
        np.asarray(a.layers["velocity"])[:, mask],
        np.asarray(b.layers["velocity"])[:, mask])
    assert np.allclose(a.var["velocity_ratio_g"].values[mask],
                       b.var["velocity_ratio_g"].values[mask],
                       rtol=1e-7, atol=1e-9)


def _column_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def test_libsize_correction_removes_depth_component():
    """The correction is applied after selection and only to selected genes."""
    mask = _hvg_mask()
    a = _make_adata()
    b = _make_adata()
    _run(a, mask, libsize_correction=False)
    _run(b, mask, libsize_correction=True)

    # Gene selection, R^2 and the cap are computed before the correction.
    assert np.array_equal(a.var["velocity_genes"].values,
                          b.var["velocity_genes"].values)
    for key in ("velocity_r2", "velocity_gamma", "velocity_std",
                "velocity_shared_counts", "velocity_shared_pass"):
        assert np.array_equal(a.var[key].values, b.var[key].values,
                              equal_nan=True)

    sel = np.asarray(b.var["velocity_genes"].values, dtype=bool)
    assert sel.any()
    lib = b.obs["library_size"].values.astype(np.float64)
    loglib = np.log1p(lib)
    libz = (loglib - loglib.mean()) / loglib.std()

    v_uncorrected = np.asarray(a.layers["velocity"], dtype=np.float64)[:, sel]
    v_corrected = np.asarray(b.layers["velocity"], dtype=np.float64)[:, sel]
    assert not np.allclose(v_uncorrected, v_corrected)
    corr_corrected = np.array(
        [_column_corr(v_corrected[:, i], libz)
         for i in range(v_corrected.shape[1])])
    assert np.nanmax(np.abs(corr_corrected)) < 1e-6
    corr_uncorrected = np.array(
        [_column_corr(v_uncorrected[:, i], libz)
         for i in range(v_uncorrected.shape[1])])
    assert np.nanmax(np.abs(corr_uncorrected)) > 1e-3

    # Non-selected genes stay zero, and the depth diagnostic is only defined
    # for selected genes.
    assert np.all(np.asarray(b.layers["velocity"])[:, ~sel] == 0)
    lib_r2 = np.asarray(b.var["velocity_lib_r2"], dtype=np.float64)
    assert np.isnan(lib_r2[~sel]).all()
    assert np.all(lib_r2[sel] >= -1e-6)
    assert np.all(lib_r2[sel] <= 1.0 + 1e-6)
    assert np.isnan(np.asarray(a.var["velocity_lib_r2"], dtype=np.float64)).all()


def test_exact_moment_operator_is_symmetric_union():
    """The exact moments graph must mirror kNN edges like scanpy connectivities."""
    from burstkin.data import binary_connectivities_from_knn

    n = N_CELLS
    k = 5
    idx = np.stack([(np.arange(n) + d) % n for d in range(1, k + 1)], axis=1)
    W = V._exact_moment_operator(idx).toarray()
    conn = binary_connectivities_from_knn(idx).toarray()

    assert np.allclose(W, W.T)
    assert np.allclose(W.sum(1), 1.0)
    assert np.all(np.diag(W) > 0)
    np.testing.assert_array_equal(W > 0, conn > 0)


def test_invalid_moment_norm_raises():
    adata = _make_adata()
    with pytest.raises(ValueError, match="moment_norm"):
        compute_burst_velocity(adata, hvg_mask=_hvg_mask(),
                               moment_norm="totalmedian", **PERMISSIVE)


def test_total_median_zero_hvg_total_raises():
    adata = _make_adata()
    mask = _hvg_mask()
    idx = np.flatnonzero(mask)
    spliced = adata.layers["spliced"].toarray()
    unspliced = adata.layers["unspliced"].toarray()
    spliced[0, idx] = 0.0
    unspliced[0, idx] = 0.0
    adata.layers["spliced"] = sp.csr_matrix(spliced)
    adata.layers["unspliced"] = sp.csr_matrix(unspliced)
    with pytest.raises(ValueError, match="zero total HVG counts|total HVG"):
        compute_burst_velocity(adata, hvg_mask=mask,
                               moment_norm="total_median", **PERMISSIVE)
