# -*- coding: utf-8 -*-
"""Tests for derived burst quantities and denoised expression."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import burstkin


def test_derived_parameters_formulas(adata):
    kon = np.asarray(adata.layers["kon"])
    koff = np.asarray(adata.layers["koff"])
    ksyn = np.asarray(adata.layers["ksyn"])

    out = burstkin.derived_parameters(adata)
    np.testing.assert_allclose(out["F"], kon * koff / (kon + koff))
    np.testing.assert_allclose(out["B"], ksyn / koff)
    np.testing.assert_allclose(out["pon"], kon / (kon + koff))
    np.testing.assert_allclose(out["mu_norm"], out["F"] * out["B"])
    np.testing.assert_allclose(out["mu_norm"], ksyn * out["pon"])
    assert out["F"].shape == (adata.n_obs, adata.n_vars)
    assert out["F"].dtype == np.float64


def test_derived_parameters_gene_subset_and_sparse(adata):
    idx = np.array([1, 4, 5])
    dense = burstkin.derived_parameters(adata, gene_idx=idx)
    mask = np.zeros(adata.n_vars, dtype=bool)
    mask[idx] = True
    masked = burstkin.derived_parameters(adata, gene_idx=mask)
    for key in ("F", "B", "pon", "mu_norm"):
        assert dense[key].shape == (adata.n_obs, 3)
        np.testing.assert_allclose(masked[key], dense[key])

    sparse_ad = adata.copy()
    for layer in ("kon", "koff", "ksyn"):
        sparse_ad.layers[layer] = csr_matrix(np.asarray(adata.layers[layer]))
    sparse_out = burstkin.derived_parameters(sparse_ad)
    for key in ("F", "B", "pon", "mu_norm"):
        np.testing.assert_allclose(sparse_out[key][:, idx], dense[key])
    assert "mu_norm" not in burstkin.derived_parameters(
        adata, include_mu_norm=False)


def test_denoised_expression_formulas(adata):
    lib = np.asarray(adata.obs["library_size"], dtype=np.float64)
    target = 2500.0
    out = burstkin.denoised_expression(adata, target_sum=target)
    params = burstkin.derived_parameters(adata)
    scale = (lib / target)[:, None]

    np.testing.assert_allclose(out["mu_norm"], params["mu_norm"])
    np.testing.assert_allclose(out["mu_count"], params["mu_norm"] * scale)
    np.testing.assert_allclose(out["pon"], params["pon"])
    np.testing.assert_allclose(out["flux"], out["mu_count"])
    np.testing.assert_allclose(
        out["flux"],
        np.asarray(adata.layers["ksyn"]) * out["pon"] * scale)


def test_denoised_expression_default_target_and_fallback(adata):
    lib = np.asarray(adata.obs["library_size"], dtype=np.float64)
    target = float(np.median(lib))
    out = burstkin.denoised_expression(adata)
    np.testing.assert_allclose(
        out["mu_count"], out["mu_norm"] * (lib / target)[:, None])

    # Without obs library_size, row sums of layers['counts'] are used.
    fallback = adata.copy()
    del fallback.obs["library_size"]
    counts_lib = np.asarray(fallback.layers["counts"].sum(axis=1)).ravel()
    out_fb = burstkin.denoised_expression(fallback)
    np.testing.assert_allclose(
        out_fb["mu_count"],
        out_fb["mu_norm"] * (counts_lib / np.median(counts_lib))[:, None])


def test_denoised_expression_gene_subset_and_write_layers(adata):
    idx = [0, 2, 3]
    out = burstkin.denoised_expression(adata, gene_idx=idx, target_sum=2000)
    assert out["mu_norm"].shape == (adata.n_obs, len(idx))

    written = adata.copy()
    out_full = burstkin.denoised_expression(written, target_sum=2000,
                                            write_layers=True)
    np.testing.assert_allclose(written.layers["mu_norm"], out_full["mu_norm"])
    np.testing.assert_allclose(written.layers["mu_count"], out_full["mu_count"])

    with pytest.raises(ValueError, match="all genes"):
        burstkin.denoised_expression(adata, gene_idx=idx, write_layers=True)


def test_denoised_expression_validation(adata):
    bad = adata.copy()
    bad.layers["kon"][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        burstkin.derived_parameters(bad)

    bad = adata.copy()
    bad.layers["koff"][0, 0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        burstkin.derived_parameters(bad)

    no_lib = adata.copy()
    del no_lib.obs["library_size"]
    del no_lib.layers["counts"]
    with pytest.raises(ValueError, match="library sizes"):
        burstkin.denoised_expression(no_lib)

    with pytest.raises(ValueError, match="target_sum"):
        burstkin.denoised_expression(adata, target_sum=0.0)

    with pytest.raises(IndexError):
        burstkin.derived_parameters(adata, gene_idx=[adata.n_vars])

    missing = adata.copy()
    del missing.layers["ksyn"]
    with pytest.raises(ValueError, match="ksyn"):
        burstkin.derived_parameters(missing)
