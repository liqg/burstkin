# -*- coding: utf-8 -*-
"""Tests for the strict BP3 null and the raw-count shuffle null."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import burstkin


def _dense(adata):
    return adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)


def test_strict_null_reproducible_and_preserves_library(adata):
    kon_before = np.asarray(adata.layers["kon"]).copy()
    counts_before = _dense(adata).copy()
    n1 = burstkin.strict_null(adata, seed=7)
    n2 = burstkin.strict_null(adata, seed=7)
    n3 = burstkin.strict_null(adata, seed=8)

    assert n1.shape == adata.shape
    np.testing.assert_allclose(_dense(n1), _dense(n2))
    assert not np.array_equal(_dense(n1), _dense(n3))

    np.testing.assert_allclose(
        n1.obs["library_size"].values, adata.obs["library_size"].values)
    np.testing.assert_allclose(n1.layers["counts"].toarray(), _dense(n1))
    assert list(n1.obs_names) == list(adata.obs_names)
    assert list(n1.var_names) == list(adata.var_names)

    x = _dense(n1)
    assert (x >= 0).all()
    assert np.allclose(x, np.round(x))
    # The input is untouched.
    np.testing.assert_allclose(np.asarray(adata.layers["kon"]), kon_before)
    np.testing.assert_allclose(_dense(adata), counts_before)


def test_strict_null_gene_subset(adata):
    idx = [1, 4, 5]
    null = burstkin.strict_null(adata, gene_idx=idx, seed=3)
    assert null.shape == (adata.n_obs, len(idx))
    assert list(null.var_names) == [adata.var_names[i] for i in idx]
    np.testing.assert_allclose(
        null.obs["library_size"].values, adata.obs["library_size"].values)


def test_strict_null_library_fallback_and_custom_key(adata):
    ad = adata.copy()
    ad.obs["custom_lib"] = ad.obs["library_size"]
    del ad.obs["library_size"]
    null = burstkin.strict_null(ad, library_size_key="custom_lib", seed=1)
    np.testing.assert_allclose(
        null.obs["custom_lib"].values, ad.obs["custom_lib"].values)
    assert "library_size" not in null.obs

    ad2 = adata.copy()
    del ad2.obs["library_size"]
    null2 = burstkin.strict_null(ad2, seed=1)
    np.testing.assert_allclose(
        null2.obs["library_size"].values,
        np.asarray(ad2.layers["counts"].sum(axis=1)).ravel())


def test_strict_null_validation(adata):
    bad = adata.copy()
    bad.layers["ksyn"][0, 0] = -1.0
    with pytest.raises(ValueError, match="strictly positive"):
        burstkin.strict_null(bad)

    missing = adata.copy()
    del missing.layers["kon"]
    with pytest.raises(ValueError, match="kon"):
        burstkin.strict_null(missing)


def test_count_shuffle_reproducible_and_preserves_counts(adata):
    s1 = burstkin.count_shuffle(adata, seed=5)
    s2 = burstkin.count_shuffle(adata, seed=5)
    s3 = burstkin.count_shuffle(adata, seed=6)

    np.testing.assert_allclose(_dense(s1), _dense(s2))
    assert not np.array_equal(_dense(s1), _dense(s3))
    np.testing.assert_allclose(s1.layers["counts"].toarray(), _dense(s1))

    original = _dense(adata)
    shuffled = _dense(s1)
    assert shuffled.shape == original.shape
    for g in range(original.shape[1]):
        a = np.sort(original[:, g][original[:, g] != 0])
        b = np.sort(shuffled[:, g][shuffled[:, g] != 0])
        np.testing.assert_allclose(a, b)
        assert np.count_nonzero(original[:, g]) == np.count_nonzero(shuffled[:, g])

    np.testing.assert_allclose(
        s1.obs["library_size"].values, shuffled.sum(axis=1))
    assert list(s1.var_names) == list(adata.var_names)
    np.testing.assert_allclose(_dense(adata), original)


def test_count_shuffle_sparse_and_subset(adata):
    sparse_ad = adata.copy()
    counts = adata.layers["counts"].toarray() \
        if hasattr(adata.layers["counts"], "toarray") \
        else np.asarray(adata.layers["counts"])
    sparse_ad.layers["counts"] = csr_matrix(counts)
    sparse_ad.X = csr_matrix(counts)

    idx = [0, 3, 7]
    out = burstkin.count_shuffle(sparse_ad, gene_idx=idx, seed=2)
    assert out.shape == (adata.n_obs, len(idx))
    assert list(out.var_names) == [adata.var_names[i] for i in idx]
    sh = _dense(out)
    for j, gi in enumerate(idx):
        np.testing.assert_allclose(np.sort(sh[:, j][sh[:, j] > 0]),
                                   np.sort(counts[:, gi][counts[:, gi] > 0]))


def test_count_shuffle_validation(adata):
    bad = adata.copy()
    dense = np.asarray(bad.layers["counts"].toarray())
    dense[0, 0] = -1
    bad.layers["counts"] = csr_matrix(dense)
    with pytest.raises(ValueError, match="non-negative"):
        burstkin.count_shuffle(bad)
