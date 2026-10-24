# -*- coding: utf-8 -*-
"""Tests for calibration, reconstruction error and network metrics."""

import numpy as np
import pandas as pd
import pytest

import burstkin


def test_calibration_on_scaled_matrix():
    rng = np.random.default_rng(0)
    obs = rng.gamma(shape=2.0, scale=3.0, size=(200, 30))
    est = 2.0 * obs

    out = burstkin.calibration(est, obs)
    # Slope of observed ~ estimated (1.0 is perfect calibration).
    assert out["mean_slope"] == pytest.approx(0.5)
    assert out["mean_r"] == pytest.approx(1.0)
    assert out["var_slope"] == pytest.approx(1.0)
    assert out["var_r"] == pytest.approx(1.0)
    assert out["median_ratio"] == pytest.approx(0.5)
    assert out["n"] == 30
    assert out["n_mean"] == 30
    assert out["n_var"] == 30


def test_calibration_1d_and_filtering():
    rng = np.random.default_rng(1)
    means = rng.uniform(0.1, 10.0, size=12)
    out = burstkin.calibration(2.0 * means, means)
    assert out["mean_slope"] == pytest.approx(0.5)
    assert out["mean_r"] == pytest.approx(1.0)
    assert np.isnan(out["var_slope"])
    assert np.isnan(out["var_r"])
    assert out["n_var"] == 0

    obs = means.copy()
    obs[0] = 0.001  # below min_value
    out = burstkin.calibration(2.0 * obs, obs, min_value=0.01)
    assert out["n"] == 11
    assert out["n_var"] == 0

    with pytest.raises(ValueError):
        burstkin.calibration(np.ones((3, 2)), np.ones((2, 3)))


def test_reconstruction_error_identity_and_normalization():
    rng = np.random.default_rng(2)
    obs = rng.uniform(1.0, 5.0, size=(40, 7))
    out = burstkin.reconstruction_error(obs, obs)
    assert out["mse"] == pytest.approx(0.0)
    assert out["nmse"] == pytest.approx(0.0)
    assert out["per_gene_mse"].shape == (7,)
    assert out["per_observation_mse"].shape == (40,)
    assert out["per_gene_nmse"].shape == (7,)
    assert out["n_genes"] == 7
    assert out["n_observations"] == 40

    out = burstkin.reconstruction_error(obs + 1.0, obs)
    np.testing.assert_allclose(out["per_gene_mse"], 1.0)
    np.testing.assert_allclose(out["per_observation_mse"], 1.0)
    expected = 1.0 / (obs ** 2).mean(axis=0)
    np.testing.assert_allclose(out["per_gene_nmse"], expected)
    assert out["mse"] == pytest.approx(1.0)

    unnorm = burstkin.reconstruction_error(obs + 1.0, obs, normalize=False)
    assert unnorm["per_gene_nmse"] is None
    assert unnorm["per_observation_nmse"] is None
    assert unnorm["nmse"] is None


def test_reconstruction_error_mask_and_1d():
    obs = np.arange(20, dtype=np.float64).reshape(4, 5) + 1.0
    mask = np.array([True, False, True, False, False])
    out = burstkin.reconstruction_error(obs, obs, mask=mask)
    assert out["n_genes"] == 2
    assert out["per_gene_mse"].shape == (2,)
    assert out["per_observation_mse"].shape == (4,)

    vec = np.array([1.0, 2.0, 3.0])
    out1 = burstkin.reconstruction_error(vec * 2, vec, normalize=False)
    assert out1["per_gene_mse"].shape == (1,)
    assert out1["n_genes"] == 1
    assert out1["mse"] == pytest.approx(14.0 / 3.0)

    with pytest.raises(ValueError):
        burstkin.reconstruction_error(obs, obs, mask=np.ones(4, dtype=bool))


def test_knn_retention_self_and_noise(make_adata):
    ad = make_adata(n_cells=60, n_genes=12, seed=3)
    assert burstkin.knn_retention(ad, "counts") == 1.0
    assert burstkin.knn_retention(ad, "X", reference_layer="X") == 1.0

    rng = np.random.default_rng(4)
    ad.layers["noise"] = rng.random((ad.n_obs, ad.n_vars))
    ret = burstkin.knn_retention(ad, "noise", n_neighbors=5,
                                 n_top_genes=10, n_pcs=8)
    assert 0.0 <= ret <= 1.0
    assert ret < 0.9


def test_gene_shuffle_curve(make_adata):
    ad = make_adata(n_cells=50, n_genes=15, seed=5)
    df = burstkin.gene_shuffle_curve(
        ad, layer="counts", fractions=(0.5, 1.0), n_neighbors=5, seed=0)

    assert isinstance(df, pd.DataFrame)
    assert set(df.columns) == {"fraction", "knn", "kind", "chance"}
    assert df["kind"].tolist() == ["perm", "perm", "chance"]
    assert df["fraction"].iloc[:2].tolist() == [0.5, 1.0]
    assert np.isnan(df["fraction"].iloc[-1])
    assert ((df["knn"] >= 0) & (df["knn"] <= 1)).all()
    assert df["chance"].nunique() == 1

    one = burstkin.gene_shuffle_curve(
        ad, layer="counts", fractions=(0.0,), n_neighbors=5, seed=0)
    assert one["knn"].iloc[0] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        burstkin.gene_shuffle_curve(ad, fractions=(1.5,))
    with pytest.raises(ValueError):
        burstkin.gene_shuffle_curve(ad, layer="missing")
