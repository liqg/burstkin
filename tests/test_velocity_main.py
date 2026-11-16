# -*- coding: utf-8 -*-
"""Tests for build_graph, burst_velocity, velocity graph and transitions."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

import burstkin
from burstkin.graph import build_graph
from burstkin.velocity import (burst_velocity, cluster_transitions,
                               velocity_embedding, velocity_graph)


def _toy(n_cells=120, n_genes=80, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(["A", "B", "C"], n_cells // 3)
    S = rng.poisson(2.0, size=(n_cells, n_genes)).astype(np.float32)
    U = rng.poisson(1.0, size=(n_cells, n_genes)).astype(np.float32)
    # Make a few genes cluster-specific with real unspliced signal.
    for j, c in enumerate(["A", "B", "C"]):
        cells = np.flatnonzero(labels == c)
        S[cells, j] += 8
        U[cells, j] += 8
    a = AnnData(X=sp.csr_matrix(S + U))
    a.layers["spliced"] = sp.csr_matrix(S)
    a.layers["unspliced"] = sp.csr_matrix(U)
    a.obs["clusters"] = pd.Categorical(labels)
    a.obs_names = [f"cell_{i}" for i in range(n_cells)]
    a.var_names = [f"gene_{i}" for i in range(n_genes)]
    return a


def _graph(a):
    return build_graph(
        a, method="exact", n_top_genes=40, n_pca=10,
        feature_n_neighbors=15, velocity_n_neighbors=6,
        compute_umap=True, verbose=False)


def test_build_graph_exact():
    a = _graph(_toy())
    assert a.obsm["X_pca"].shape == (a.n_obs, 10)
    assert a.obsp["connectivities"].shape == (a.n_obs, a.n_obs)
    assert a.uns["neighbor_indices"].shape == (a.n_obs, 15)
    assert a.uns["velocity_neighbor_indices"].shape == (a.n_obs, 6)
    assert "neighbor_means" in a.layers
    assert "leiden" not in a.obs


def test_build_graph_scanpy():
    a = build_graph(
        _toy(), method="scanpy", n_top_genes=40, n_pca=10,
        feature_n_neighbors=15, velocity_n_neighbors=6,
        compute_umap=False)
    assert a.uns["neighbor_indices"].shape == (a.n_obs, 15)
    assert a.uns["velocity_neighbor_indices"].shape == (a.n_obs, 6)
    assert a.obsp["connectivities"].shape == (a.n_obs, a.n_obs)


def test_build_graph_external_pca_umap_neighbors():
    a = _toy()
    g = _graph(a.copy())
    pca = g.obsm["X_pca"].copy()
    umap = g.obsm["X_umap"].copy()
    idx = g.uns["velocity_neighbor_indices"]
    dist = g.uns["velocity_neighbor_distances"]
    nb = dict(g.uns["neighbors"])
    b = build_graph(
        _toy(), method="precomputed",
        connectivities=g.obsp["connectivities"],
        distances=g.obsp["distances"],
        feature_indices=idx, feature_distances=dist,
        x_pca=pca, x_umap=umap, neighbors=nb,
        compute_umap=False, feature_n_neighbors=6,
        velocity_n_neighbors=6)
    np.testing.assert_array_equal(b.obsm["X_pca"], pca)
    np.testing.assert_array_equal(b.obsm["X_umap"], umap)
    assert b.uns["neighbors"]["params"] == nb["params"]


def test_build_graph_precomputed():
    a = _toy()
    g = _graph(a.copy())
    idx = g.uns["velocity_neighbor_indices"]
    conn = sp.eye(g.n_obs, format="csr")
    b = build_graph(
        _toy(), method="precomputed", connectivities=conn,
        feature_indices=idx,
        feature_distances=g.uns["velocity_neighbor_distances"],
        n_pca=10, feature_n_neighbors=6,
        velocity_n_neighbors=6, compute_umap=False)
    assert b.obsp["connectivities"].shape == (b.n_obs, b.n_obs)
    assert b.uns["neighbor_indices"].shape == (b.n_obs, 6)


def test_build_graph_feeds_training():
    a = _graph(_toy())
    model = burstkin.train(
        a, model_name="NB2D", max_epochs=2, min_epochs=0,
        n_genes=8, n_cells=16, gpu_batch_size=64, device="cpu",
        feature_extractor="v3", min_nonzero_rate=0.0, print_loss=False)
    a = burstkin.predict(
        a, model, all_genes=np.arange(a.n_vars), use_fast=True,
        fast_threads=2)
    assert "r" in a.layers and "b" in a.layers


def _prepare_params(a):
    a.layers["r"] = np.full((a.n_obs, a.n_vars), 2.0, dtype=np.float32)
    a.layers["b"] = np.full((a.n_obs, a.n_vars), 1.0, dtype=np.float32)
    a.layers["kon"] = np.full((a.n_obs, a.n_vars), 1.0, dtype=np.float32)
    a.layers["koff"] = np.full((a.n_obs, a.n_vars), 1.0, dtype=np.float32)
    a.layers["ksyn"] = np.full((a.n_obs, a.n_vars), 2.0, dtype=np.float32)
    return a


@pytest.mark.parametrize("family", ["NB2D", "BP3R"])
def test_burst_velocity_models(family):
    a = _prepare_params(_graph(_toy()))
    out = burst_velocity(
        a, model_family=family, moment_norm="per_layer",
        min_shared_counts=0, min_r2=-1.0, min_gamma=-1.0,
        field_smooth_w=0.5, verbose=False)
    assert out.layers["velocity"].shape == (out.n_obs, out.n_vars)
    assert int(out.var["velocity_genes"].sum()) > 0
    assert "Ms" in out.layers and "Mu" in out.layers
    assert out.uns["burstkin_velocity"]["model_family"] == family


def test_burst_velocity_graph_agnostic_and_no_cap():
    a = _prepare_params(_graph(_toy()))
    conn = sp.eye(a.n_obs, format="csr")
    out = burst_velocity(
        a, model_family="NB2D", connectivities=conn,
        moment_norm="total_median", min_shared_counts=0,
        min_r2=-1.0, min_gamma=-1.0, max_genes=None, verbose=False)
    assert int(out.var["velocity_genes"].sum()) > 0
    assert out.layers["velocity"].shape == (out.n_obs, out.n_vars)


def test_burst_velocity_safety_cap():
    a = _prepare_params(_graph(_toy()))
    out = burst_velocity(
        a, model_family="NB2D", min_shared_counts=0,
        min_r2=-1.0, min_gamma=-1.0, max_genes=2, verbose=False)
    meta = out.uns["burstkin_velocity"]
    assert int(out.var["velocity_genes"].sum()) <= 2
    assert meta["n_gate_pass"] > 2
    assert meta["cap_bound"] is True
    with pytest.raises(ValueError):
        burst_velocity(a, max_genes=0)


def test_velocity_graph_embedding_transitions():
    a = _prepare_params(_graph(_toy()))
    a = burst_velocity(
        a, model_family="NB2D", min_shared_counts=0,
        min_r2=-1.0, min_gamma=-1.0, verbose=False)
    G = velocity_graph(a, two_hop=True)
    assert G.shape == (a.n_obs, a.n_obs)
    emb = velocity_embedding(a, basis="umap")
    assert emb.shape == (a.n_obs, 2)
    tr = cluster_transitions(
        a, cluster_key="clusters",
        edges=[("A", "B"), ("B", "C"), ("C", "A")])
    assert tr.M.shape == (3, 3)
    assert tr.E.shape == (3, 3)
    assert set(["source", "target", "E_ab", "E_ba", "status"]).issubset(
        tr.edges.columns)
    assert np.isfinite(tr.summary["auc"])


def test_cluster_transitions_external_labels():
    a = _prepare_params(_graph(_toy()))
    a = burst_velocity(
        a, model_family="NB2D", min_shared_counts=0,
        min_r2=-1.0, min_gamma=-1.0, verbose=False)
    velocity_graph(a)
    labels = np.where(np.arange(a.n_obs) < 40, "x", "y")
    tr = cluster_transitions(a, labels=labels)
    assert tr.clusters.tolist() == ["x", "y"]
    assert tr.counts.sum() == a.n_obs


def test_run_velocity_pipeline():
    a = _toy()
    out = burstkin.run_velocity_pipeline(
        a, n_top_genes=40, n_pca=10, feature_n_neighbors=15,
        velocity_n_neighbors=6, max_epochs=2, min_epochs=0,
        n_genes=8, n_cells=16, gpu_batch_size=64, device="cpu",
        min_shared_counts=0, min_r2=-1.0, min_gamma=-1.0,
        verbose=False)
    assert "velocity" in out.layers
    assert int(out.var["velocity_genes"].sum()) > 0
    assert "velocity_graph" in out.uns
    assert "velocity_umap" in out.obsm
    assert out.uns["burstkin_pipeline"]["model"] == "NB2D"


def test_run_velocity_pipeline_matrix_input():
    a = _toy()
    out = burstkin.run_velocity_pipeline(
        a.layers["spliced"], a.layers["unspliced"],
        var_names=a.var_names, obs_names=a.obs_names,
        n_top_genes=40, n_pca=10, feature_n_neighbors=15,
        velocity_n_neighbors=6, max_epochs=1, min_epochs=0,
        n_genes=8, n_cells=16, gpu_batch_size=64, device="cpu",
        min_shared_counts=0, min_r2=-1.0, min_gamma=-1.0,
        verbose=False)
    assert out.n_obs == a.n_obs and out.n_vars == a.n_vars
    assert "velocity" in out.layers


def test_run_velocity_pipeline_bp3r():
    a = _toy()
    out = burstkin.run_velocity_pipeline(
        a, model_name="BP3R", n_top_genes=40, n_pca=10,
        feature_n_neighbors=15, velocity_n_neighbors=6,
        max_epochs=1, min_epochs=0, n_genes=8, n_cells=16,
        gpu_batch_size=64, device="cpu", min_shared_counts=0,
        min_r2=-1.0, min_gamma=-1.0, verbose=False)
    assert out.uns["burstkin_pipeline"]["model"] == "BP3R"
    assert "velocity" in out.layers


def test_deprecated_legacy_apis_warn():
    a = _graph(_toy())
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Exception):
            burstkin.compute_burst_velocity(a)
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Exception):
            # Both data and unspliced supplied -> early ValueError, no training.
            burstkin.burst_velo(a, unspliced=a.layers["spliced"])
