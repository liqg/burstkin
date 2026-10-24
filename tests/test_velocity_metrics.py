# -*- coding: utf-8 -*-
"""Tests for velocity and lineage-direction metrics."""

import numpy as np
import pandas as pd
import pytest

import burstkin


def test_cross_boundary_correctness(adata):
    scores, mean_score = burstkin.cross_boundary_correctness(
        adata, "clusters", "velocity", [("A", "B")])
    assert scores[("A", "B")] == pytest.approx(1.0, abs=1e-8)
    assert mean_score == pytest.approx(1.0, abs=1e-8)

    raw = burstkin.cross_boundary_correctness(
        adata, "clusters", "velocity", [("A", "B")], return_raw=True)
    assert len(raw[("A", "B")]) == int((adata.obs["clusters"] == "A").sum())
    assert all(abs(s - 1.0) < 1e-8 for s in raw[("A", "B")])

    # Reverse direction: the same velocity points away from A.
    _, rev = burstkin.cross_boundary_correctness(
        adata, "clusters", "velocity", [("B", "A")])
    assert rev == pytest.approx(-1.0, abs=1e-8)

    # Explicit velocity embedding key.
    _, explicit = burstkin.cross_boundary_correctness(
        adata, "clusters", "velocity", [("A", "B")],
        velocity_embedding_key="velocity_umap")
    assert explicit == pytest.approx(1.0, abs=1e-8)

    # A single edge tuple is accepted as well as a list of edges.
    _, single = burstkin.cross_boundary_correctness(
        adata, "clusters", "velocity", ("A", "B"))
    assert single == pytest.approx(1.0, abs=1e-8)


def test_cross_boundary_fallback_neighbors(adata):
    ad = adata.copy()
    del ad.uns["neighbors"]
    _, mean_score = burstkin.cross_boundary_correctness(
        ad, "clusters", "velocity", [("A", "B")])
    assert mean_score > 0.9

    with pytest.raises(ValueError, match="velocity embedding"):
        burstkin.cross_boundary_correctness(
            adata, "clusters", "velocity", [("A", "B")],
            velocity_embedding_key="missing")
    with pytest.raises(ValueError, match="edges"):
        burstkin.cross_boundary_correctness(
            adata, "clusters", "velocity", [])


def test_inner_cluster_coh(adata):
    scores, mean_score = burstkin.inner_cluster_coh(
        adata, "clusters", "velocity")
    assert mean_score == pytest.approx(1.0, abs=1e-8)
    assert set(scores) == {"A", "B"}

    mixed = adata.copy()
    mixed.layers["velocity"][int(mixed.n_obs / 2):, 0] = -1.0
    raw = burstkin.inner_cluster_coh(
        mixed, "clusters", "velocity", return_raw=True)
    assert set(raw) == {"A", "B"}
    assert len(raw["A"]) == int((mixed.obs["clusters"] == "A").sum())


def test_velocity_consistency(adata):
    cons = burstkin.velocity_consistency(adata, "velocity", "clusters")
    assert cons.shape == (adata.n_obs,)
    np.testing.assert_allclose(cons, 1.0)

    mixed = adata.copy()
    mixed.layers["velocity"][int(mixed.n_obs / 2):, 0] = -1.0
    mixed_cons = burstkin.velocity_consistency(mixed, "velocity", "clusters")
    # Each cluster is internally coherent after flipping the whole B group.
    np.testing.assert_allclose(mixed_cons, 1.0)


def test_lineage_scores_dataframe_and_array():
    M = pd.DataFrame([[0.1, 0.9], [0.0, 1.0]],
                     index=["A", "B"], columns=["A", "B"])
    lineage = {"A": {"B"}, "B": {"B"}}
    assert burstkin.lineage_consistency(M, lineage) == pytest.approx(0.95)
    assert burstkin.top_target_accuracy(M, lineage) == pytest.approx(1.0)

    # Unnormalized weights give the same score after row normalization.
    assert burstkin.lineage_consistency(M * 10.0, lineage) == pytest.approx(0.95)

    # Array input with labels, columns defaulting to the index.
    arr = M.to_numpy()
    assert burstkin.lineage_consistency(
        arr, lineage, index=["A", "B"]) == pytest.approx(0.95)
    assert burstkin.top_target_accuracy(
        arr, lineage, index=["A", "B"]) == pytest.approx(1.0)
    assert burstkin.lineage_consistency(
        arr, lineage, index=["A", "B"], columns=["A", "B"]) == pytest.approx(0.95)
    assert burstkin.lineage_consistency(
        arr, lineage, labels=["A", "B"]) == pytest.approx(0.95)

    # Source weights.
    assert burstkin.lineage_consistency(
        M, lineage, weights={"A": 3.0, "B": 1.0}) == pytest.approx(0.925)
    assert burstkin.top_target_accuracy(
        M, lineage, weights={"A": 3.0, "B": 1.0}) == pytest.approx(1.0)
    assert burstkin.lineage_consistency(
        M, lineage, weights=np.array([3.0, 1.0])) == pytest.approx(0.925)


def test_lineage_scores_edge_cases():
    M = pd.DataFrame([[0.2, 0.8], [0.9, 0.1]],
                     index=["A", "B"], columns=["A", "B"])
    # A's top target is B (known), B's top target is A (not a descendant).
    lineage = {"A": {"B"}, "B": set()}
    assert burstkin.top_target_accuracy(M, lineage) == pytest.approx(0.5)
    assert burstkin.lineage_consistency(M, lineage) == pytest.approx(0.4)
    # Top-target accuracy stays unweighted (paper semantics); weights only
    # remove zero-weight sources.
    assert burstkin.top_target_accuracy(
        M, lineage, weights={"A": 99.0, "B": 1.0}) == pytest.approx(0.5)
    assert burstkin.top_target_accuracy(
        M, lineage, weights={"A": 1.0, "B": 0.0}) == pytest.approx(1.0)

    assert np.isnan(burstkin.lineage_consistency(M, {"Z": {"A"}}))
    assert np.isnan(burstkin.top_target_accuracy(M, {"Z": {"A"}}))

    zero = pd.DataFrame(np.zeros((2, 2)), index=["A", "B"], columns=["A", "B"])
    assert np.isnan(burstkin.lineage_consistency(zero, lineage))

    with pytest.raises(ValueError, match="index labels"):
        burstkin.lineage_consistency(M.to_numpy(), lineage)
    with pytest.raises(ValueError, match="non-negative"):
        burstkin.lineage_consistency(-M, lineage)
